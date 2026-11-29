# SPDX-License-Identifier: Apache-2.0
"""The ternary n-gram memory, read on the host.

The tables (``ngram_memory.safetensors``, 11.6 GB) stay ternary and memory-mapped read-only; they
are never copied into GPU memory. For every token a step feeds, the host hashes the canonical ids
that end at it, reads the 16 rows (13 bytes each) the hashes name, decodes their trits and row
scales, and only those decoded rows (16 x 64 BF16 values, 2 KB a token) cross to the device.

Hashing (docs/METIS17.md): for order o and table h, ``key = seed_h mod R``, then for each of the o
canonical ids ending at the token, oldest first, ``key = (key * (multiplier + 2h) + id + 1) mod
R``; a position with fewer than o - 1 earlier tokens reads zeros. Value j of row r is the trit at
stream position r * 64 + j: byte p // 5, base-3 digit p mod 5, minus one, times the row's scale.
"""

from __future__ import annotations

import json
import os
import threading

import numpy as np
import torch


def _trit_table() -> np.ndarray:
    """[256, 5] int8: the five trits of every byte value, minus one."""
    b = np.arange(256, dtype=np.int64)[:, None]
    digits = (b // np.array([1, 3, 9, 27, 81], dtype=np.int64)[None, :]) % 3
    return (digits - 1).astype(np.int8)


class NgramHost:
    def __init__(self, model_dir: str, spec: dict, vocab_size: int, threads: int | None = None) -> None:
        path = os.path.join(model_dir, spec.get("file", "ngram_memory.safetensors"))
        self.path = path
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
        self._mm = np.memmap(path, dtype=np.uint8, mode="r")
        data = 8 + n
        self.orders = [int(o) for o in spec["orders"]]
        self.per_order = int(spec["tables_per_order"])
        self.rows = int(spec["rows_per_table"])
        self.vd = int(spec["value_dim"])
        self.seeds = [int(s) for s in spec["hash_seeds"]]
        self.mult = int(spec["hash_multiplier"])
        if int(spec.get("trits_per_byte", 5)) != 5 or spec.get("format", "ternary") != "ternary":
            raise ValueError("Metis-1.7's n-gram memory must be ternary with five trits a byte")
        self.tables = []  # (order, h, trits uint8 tensor, scales int16->bf16 tensor)
        for o in self.orders:
            for h in range(self.per_order):
                base = f"ngram_memory.tables.o{o}_h{h}.embedding.weight"
                a, b = header[base + ".trits"]["data_offsets"]
                trits = torch.from_numpy(self._mm[data + a : data + b])
                a, b = header[base + ".scales"]["data_offsets"]
                if header[base + ".scales"]["dtype"] != "BF16":
                    raise ValueError("n-gram row scales must be BF16")
                scales = torch.from_numpy(self._mm[data + a : data + b].view(np.int16))
                self.tables.append((o, h, trits, scales))
        self.width = len(self.tables) * self.vd
        ids = np.fromfile(os.path.join(model_dir, spec.get("canonical_ids", "NGRAM_CANONICAL_IDS.uint32")), dtype="<u4")
        if ids.shape[0] < vocab_size:
            raise ValueError(f"NGRAM_CANONICAL_IDS has {ids.shape[0]} entries for a {vocab_size} vocabulary")
        self.canon = ids.astype(np.int64)
        self.lut = torch.from_numpy(_trit_table())
        self.max_order = max(self.orders)
        self._threads = threads
        self._lock = threading.Lock()

    def warm(self) -> None:
        """Ask the kernel to read the tables into the page cache in the background, so the first
        requests do not wait on disk for their rows. Advisory and non-blocking."""
        try:
            fd = os.open(self.path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
            finally:
                os.close(fd)
        except (AttributeError, OSError):
            pass

    # ------------------------------------------------------------------ keys
    def keys(self, history: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """history [T, max_order] canonical ids ending at each token (oldest first, -1 where the
        position is before 0); returns [T, tables] row keys, -1 where the row reads zeros."""
        T = history.shape[0]
        out = np.full((T, len(self.tables)), -1, dtype=np.int64)
        R = self.rows
        for ti, (o, h, _, _) in enumerate(self.tables):
            hist = history[:, self.max_order - o :]
            ok = valid & (hist >= 0).all(axis=1)
            key = np.full(T, self.seeds[h] % R, dtype=np.int64)
            m = self.mult + 2 * h
            for c in range(o):
                key = (key * m + hist[:, c] + 1) % R
            out[:, ti] = np.where(ok, key, -1)
        return out

    def history(self, token_ids: np.ndarray, starts: np.ndarray, lookback: np.ndarray) -> np.ndarray:
        """Canonical-id windows for one step.

        token_ids [T] the step's tokens; per sequence, starts[i] its first token in the step and
        lookback[i] [max_order - 1] the canonical ids just before it (oldest first, -1 for none).
        """
        T = token_ids.shape[0]
        k = self.max_order
        cid = self.canon[token_ids]
        hist = np.full((T, k), -1, dtype=np.int64)
        hist[:, k - 1] = cid
        seq = np.searchsorted(starts, np.arange(T), side="right") - 1
        offset = np.arange(T) - starts[seq]
        for back in range(1, k):
            src = np.arange(T) - back
            inside = offset >= back
            col = k - 1 - back
            hist[:, col] = np.where(inside, cid[np.clip(src, 0, None)], -1)
            # before the step: from the lookback
            need = ~inside
            lb_idx = (k - 1) - (back - offset)  # index into lookback (oldest first)
            lbv = lookback[seq, np.clip(lb_idx, 0, k - 2)]
            hist[:, col] = np.where(need & (lb_idx >= 0), lbv, hist[:, col])
        return hist

    # ------------------------------------------------------------------ rows
    def gather(self, keys: np.ndarray, out: torch.Tensor) -> torch.Tensor:
        """Decode the rows ``keys`` [T, tables] names into ``out`` [T, tables * 64] (BF16, host)."""
        T = keys.shape[0]
        vd = self.vd
        if self._threads:
            torch.set_num_threads(self._threads)
        kt = torch.from_numpy(keys)
        j = torch.arange(vd, dtype=torch.int64, device="cpu")
        view = out[:T].view(T, len(self.tables), vd)
        for ti, (_, _, trits, scales) in enumerate(self.tables):
            k = kt[:, ti]
            live = k >= 0
            kk = torch.where(live, k, torch.zeros_like(k))
            p = kk[:, None] * vd + j[None, :]
            byte = trits[(p // 5).reshape(-1)].view(T, vd).long()
            tr = self.lut[byte, (p % 5)].float()
            sc = _bf16_bits_to_float(scales[kk])
            vals = tr * sc[:, None]
            vals = torch.where(live[:, None], vals, torch.zeros_like(vals))
            view[:, ti].copy_(vals.to(torch.bfloat16))
        return out[:T]

    def rows_for(self, token_ids: np.ndarray, starts: np.ndarray, lookback_ids: np.ndarray,
                 out: torch.Tensor) -> torch.Tensor:
        """Everything for one step: token ids (raw), per-sequence starts and raw lookback ids
        ([S, max_order - 1], oldest first, -1 for none) -> decoded rows in ``out``."""
        lb = np.where(lookback_ids >= 0, self.canon[np.clip(lookback_ids, 0, None)], -1)
        hist = self.history(token_ids, starts, lb)
        keys = self.keys(hist, np.ones(token_ids.shape[0], dtype=bool))
        return self.gather(keys, out)


def _bf16_bits_to_float(bits: torch.Tensor) -> torch.Tensor:
    return (bits.to(torch.int32) << 16).view(torch.float32)


class NgramPrefetch:
    """One step's gather on a worker thread, so it overlaps whatever the engine does before the
    first injection layer; ``deliver`` joins it and copies the decoded rows to the device."""

    def __init__(self, host: NgramHost, max_tokens: int, device) -> None:
        self.host = host
        self.max_tokens = int(max_tokens)
        self.pinned = torch.empty((self.max_tokens, host.width), dtype=torch.bfloat16, device="cpu", pin_memory=True)
        # A fixed device buffer: CUDA graphs read the rows from this address.
        self.device_buf = torch.zeros((self.max_tokens, host.width), dtype=torch.bfloat16, device=device)
        self._thread: threading.Thread | None = None
        self._n = 0
        self._pending = False
        self._err: BaseException | None = None
        self._copied: torch.cuda.Event | None = None

    def _join(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._err is not None:
            err, self._err = self._err, None
            raise err

    def start(self, token_ids: np.ndarray, starts: np.ndarray, lookback: np.ndarray) -> None:
        self._join()
        if self._copied is not None:
            # the last step's copy out of the pinned buffer must finish before it is rewritten
            self._copied.synchronize()
            self._copied = None
        n = int(token_ids.shape[0])
        if n > self.max_tokens:
            raise ValueError(f"a step of {n} tokens exceeds the n-gram buffer of {self.max_tokens}")
        self._n = n
        self._pending = True

        def work():
            try:
                self.host.rows_for(token_ids, starts, lookback, self.pinned)
            except BaseException as exc:  # surfaced by deliver
                self._err = exc

        self._thread = threading.Thread(target=work, name="metis-ngram", daemon=True)
        self._thread.start()

    def deliver(self, num_tokens: int) -> None:
        """Make rows [0, num_tokens) of ``device_buf`` this step's (zeros past its tokens)."""
        if not self._pending:
            return
        self._pending = False
        self._join()
        n = min(self._n, num_tokens)
        if n:
            self.device_buf[:n].copy_(self.pinned[:n], non_blocking=True)
            self._copied = torch.cuda.Event()
            self._copied.record()
        if num_tokens > n:
            self.device_buf[n:num_tokens].zero_()

    # the standalone harness's single-call form
    def to_device(self, num_tokens: int) -> torch.Tensor:
        self.deliver(num_tokens)
        return self.device_buf[:num_tokens]
