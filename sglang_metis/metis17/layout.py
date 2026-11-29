# SPDX-License-Identifier: Apache-2.0
"""The per-request state of Metis-1.7, laid out as one page.

Every cache this model keeps is fixed in size once the longest context is fixed, so a request's
whole decode state is one page of named tensors that an engine stores, moves and copies like a
Mamba state:

* every Mamba-3 (layer, pass): the SSM state, the rotation angles, and the previous token's
  rotated key and value (the trapezoidal rule reads them);
* every attention (layer, pass): the last 128 window keys, the compressor's raw rows for the
  blocks still filling, and every completed compressed block (CSA also keeps each block's
  indexer key and the last selection group's indexer query);
* the n-gram history is not here: the engine hands the host the token ids it already has.

A page is about 58 MB of Mamba state plus 0.16 KB per token of context for CSA's blocks
(64 MB at 65,536 tokens), so the longest context a server allows sets how many requests fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, prod

import torch


@dataclass(frozen=True)
class StateField:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return prod(self.shape) * torch.empty((), dtype=self.dtype).element_size()


class Metis17Layout:
    """Which (layer, pass) owns which slot of which state, and the page's fields."""

    def __init__(self, config, max_model_len: int) -> None:
        self.kinds = list(config.layer_types)
        self.num_layers = len(self.kinds)
        self.passes = int(config.num_passes)
        self.max_model_len = int(max_model_len)
        self.mamba_slot: dict[tuple[int, int], int] = {}
        self.attn_slot: dict[tuple[int, int], int] = {}
        self.csa_slot: dict[tuple[int, int], int] = {}
        self.hca_slot: dict[tuple[int, int], int] = {}
        for p in range(self.passes):
            for i, kind in enumerate(self.kinds):
                if kind == "mamba3":
                    self.mamba_slot[(i, p)] = len(self.mamba_slot)
                else:
                    self.attn_slot[(i, p)] = len(self.attn_slot)
                    (self.csa_slot if kind == "csa" else self.hca_slot)[(i, p)] = (
                        len(self.csa_slot) if kind == "csa" else len(self.hca_slot)
                    )
        H = config.hidden_size * config.mamba_expand // config.mamba_head_dim
        P = config.mamba_head_dim
        N = config.mamba_d_state
        R = int(config.mamba_d_state * config.mamba_rope_fraction) // 2
        nm, na, nc, nh = len(self.mamba_slot), len(self.attn_slot), len(self.csa_slot), len(self.hca_slot)
        W = config.attention_window
        Dh = config.head_dim
        di = config.indexer_head_dim
        self.csa_blocks = ceil(self.max_model_len / config.csa_ratio)
        self.hca_blocks = ceil(self.max_model_len / config.hca_ratio)
        self.csa_raw_ring = 2 * config.csa_ratio
        self.hca_raw_ring = config.hca_ratio
        self.csa_raw_width = 4 * Dh + 4 * di
        self.hca_raw_width = 2 * Dh
        fields = [
            StateField("m_ssm", (nm, H, P, N), torch.float32),
            StateField("m_angle", (nm, H, R), torch.float32),
            StateField("m_k", (nm, H, N), torch.float32),
            # The last row of every ring, block list and entry table is a spare that padded
            # CUDA-graph rows write into, so they never race a live sequence's write.
            StateField("c_entry", (max(nc, 1) + 1, config.indexer_heads * di + config.indexer_heads), torch.float32),
            StateField("m_v", (nm, H, P), torch.bfloat16),
            StateField("a_win", (na, W + 1, Dh), torch.bfloat16),
            StateField("c_raw", (max(nc, 1), self.csa_raw_ring + 1, self.csa_raw_width), torch.bfloat16),
            StateField("h_raw", (max(nh, 1), self.hca_raw_ring + 1, self.hca_raw_width), torch.bfloat16),
            StateField("c_blk", (max(nc, 1), self.csa_blocks + 1, Dh + di), torch.bfloat16),
            StateField("h_blk", (max(nh, 1), self.hca_blocks + 1, Dh), torch.bfloat16),
        ]
        self.fields = fields

    @property
    def shapes(self) -> tuple[tuple[int, ...], ...]:
        return tuple(f.shape for f in self.fields)

    @property
    def dtypes(self) -> tuple[torch.dtype, ...]:
        return tuple(f.dtype for f in self.fields)

    @property
    def page_bytes(self) -> int:
        return sum(f.nbytes for f in self.fields)

    def bank(self, tensors) -> "StateBank":
        return StateBank({f.name: t for f, t in zip(self.fields, tensors)})

    def allocate(self, num_slots: int, device) -> "StateBank":
        return StateBank(
            {f.name: torch.zeros((num_slots, *f.shape), dtype=f.dtype, device=device) for f in self.fields}
        )


class StateBank:
    """Slot-major views of every state field: ``bank.m_ssm[slot, mamba_index]`` and so on."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self.__dict__.update(tensors)
        self.names = tuple(tensors)
