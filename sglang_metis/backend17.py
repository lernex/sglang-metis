# SPDX-License-Identifier: Apache-2.0
"""The state backend Metis-1.7 runs on in SGLang.

SGLang's hybrid machinery (Mamba pool, radix cache, CUDA graphs) does the bookkeeping; this backend
hands the model what it needs from it: the step's structure and the bank of state pages.

* The pool holds one Mamba "layer" per request whose temporal state is the page's FP32 fields and
  whose conv state is its BF16 fields; ``bank`` views both as the named fields of the layout.
* A decode step's structure comes from the slots SGLang already resolved (static buffers under a
  CUDA graph), so it is built inside the forward and replays with the graph.
* A prefill step's chunks are laid out on the host: token range, first position and slot per
  request, from the batch's host lists and one read of the slots.
"""

from __future__ import annotations

import torch

from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase

from sglang_metis.metis17 import core
from sglang_metis.metis17.layout import Metis17Layout, StateBank


def bank_from_pool(layout: Metis17Layout, cache) -> StateBank:
    """Named, slot-major views of every layout field inside the pool's two tensors."""
    temporal = cache.temporal[0]  # [slots, 1, 1, fp32 elements]
    conv = cache.conv[0][0]  # [slots, 1, bf16 elements]
    slots = temporal.shape[0]
    flat = {torch.float32: temporal.reshape(slots, -1), torch.bfloat16: conv.reshape(slots, -1)}
    offset = {torch.float32: 0, torch.bfloat16: 0}
    views = {}
    for f in layout.fields:
        n = 1
        for d in f.shape:
            n *= d
        start = offset[f.dtype]
        views[f.name] = flat[f.dtype][:, start : start + n].view(slots, *f.shape)
        offset[f.dtype] = start + n
    for dtype, used in offset.items():
        if used != flat[dtype].shape[1]:
            raise ValueError(f"the Metis-1.7 page does not fill the pool's {dtype} state")
    return StateBank(views)


class Metis17StateBackend(MambaAttnBackendBase):
    """``Metis17ForCausalLM``'s linear-attention backend: state slots and step structure."""

    needs_cpu_seq_lens: bool = True

    def __init__(self, model_runner) -> None:
        super().__init__(model_runner)
        config = model_runner.model_config.hf_config
        self.layout = config.layout()
        self.bank = bank_from_pool(self.layout, self.req_to_token_pool.mamba_pool.mamba_cache)
        self.prefill_meta: core.StepMeta | None = None
        self.decode_max_pos: int | None = None

    # eager steps: everything known on the host
    def init_forward_metadata(self, forward_batch) -> None:
        self.forward_metadata = self._forward_metadata(forward_batch)
        self.prefill_meta = None
        self.decode_max_pos = None
        mode = forward_batch.forward_mode
        if mode.is_decode_or_idle():
            if forward_batch.seq_lens_cpu is not None and forward_batch.batch_size > 0:
                self.decode_max_pos = int(forward_batch.seq_lens_cpu[: forward_batch.batch_size].max()) - 1
            return
        if mode.is_target_verify() or mode.is_draft_extend_v2():
            raise ValueError("Metis-1.7 does not support speculative decoding in SGLang yet.")
        slots_dev = self.forward_metadata.mamba_cache_indices.long()
        qsl = self.forward_metadata.query_start_loc
        starts = forward_batch.extend_prefix_lens_cpu
        lens = forward_batch.extend_seq_lens_cpu
        slots = slots_dev.tolist()
        prefills = []
        t = 0
        for i, n in enumerate(lens):
            prefills.append((t, t + int(n), int(starts[i]), int(slots[i])))
            t += int(n)
        self.prefill_meta = core.StepMeta(
            positions=forward_batch.positions[:t].long(),
            num_decodes=0,
            decode_slots=None,
            prefills=prefills,
            prefill_cu=qsl,
            prefill_slots=slots_dev,
            prefill_has_init=forward_batch.extend_prefix_lens > 0,
        )

    # CUDA graph steps (decode): the base class refreshes the static slot buffer before replay
    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False) -> None:
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        self.prefill_meta = None
        self.decode_max_pos = None  # static bounds inside a graph

    def step_meta(self, positions: torch.Tensor, num_tokens: int) -> core.StepMeta:
        """The step's structure, for the forward running now."""
        if self.prefill_meta is not None:
            return self.prefill_meta
        slots = self.forward_metadata.mamba_cache_indices[:num_tokens].long()
        # slot 0 is the pool's padding slot and -1 a padded graph row: neither is a sequence
        decode_slots = torch.where(slots > 0, slots, torch.full_like(slots, -1))
        return core.StepMeta(
            positions=positions[:num_tokens].long(),
            num_decodes=num_tokens,
            decode_slots=decode_slots,
            decode_max_pos=None if torch.cuda.is_current_stream_capturing() else self.decode_max_pos,
        )

    def forward_decode(self, *args, **kwargs):
        raise NotImplementedError("Metis-1.7 reads its state through Metis17StateBackend.bank")

    def forward_extend(self, *args, **kwargs):
        raise NotImplementedError("Metis-1.7 reads its state through Metis17StateBackend.bank")
