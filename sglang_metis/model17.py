# SPDX-License-Identifier: Apache-2.0
"""Metis-1.7 Logos Research Preview for SGLang.

Every token runs the 24 layers twice. Pass 1 has its own mixers, mixer and MoE connections and
router, and reads pass 0 through the LOOM highway; the routed experts, the latent projections and
the shared expert serve both passes. Four residual streams flow through Sinkhorn-balanced
hyper-connections, and a ternary n-gram memory, gathered on the host, joins the stream at the
layers the config names (2 and 6) in each pass.

State
-----
Every mixer is causal and bounded, so a request's whole decode state is one fixed page
(``metis17.layout``), which SGLang's Mamba pool holds as a single Mamba layer (``config17``).
The radix cache copies pages at the prefixes it keeps and a hit resumes from the exact state;
chunked prefill carries the page between chunks; decode runs in CUDA graphs. The numerics
(``metis17.core``) are the same as the vLLM plugin's.

N-gram memory
-------------
The 11.6 GB of ternary tables stay memory-mapped on the host and never reach the GPU. The worker
hook (``hooks17``) starts each step's gather on a thread as soon as the scheduler hands the step
over, from the token ids the scheduler already holds; the decoded rows (2 KB a token) cross to the
GPU right before layer 2 needs them, or right before a decode graph replays.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from sglang.srt.managers.mm_utils import prepare_mm_inputs
from sglang.srt.managers.schedule_batch import Modality
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_parallel

from sglang_metis.metis17 import core
from sglang_metis.metis17.layout import Metis17Layout
from sglang_metis.metis17.ngram import NgramHost, NgramPrefetch
from sglang_metis.metis17.vision import PATCH_DIM, VisionProjector, VisionTower, encode_images

BF16 = torch.bfloat16
NGRAM_FILES = ("ngram_memory.safetensors", "NGRAM_CANONICAL_IDS.uint32")


# ---------------------------------------------------------------------------- small modules


class _Params(nn.Module):
    """A bag of named parameters with fixed dtypes, loaded as the checkpoint stores them."""

    def __init__(self, **shapes: tuple[tuple[int, ...], torch.dtype]) -> None:
        super().__init__()
        for name, (shape, dtype) in shapes.items():
            self.register_parameter(name, nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False))


class _Linear(nn.Module):
    """An unquantized projection the checkpoint never quantizes (``weight`` only)."""

    def __init__(self, out_features: int, in_features: int, dtype: torch.dtype = BF16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class _Norm(nn.Module):
    def __init__(self, *shape: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(*shape, dtype=BF16), requires_grad=False)


class _Connection(nn.Module):
    """One manifold hyper-connection: the per-token controller and its static terms."""

    def __init__(self, config) -> None:
        super().__init__()
        n, D = config.n_streams, config.hidden_size
        width = n * n + 2 * n
        self.controller = nn.Module()
        self.controller.weight = nn.Parameter(torch.empty(width, n * D, dtype=BF16), requires_grad=False)
        self.controller.bias = nn.Parameter(torch.empty(width, dtype=BF16), requires_grad=False)
        self.base_logits = nn.Parameter(torch.empty(width, dtype=BF16), requires_grad=False)
        self.gate_scalars = nn.Parameter(torch.empty(3, dtype=BF16), requires_grad=False)

    def terms(self) -> dict[str, torch.Tensor]:
        return {
            "controller.weight": self.controller.weight,
            "controller.bias": self.controller.bias,
            "base_logits": self.base_logits,
            "gate_scalars": self.gate_scalars,
        }


def _proj(in_f: int, out_f: int, quant_config, prefix: str) -> ReplicatedLinear:
    """A projection the checkpoint may quantize (SGLang's linear layer; call it with ``[0]``)."""
    return ReplicatedLinear(in_f, out_f, bias=False, quant_config=quant_config, prefix=prefix)


# ---------------------------------------------------------------------------- mixers


class Metis17Mamba(nn.Module):
    def __init__(self, config, quant_config, prefix: str, slot: int) -> None:
        super().__init__()
        D = config.hidden_size
        self.dims = core.Mamba3Dims(config)
        H, P, N, R = self.dims.H, self.dims.P, self.dims.N, self.dims.R
        self.slot = slot
        self.zx_proj = _proj(D, 2 * H * P, quant_config, f"{prefix}.zx_proj")
        self.dt_proj = _Linear(2 * N + 3 * H + R, D)
        self.B_norm = _Norm(N)
        self.C_norm = _Norm(N)
        self.gate_norm = _Norm(H * P)
        f32 = torch.float32
        self.terms = _Params(dt_bias=((H,), f32), C_bias=((H, N), f32), B_bias=((H, N), f32), D=((H,), f32))
        self.out_proj = _proj(H * P, D, quant_config, f"{prefix}.out_proj")

    def weights(self) -> dict[str, torch.Tensor]:
        t = self.terms
        return {
            "B_norm.weight": self.B_norm.weight,
            "C_norm.weight": self.C_norm.weight,
            "gate_norm.weight": self.gate_norm.weight,
            "dt_bias": t.dt_bias,
            "C_bias": t.C_bias,
            "B_bias": t.B_bias,
            "D": t.D,
        }

    def forward(self, h: torch.Tensor, meta: core.StepMeta, bank) -> torch.Tensor:
        zx = self.zx_proj(h)[0]
        ctrl = self.dt_proj(h)
        gated = core.mamba3_scan(zx, ctrl, self.weights(), self.dims, self.slot, meta, bank)
        return self.out_proj(gated)[0]


class Metis17Attention(nn.Module):
    def __init__(self, config, kind: str, quant_config, prefix: str, attn_slot: int, kind_slot: int,
                 attention: core.CompressedAttention) -> None:
        super().__init__()
        D = config.hidden_size
        d = core.AttnDims(config)
        self.d = d
        self.kind = kind
        self.ai, self.ci = attn_slot, kind_slot
        self.attention = [attention]  # shared, not a submodule
        rank = config.attention_query_rank
        self.q_down = _proj(D, rank, quant_config, f"{prefix}.q_down")
        self.q_norm = _Norm(rank)
        self.q_up = nn.Parameter(torch.empty(d.NH, d.Dh, rank, dtype=BF16), requires_grad=False)
        self.q_head_norm = _Norm(d.Dh)
        self.window_kv = _proj(D, d.Dh, quant_config, f"{prefix}.window_kv")
        self.kv_norm = _Norm(d.Dh)
        if kind == "hca":
            self.compress_proj = _proj(D, 2 * d.Dh, quant_config, f"{prefix}.compress_proj")
            self.compress_pos_bias = nn.Parameter(torch.empty(d.hca, d.Dh, dtype=BF16), requires_grad=False)
        else:
            self.compress_proj = _proj(D, 4 * d.Dh, quant_config, f"{prefix}.compress_proj")
            self.compress_pos_bias = nn.Parameter(torch.empty(2, d.csa, d.Dh, dtype=BF16), requires_grad=False)
            self.indexer_kv_proj = _Linear(4 * d.idim, D)
            self.indexer_q_proj = _Linear(d.ih * d.idim, rank)
            self.indexer_head_weights = _Linear(d.ih, D)
            self.indexer_norm = _Norm(d.idim)
            self.indexer_pos_bias = nn.Parameter(torch.empty(2, d.csa, d.idim, dtype=BF16), requires_grad=False)
        self.sink = nn.Parameter(torch.empty(d.NH, dtype=torch.float32), requires_grad=False)
        groups = config.attention_output_groups
        self.out_group = nn.Parameter(
            torch.empty(groups, config.attention_group_rank, d.NH * d.Dh // groups, dtype=BF16), requires_grad=False
        )
        self.out_proj = _proj(groups * config.attention_group_rank, D, quant_config, f"{prefix}.out_proj")

    def forward(self, h: torch.Tensor, meta: core.StepMeta, bank) -> torch.Tensor:
        d = self.d
        T = h.shape[0]
        q_lat = core.rms(self.q_down(h)[0], self.q_norm.weight, 1e-6).to(BF16)
        q = F.linear(q_lat, self.q_up.reshape(d.NH * d.Dh, -1)).view(T, d.NH, d.Dh)
        q = core.rms(q, self.q_head_norm.weight, 1e-6).to(BF16)
        kv = core.rms(self.window_kv(h)[0], self.kv_norm.weight, 1e-6).to(BF16)
        comp = self.compress_proj(h)[0]
        w = {
            "compress_pos_bias": self.compress_pos_bias,
            "kv_norm.weight": self.kv_norm.weight,
            "sink": self.sink,
        }
        ix = iq = iw = None
        if self.kind == "csa":
            ix = self.indexer_kv_proj(h)
            iq = self.indexer_q_proj(q_lat).view(T, d.ih, d.idim)
            iw = F.softplus(self.indexer_head_weights(h).float())
            w["indexer_pos_bias"] = self.indexer_pos_bias
            w["indexer_norm.weight"] = self.indexer_norm.weight
        att = self.attention[0](self.kind, q, kv, comp, ix, iq, iw, w, self.ai, self.ci, meta, bank)
        G = self.out_group.shape[0]
        grouped = torch.einsum("tgk,grk->tgr", att.reshape(T, G, -1).float(), self.out_group.float())
        return self.out_proj(grouped.to(BF16).reshape(T, -1))[0]


# ---------------------------------------------------------------------------- latent MoE


class Metis17SharedExpert(nn.Module):
    def __init__(self, D: int, intermediate: int, quant_config, prefix: str) -> None:
        super().__init__()
        self.gate_up = _proj(D, 2 * intermediate, quant_config, f"{prefix}.gate_up")
        self.down = _proj(intermediate, D, quant_config, f"{prefix}.down")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up(x)[0]
        I = gu.shape[-1] // 2
        act = (F.silu(gu[:, :I].float()) * gu[:, I:].float()).to(BF16)
        return self.down(act)[0]


class Metis17MoE(nn.Module):
    """Latent MoE shared by both passes; each pass has its own router (pass 1 with a null slot)."""

    def __init__(self, config, index: int, quant_config, prefix: str) -> None:
        super().__init__()
        D, E, L = config.hidden_size, config.n_routed_experts, config.latent_dim
        f32 = torch.float32
        self.k0 = config.num_experts_per_tok
        self.k1 = config.expert_slots
        self.router = _Linear(E + 1, D, f32)
        self.pass_router = _Linear(E + 1, D, f32)
        # Image tokens select experts with their own bias; the two biases stay per pass.
        self.terms = _Params(
            selection_bias=((E,), f32),
            pass_selection_bias=((E,), f32),
            vision_selection_bias=((E,), f32),
            pass_vision_selection_bias=((E,), f32),
            null_bias=((2,), f32),
        )
        self.latent_down = _Linear(L, D)
        self.latent_norm = _Norm(L)
        self.latent_up = _Linear(D, L)
        self.shared_expert = Metis17SharedExpert(D, config.shared_expert_intermediate_size, quant_config,
                                                 f"{prefix}.shared_expert")
        self.experts = FusedMoE(
            num_experts=E,
            top_k=max(self.k0, self.k1),
            hidden_size=L,
            intermediate_size=config.expert_intermediate_size,
            layer_id=index,
            reduce_results=True,
            # the latent feeds nothing else, but the kernel must not write over its input
            inplace=False,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
        )

    def forward(self, x: torch.Tensor, pss: int, image_mask: torch.Tensor | None = None) -> torch.Tensor:
        E = self.terms.selection_bias.shape[0]
        router = self.pass_router if pss else self.router
        logits = F.linear(x.float(), router.weight.float())
        bias = self.terms.pass_selection_bias if pss else self.terms.selection_bias
        if image_mask is not None:
            # Per token: an image pad selects with the vision bias, every other token with the text bias.
            vision = self.terms.pass_vision_selection_bias if pss else self.terms.vision_selection_bias
            bias = torch.where(image_mask[:, None], vision[None], bias[None])
        if pss == 0:
            sel, gates = core.route_pass0(logits, bias, self.k0)
        else:
            sel, gates = core.route_pass1(logits, bias, self.terms.null_bias[pss], self.k1)
            # A null slot computes nothing: point it at the token's first expert with no weight.
            sel = torch.where(gates > 0, sel, sel[:, :1])
        latent = core.rms(self.latent_down(x), self.latent_norm.weight, 1e-6).to(BF16)
        routed = self.experts(
            latent,
            StandardTopKOutput(topk_weights=gates.float(), topk_ids=sel.to(torch.int32),
                               router_logits=logits[:, :E]),
        )
        out = self.latent_up(routed.to(BF16))
        return (out.float() + self.shared_expert(x).float()).to(BF16)


# ---------------------------------------------------------------------------- blocks


class Metis17Block(nn.Module):
    def __init__(self, config, index: int, layout: Metis17Layout, attention, quant_config, prefix: str) -> None:
        super().__init__()
        D = config.hidden_size
        kind = config.layer_types[index]
        self.kind = kind
        for pss, name in enumerate(("mixer", "pass_mixer")):
            if kind == "mamba3":
                mixer = Metis17Mamba(config, quant_config, f"{prefix}.{name}", layout.mamba_slot[(index, pss)])
            else:
                kind_slot = (layout.csa_slot if kind == "csa" else layout.hca_slot)[(index, pss)]
                mixer = Metis17Attention(config, kind, quant_config, f"{prefix}.{name}",
                                         layout.attn_slot[(index, pss)], kind_slot, attention)
            self.add_module(name, mixer)
        self.mixer_connection = _Connection(config)
        self.pass_mixer_connection = _Connection(config)
        self.moe_connection = _Connection(config)
        self.pass_moe_connection = _Connection(config)
        self.mixer_norm = _Norm(config.num_passes, D)
        self.moe_norm = _Norm(config.num_passes, D)
        self.moe = Metis17MoE(config, index, quant_config, f"{prefix}.moe")


# ---------------------------------------------------------------------------- the model


def _ngram_dir(model_path: str, revision: str | None) -> str:
    """The folder holding the n-gram memory: the model folder, or its Hub snapshot."""
    if os.path.isdir(model_path) and all(os.path.isfile(os.path.join(model_path, f)) for f in NGRAM_FILES):
        return model_path
    from huggingface_hub import snapshot_download

    return snapshot_download(model_path, revision=revision, allow_patterns=list(NGRAM_FILES))


def _num_tokens_cap(context: int) -> int:
    """The most tokens one forward can feed: a prefill batch, or a whole prompt unchunked."""
    try:
        from sglang.srt.runtime_context import get_schedule

        chunk = int(get_schedule().chunked_prefill_size or 0)
        batch = int(get_schedule().max_prefill_tokens or 0)
    except Exception:
        chunk, batch = 0, 0
    return max(batch, chunk if chunk > 0 else context, 8192)


class Metis17ForCausalLM(nn.Module):
    """SGLang entry point for ``Metis17ForCausalLM`` checkpoints (Metis-1.7 Logos Research Preview)."""

    fall_back_to_pt_during_load = False
    # The model's weights; the n-gram tables in the same folder are read by the host gather.
    allow_patterns_overrides = ["model*.safetensors"]

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        parallel = get_parallel()
        if parallel.tp_size > 1 or parallel.pp_size > 1:
            raise ValueError("Metis-1.7 runs on one GPU in this release; use --tp 1 and --pp 1.")
        from sglang_metis import hooks17

        hooks17.install()
        self.config = config
        self.quant_config = quant_config
        # The reference accumulates every GEMM in FP32; BF16 split-K reductions would round them.
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        self.layout = config.layout()
        D, V = config.hidden_size, config.vocab_size
        self.embed_tokens = VocabParallelEmbedding(V, D, prefix="embed_tokens")
        self.attention = core.CompressedAttention(core.AttnDims(config), torch.device("cuda"))
        from sglang.srt.utils.offloader import get_offloader

        from sglang_metis import quant17

        quant17.building_metis17(True)
        # --cpu-offload-gb moves MoE layers to the host, front to back. The offloader brings a
        # module's weights to the GPU around that module's own forward, and the forward below
        # calls each block's MoE (the bulk of its weights) but never the block itself. Each
        # block is built and offloaded before the next, so the GPU never holds them all.
        blocks: list[Metis17Block] = []

        def moes():
            for i in range(config.num_hidden_layers):
                blocks.append(Metis17Block(config, i, self.layout, self.attention, quant_config, f"layers.{i}"))
                yield blocks[-1].moe

        try:
            wrapped = get_offloader().wrap_modules(moes())
        finally:
            quant17.building_metis17(False)
        for block, moe in zip(blocks, wrapped):
            block.moe = moe
        self.layers = nn.ModuleList(blocks)
        self.final_norm = _Norm(config.num_passes, D)
        self.loom_highway_gate = nn.Parameter(torch.empty(config.num_hidden_layers, 2, D, dtype=BF16),
                                              requires_grad=False)
        spec = dict(config.ngram_memory)
        sites = len(spec.get("injection_layers", []))
        width = len(spec["orders"]) * int(spec["tables_per_order"]) * int(spec["value_dim"])
        self.ngram_memory = nn.Module()
        self.ngram_memory.w_k = _Linear(D, width)
        self.ngram_memory.w_v = _Linear(D, width)
        self.ngram_memory.key_norms = nn.Parameter(torch.empty(sites, D, dtype=BF16), requires_grad=False)
        self.ngram_memory.query_norms = nn.Parameter(torch.empty(sites, D, dtype=BF16), requires_grad=False)
        self.injection = {int(layer): i for i, layer in enumerate(spec.get("injection_layers", []))}
        # The image path: the SigLIP2 NaFlex tower and its projector. The checkpoints keep them in
        # BF16 whatever the text weights are quantized to.
        self.vision_tower = VisionTower(dtype=BF16)
        self.vision_projector = VisionProjector(dtype=BF16)
        self.lm_head = ParallelLMHead(V, D, quant_config=quant_config, prefix="lm_head")
        self.logits_processor = LogitsProcessor(config)
        self._wkv: torch.Tensor | None = None

        path = getattr(config, "_name_or_path", None) or getattr(config, "name_or_path", "")
        host = NgramHost(_ngram_dir(str(path), getattr(config, "_commit_hash", None)), spec, V)
        host.warm()
        self.ngram = NgramPrefetch(host, _num_tokens_cap(self.layout.max_model_len), torch.device("cuda"))

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    # ------------------------------------------------------------------ the n-gram gather

    def ngram_begin(self, token_ids: np.ndarray, starts: np.ndarray, lookback: np.ndarray) -> None:
        """Called by the worker hook once a step's token ids are known (host arrays)."""
        self.ngram.start(token_ids, starts, lookback)

    def ngram_ready(self, num_tokens: int) -> torch.Tensor:
        """The step's decoded rows on the device. Never copies while a CUDA graph is captured."""
        if not torch.cuda.is_current_stream_capturing():
            self.ngram.deliver(num_tokens)
        return self.ngram.device_buf[:num_tokens]

    # ------------------------------------------------------------------ forward

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch: ForwardBatch, input_embeds=None, **_):
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            is_in_breakable_cuda_graph,
        )

        if is_in_breakable_cuda_graph():
            raise RuntimeError(
                "Metis-1.7 runs prefill eagerly: drop --cuda-graph-backend-prefill (decode still uses CUDA graphs)."
            )
        image_mask = None
        if (
            input_embeds is None
            and not forward_batch.forward_mode.is_decode()
            and forward_batch.contains_mm_inputs()
        ):
            # Read the pads before SGLang clamps the ids to the vocabulary.
            image_mask = self.image_pad_mask(input_ids, forward_batch)
            input_embeds = prepare_mm_inputs(
                input_ids,
                forward_batch,
                self,
                {},
                multimodal_model=self,
                data_embedding_funcs={Modality.IMAGE: self.get_image_feature},
            )
        hidden = self.model_forward(input_ids, positions, forward_batch, input_embeds, image_mask)
        return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)

    # ------------------------------------------------------------------ images

    @staticmethod
    def image_pad_mask(input_ids: torch.Tensor, forward_batch: ForwardBatch) -> torch.Tensor | None:
        """Which tokens of this step are image pads: their ids are the images' pad values."""
        pads = [
            item.pad_value
            for mm in forward_batch.mm_inputs
            if mm is not None
            for item in mm.mm_items
            if item.modality == Modality.IMAGE
        ]
        if not pads:
            return None
        return torch.isin(input_ids, torch.tensor(pads, dtype=input_ids.dtype, device=input_ids.device))

    def get_image_feature(self, items) -> torch.Tensor:
        """The image embeddings of the items, in order: one row per image token of each."""
        device = self.embed_tokens.weight.device
        patches = torch.cat([item.feature.reshape(-1, PATCH_DIM) for item in items])
        grids = [(int(h), int(w)) for item in items for h, w in item.image_grids.tolist()]
        features = encode_images(self.vision_tower, self.vision_projector, patches.to(device, BF16), grids)
        return features.to(self.embed_tokens.weight.dtype)

    def model_forward(self, input_ids, positions, forward_batch, input_embeds=None,
                      image_mask: torch.Tensor | None = None) -> torch.Tensor:
        c = self.config
        emb = input_embeds if input_embeds is not None else self.embed_tokens(input_ids)
        T = emb.shape[0]
        backend = get_attn_backend().linear_attn_backend
        meta = backend.step_meta(positions, T)
        bank = backend.bank
        if self._wkv is None:
            nm = self.ngram_memory
            self._wkv = torch.cat((nm.w_k.weight, nm.w_v.weight), 0)
        n, D = c.n_streams, c.hidden_size
        streams = emb.to(BF16)[:, None, :].expand(T, n, D).contiguous()
        rs = float(c.residual_scale)
        it = int(c.mhc_sinkhorn_iterations)
        gate = self.loom_highway_gate
        nm = self.ngram_memory
        ng_k = ng_v = None
        p0: list[torch.Tensor] = []
        p0_exit = None
        for pss in range(c.num_passes):
            for i, block in enumerate(self.layers):
                if pss > 0:
                    streams = (streams.float() + torch.tanh(gate[i, 0].float()) * p0[i].float()).to(BF16)
                conn = block.pass_mixer_connection if pss else block.mixer_connection
                h, mixed, wr = core.mhc_read(streams, conn.terms(), block.mixer_norm.weight[pss], it)
                site = self.injection.get(i)
                if site is not None:
                    if ng_k is None:
                        rows = self.ngram_ready(T)
                        kvn = F.linear(rows, self._wkv)
                        ng_k, ng_v = kvn[:, :D], kvn[:, D:]
                    qn = core.rms(h, nm.query_norms[site], 1e-6)
                    kn = core.rms(ng_k, nm.key_norms[site], 1e-6)
                    alpha = torch.sigmoid((qn * kn).sum(-1, keepdim=True) / (D ** 0.5))
                    h = (h.float() + alpha * ng_v.float()).to(BF16)
                mixer = block.pass_mixer if pss else block.mixer
                out = mixer(h, meta, bank)
                streams = core.mhc_write(mixed, wr, out, rs)
                conn = block.pass_moe_connection if pss else block.moe_connection
                h2, mixed2, wr2 = core.mhc_read(streams, conn.terms(), block.moe_norm.weight[pss], it)
                streams = core.mhc_write(mixed2, wr2, block.moe(h2, pss, image_mask), rs)
                if pss == 0:
                    p0.append(streams)
            if pss == 0:
                p0_exit = streams.float().mean(1)
        final = streams.float().mean(1)
        if c.num_passes > 1:
            final = final + torch.tanh(gate[c.num_hidden_layers - 1, 1].float()) * p0_exit
        return core.rms(final, self.final_norm.weight[c.num_passes - 1], c.rms_norm_eps).to(BF16)

    # ------------------------------------------------------------------ weights

    @staticmethod
    def map_checkpoint_name(name: str) -> str | None:
        """The parameter a checkpoint tensor loads into, or None for tensors text serving skips."""
        if name.startswith("ngram_memory.tables."):
            return None
        if ".moe.local_experts." in name:
            base, _, rest = name.partition(".moe.local_experts.")
            part, _, suffix = rest.partition(".")
            stem = "w13" if part == "gate_up" else "w2"
            suffix = suffix or "weight"
            if suffix == "weight":
                leaf = f"{stem}_weight"
            elif suffix in ("weight_scale", "weight_scale_2", "input_scale"):
                leaf = f"{stem}_{suffix}"
            else:
                raise KeyError(f"unexpected expert tensor {name}")
            return f"{base}.moe.experts.{leaf}"
        head, _, leaf = name.rpartition(".")
        if head.endswith("mixer") and leaf in ("dt_bias", "C_bias", "B_bias", "D"):
            return f"{head}.terms.{leaf}"
        if head.endswith(".moe") and leaf in (
            "selection_bias", "pass_selection_bias", "vision_selection_bias", "pass_vision_selection_bias", "null_bias",
        ):
            return f"{head}.terms.{leaf}"
        return name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for checkpoint_name, tensor in weights:
            name = self.map_checkpoint_name(checkpoint_name)
            if name is None:
                continue
            if name not in params:
                raise KeyError(f"{checkpoint_name} maps to {name}, which this model does not have")
            param = params[name]
            loader = getattr(param, "weight_loader", default_weight_loader)
            if ".moe.experts." in name:
                for expert in range(tensor.shape[0]):
                    one = tensor[expert]
                    if name.endswith(("w13_weight", "w13_weight_scale")):
                        half = one.shape[0] // 2
                        loader(param, one[:half], name, shard_id="w1", expert_id=expert)
                        loader(param, one[half:], name, shard_id="w3", expert_id=expert)
                    elif name.endswith(("w13_weight_scale_2", "w13_input_scale")):
                        loader(param, one, name, shard_id="w1", expert_id=expert)
                        loader(param, one, name, shard_id="w3", expert_id=expert)
                    else:
                        loader(param, one, name, shard_id="w2", expert_id=expert)
            else:
                if name.endswith(("weight_scale", "input_scale")) and tensor.shape != param.shape \
                        and tensor.numel() == param.numel():
                    # one scale per output row: the checkpoint stores [out, 1], some methods [out]
                    tensor = tensor.reshape(param.shape)
                loader(param, tensor)
            loaded.add(name)
        return loaded


EntryClass = Metis17ForCausalLM
