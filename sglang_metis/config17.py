# SPDX-License-Identifier: Apache-2.0
"""The Metis-1.7 config as SGLang sees it.

A request's whole decode state (every Mamba-3 state and every compressed-attention cache, both
passes) is one fixed page (``metis17.layout``). SGLang sees a single Mamba layer whose state holds
that page: the FP32 fields packed in the temporal state and the BF16 fields in one conv state, so
its Mamba pool allocates the pages, its radix cache copies them, and its scheduler counts them.
``full_attention_layer_ids`` is empty: no layer uses SGLang's KV cache.

The NVFP4 folder describes its quantization in ``quantization_config.json``; the config turns it
into the ``metis_nvfp4`` method (``quant17``). The FP8 folder's compressed-tensors config is read
as it is.
"""

from __future__ import annotations

import json
import os
from math import prod

import torch
from transformers.configuration_utils import PretrainedConfig

# The longest context served unless --context-length asks for another: it sizes every page.
DEFAULT_CONTEXT = 65536


class Metis17Config(PretrainedConfig):
    model_type = "metis17"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 131072,
        hidden_size: int = 1536,
        num_hidden_layers: int = 24,
        layer_types: list[str] | None = None,
        num_passes: int = 2,
        max_passes: int = 2,
        rms_norm_eps: float = 1e-6,
        max_position_embeddings: int = 1048576,
        mamba_expand: int = 2,
        mamba_d_state: int = 128,
        mamba_head_dim: int = 64,
        mamba_n_groups: int = 1,
        mamba_rope_fraction: float = 0.5,
        mamba_chunk_size: int = 64,
        mamba_norm_eps: float = 1e-5,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 1,
        head_dim: int = 256,
        attention_query_rank: int = 512,
        attention_output_groups: int = 4,
        attention_group_rank: int = 512,
        attention_rope_dims: int = 64,
        rope_theta: float = 100000.0,
        rope_base_context: int = 4096,
        attention_window: int = 128,
        hca_ratio: int = 128,
        csa_ratio: int = 4,
        csa_top_k: int = 512,
        csa_select_stride: int = 16,
        csa_compressed_horizon: int = 128,
        indexer_heads: int = 16,
        indexer_head_dim: int = 64,
        n_streams: int = 4,
        mhc_sinkhorn_iterations: int = 20,
        mhc_dynamic: bool = True,
        residual_scale: float = 0.5,
        loom_highway: bool = True,
        latent_dim: int = 512,
        n_routed_experts: int = 320,
        num_experts_per_tok: int = 8,
        expert_slots: int = 16,
        expert_intermediate_size: int = 896,
        shared_expert_intermediate_size: int = 1280,
        ngram_memory: dict | None = None,
        tie_word_embeddings: bool = False,
        pad_token_id: int | None = 1,
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = None,
        **kwargs,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        # ``layer_types`` names this model's own mixers (mamba3, hca, csa), which Transformers'
        # validation of attention kinds rejects: it is set once the base class has validated.
        layer_types = layer_types or kwargs.pop("metis_layer_types", None)
        kinds = list(layer_types or ["mamba3"] * num_hidden_layers)
        if not set(kinds) <= {"mamba3", "hca", "csa"} or len(kinds) != num_hidden_layers:
            raise ValueError(f"Metis-1.7 layer_types must name mamba3, hca or csa per layer, got {kinds}")
        self.num_passes = num_passes
        self.max_passes = max_passes
        self.rms_norm_eps = rms_norm_eps
        # SGLang serves up to this many tokens by default; the checkpoint's own value is kept.
        self.native_max_position_embeddings = max_position_embeddings
        self.max_position_embeddings = min(int(max_position_embeddings), DEFAULT_CONTEXT)
        self.mamba_expand = mamba_expand
        self.mamba_d_state = mamba_d_state
        self.mamba_head_dim = mamba_head_dim
        self.mamba_n_groups = mamba_n_groups
        self.mamba_rope_fraction = mamba_rope_fraction
        self.mamba_chunk_size = mamba_chunk_size
        self.mamba_norm_eps = mamba_norm_eps
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.attention_query_rank = attention_query_rank
        self.attention_output_groups = attention_output_groups
        self.attention_group_rank = attention_group_rank
        self.attention_rope_dims = attention_rope_dims
        self.rope_theta = rope_theta
        self.rope_base_context = rope_base_context
        self.attention_window = attention_window
        self.hca_ratio = hca_ratio
        self.csa_ratio = csa_ratio
        self.csa_top_k = csa_top_k
        self.csa_select_stride = csa_select_stride
        self.csa_compressed_horizon = csa_compressed_horizon
        self.indexer_heads = indexer_heads
        self.indexer_head_dim = indexer_head_dim
        self.n_streams = n_streams
        self.mhc_sinkhorn_iterations = mhc_sinkhorn_iterations
        self.mhc_dynamic = mhc_dynamic
        self.residual_scale = residual_scale
        self.loom_highway = loom_highway
        self.latent_dim = latent_dim
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.expert_slots = expert_slots
        self.expert_intermediate_size = expert_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.ngram_memory = dict(ngram_memory or {})
        name_or_path = kwargs.get("name_or_path") or kwargs.get("_name_or_path")
        if "quantization_config" not in kwargs and name_or_path:
            spec = read_metis_quantization(str(name_or_path), kwargs)
            if spec is not None:
                kwargs["quantization_config"] = {"quant_method": "metis_nvfp4", "metis_spec": spec}
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.layer_types = kinds
        self.metis_layer_types = kinds

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        config = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        if getattr(config, "quantization_config", None) is None:
            spec = read_metis_quantization(str(pretrained_model_name_or_path), kwargs)
            if spec is not None:
                config.quantization_config = {"quant_method": "metis_nvfp4", "metis_spec": spec}
        return config

    def to_dict(self):
        out = super().to_dict()
        out["max_position_embeddings"] = out.pop("native_max_position_embeddings", out["max_position_embeddings"])
        out.pop("metis_layer_types", None)
        return out

    # ------------------------------------------------------------------ SGLang's view

    @property
    def full_attention_layer_ids(self) -> list[int]:
        return []

    @property
    def mamba_layer_ids(self) -> list[int]:
        return [0]

    def served_context(self) -> int:
        try:
            from sglang.srt.runtime_context import get_model

            asked = get_model().context_length
        except Exception:
            asked = None
        return int(asked or self.max_position_embeddings)

    def layout(self):
        from sglang_metis.metis17.layout import Metis17Layout

        return Metis17Layout(self, self.served_context())

    @property
    def mamba2_cache_params(self):
        from sglang.srt.configs.mamba_utils import (
            Mamba2CacheParams,
            Mamba2StateDType,
            Mamba2StateShape,
        )

        layout = self.layout()
        fp32 = sum(prod(f.shape) for f in layout.fields if f.dtype == torch.float32)
        bf16 = sum(prod(f.shape) for f in layout.fields if f.dtype == torch.bfloat16)
        shape = Mamba2StateShape(
            conv=[(1, bf16)],
            temporal=(1, 1, fp32),
            intermediate_size=1,
            conv_dim=1,
            ssm_state_size=1,
            num_heads=1,
            head_dim=1,
            state_size=1,
            conv_kernel=2,
        )
        dtype = Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32)
        return Mamba2CacheParams(shape=shape, layers=[0], dtype=dtype)


def read_metis_quantization(name_or_path: str, kwargs: dict) -> dict | None:
    """The folder's ``quantization_config.json`` if it is a Metis NVFP4 one, else None."""
    path = os.path.join(name_or_path, "quantization_config.json")
    if not os.path.isdir(name_or_path):
        try:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(name_or_path, "quantization_config.json", revision=kwargs.get("revision"))
        except Exception:  # offline, gated or missing: the folder is not quantized this way
            return None
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        spec = json.load(f)
    if spec.get("schema") != "metis.quantization/v1" or spec.get("scheme") != "nvfp4":
        return None
    return spec
