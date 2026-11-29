# SPDX-License-Identifier: Apache-2.0
"""``metis_nvfp4``: the Metis-1.7 NVFP4 folder's quantization, as SGLang methods.

The folder's ``quantization_config.json`` (schema ``metis.quantization/v1``) lists two kinds of
quantized tensors by pattern: the routed experts are NVFP4 (E2M1 with FP8 block scales per 16
inputs and an FP32 global scale per expert), and a fixed set of dense projections is FP8 with one
FP32 scale per output row. SGLang has a method for each: ModelOpt's NVFP4 MoE method for the
experts and the W8A8 FP8 linear method (per-row weights, per-token activations) for the rest.
Everything the patterns do not name stays BF16.

Both run with BF16 activations by default, the precision the folder's recorded "bf16_maths" KL
was measured at: the experts on ModelOpt's W4A16 Marlin path, the FP8 rows on the FP8 Marlin
kernel (weight-only). FP8 activations double that KL on this model. ``SGLANG_METIS_FP8_ACTIVATIONS=fp8``
runs the FP8 rows W8A8 instead, and ``SGLANG_METIS_NVFP4_ACTIVATIONS=fp4`` the experts W4A4 with
the folder's static input scales: faster prefill, at the folder's "fast_math" KL.
"""

from __future__ import annotations

import os
import re
from typing import Any

import torch

from sglang.srt.layers.quantization.base_config import LinearMethodBase, QuantizationConfig

NVFP4_ACTIVATIONS_ENV = "SGLANG_METIS_NVFP4_ACTIVATIONS"
FP8_ACTIVATIONS_ENV = "SGLANG_METIS_FP8_ACTIVATIONS"


class Fp8WeightOnlyLinearMethod(LinearMethodBase):
    """FP8 weights with one FP32 scale per output row, BF16 activations, on the FP8 Marlin
    kernel (SGLang's compressed-tensors W8A16 scheme, used on its own)."""

    def __init__(self) -> None:
        from compressed_tensors.quantization import QuantizationStrategy

        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a16_fp8 import (
            CompressedTensorsW8A16Fp8,
        )

        self.scheme = CompressedTensorsW8A16Fp8(strategy=QuantizationStrategy.CHANNEL, is_static_input_scheme=False)

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size,
                       params_dtype, **extra_weight_attrs):
        self.scheme.create_weights(
            layer=layer,
            input_size=input_size,
            output_partition_sizes=output_partition_sizes,
            input_size_per_partition=input_size_per_partition,
            params_dtype=params_dtype,
            weight_loader=extra_weight_attrs.get("weight_loader"),
        )

    def process_weights_after_loading(self, layer) -> None:
        self.scheme.process_weights_after_loading(layer)

    def apply(self, layer, x, bias=None):
        return self.scheme.apply_weights(layer, x, bias)


def _module_of(tensor: str) -> str:
    """The module a checkpoint tensor belongs to: ``layers.0.mixer.zx_proj.weight`` -> ``...zx_proj``."""
    return tensor[: -len(".weight")] if tensor.endswith(".weight") else tensor


class MetisNvfp4Config(QuantizationConfig):
    def __init__(self, spec: dict) -> None:
        super().__init__()
        patterns = spec.get("quantized_tensor_patterns", {})
        self.fp4 = [re.compile(p) for p in patterns.get("nvfp4", [])]
        self.fp8 = [re.compile(p) for p in patterns.get("fp8", [])]
        self.fp4_activations = os.environ.get(NVFP4_ACTIVATIONS_ENV, "").lower() == "fp4"

    @classmethod
    def get_name(cls) -> str:
        return "metis_nvfp4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 89

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MetisNvfp4Config":
        return cls(config.get("metis_spec", config))

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant):
        if isinstance(hf_quant_cfg, dict) and hf_quant_cfg.get("quant_method") == "metis_nvfp4":
            return "metis_nvfp4"
        return None

    def _matches(self, patterns, prefix: str) -> bool:
        # A pattern names a tensor; a prefix names a module (experts: the stacked bank).
        for p in patterns:
            if p.fullmatch(prefix + ".weight") or p.fullmatch(prefix):
                return True
        return False

    def _fp8_method(self):
        if os.environ.get(FP8_ACTIVATIONS_ENV, "").lower() != "fp8":
            return Fp8WeightOnlyLinearMethod()
        from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8Config, W8A8Fp8LinearMethod

        return W8A8Fp8LinearMethod(W8A8Fp8Config(is_checkpoint_fp8_serialized=True))

    def _fp4_moe_method(self):
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptFp4Config,
            ModelOptNvFp4FusedMoEMethod,
        )

        cfg = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=None,
            group_size=16,
            exclude_modules=[],
            use_per_token_activation=None if self.fp4_activations else False,
        )
        cfg.is_w4a16 = not self.fp4_activations
        return ModelOptNvFp4FusedMoEMethod(cfg)

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

        if isinstance(layer, FusedMoE):
            # the expert bank is stored as layers.{i}.moe.local_experts.{gate_up,down}
            bank = prefix.replace(".moe.experts", ".moe.local_experts")
            if self._matches(self.fp4, bank + ".gate_up"):
                return self._fp4_moe_method()
            return None
        if isinstance(layer, (LinearBase, ParallelLMHead)):
            if self._matches(self.fp8, prefix):
                return self._fp8_method()
            return UnquantizedLinearMethod()
        return None

    def get_scaled_act_names(self) -> list[str]:
        return []


# Set while a Metis-1.7 model builds its layers: the FP8 folder's dense rows (compressed-tensors)
# then take the weight-only W8A16 scheme instead of W8A8. Its experts keep SGLang's W8A8 FP8 MoE,
# which has no weight-only form.
_BUILDING_METIS17 = False


def building_metis17(active: bool) -> None:
    global _BUILDING_METIS17
    _BUILDING_METIS17 = active and os.environ.get(FP8_ACTIVATIONS_ENV, "").lower() != "fp8"


def _install_weight_only_compressed_tensors() -> None:
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

    if getattr(CompressedTensorsConfig, "_metis17_patched", False):
        return
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW8A8Fp8,
        CompressedTensorsW8A16Fp8,
    )

    original = CompressedTensorsConfig._get_scheme_from_parts

    def _get_scheme_from_parts(self, weight_quant, input_quant, format=None):
        scheme = original(self, weight_quant, input_quant, format)
        if _BUILDING_METIS17 and isinstance(scheme, CompressedTensorsW8A8Fp8):
            return CompressedTensorsW8A16Fp8(strategy=weight_quant.strategy, is_static_input_scheme=False)
        return scheme

    CompressedTensorsConfig._get_scheme_from_parts = _get_scheme_from_parts
    CompressedTensorsConfig._metis17_patched = True


def register() -> None:
    _install_weight_only_compressed_tensors()
    from sglang.srt.layers import quantization

    quantization.QUANTIZATION_METHODS.setdefault("metis_nvfp4", MetisNvfp4Config)
    quantization.BASE_QUANTIZATION_METHODS.setdefault("metis_nvfp4", MetisNvfp4Config)
