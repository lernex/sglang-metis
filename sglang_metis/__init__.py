# SPDX-License-Identifier: Apache-2.0
"""SGLang support for Lernex's Metis models: Metis-1.6 (``Metis16ForCausalLM``) and Metis-1.7
Logos Preview (``Metis17ForCausalLM``).

Installing this package registers, through SGLang's ``sglang.srt.plugins`` entry point:

* the ``metis16`` and ``metis17`` configs and both architectures (SGLang builds the config
  itself, so no remote code runs and ``--trust-remote-code`` changes nothing),
* their hybrid state layouts: per-layer, per-pass Mamba-2 states and KV caches for 1.6; one
  state page per request for 1.7,
* the ``metis_nvfp4`` quantization method the Metis-1.7 NVFP4 folder is read with,
* for 1.7, images: a multimodal processor for OpenAI ``image_url`` parts, and the SigLIP2 tower and
  projector the model splices into the prompt's image pads,
* the ``metis`` reasoning parser (``--reasoning-parser metis``) and the ``metis`` tool-call
  parser (``--tool-call-parser metis``), which read both chat template versions,
* for 1.7, the server settings it needs: no overlap scheduling for the host n-gram memory,
  eager prefill (decode still runs in CUDA graphs), the Mamba pool sized to the memory an
  unused token KV cache would take, and the NVFP4 experts on the W4A16 Marlin MoE.
"""

__version__ = "0.3.1"

ARCHITECTURE = "Metis16ForCausalLM"
ARCHITECTURE_17 = "Metis17ForCausalLM"


def _register_config(name: str, cls) -> None:
    from sglang.srt.utils.hf_transformers.common import _CONFIG_REGISTRY
    from transformers import AutoConfig

    _CONFIG_REGISTRY[name] = cls
    try:
        AutoConfig.register(name, cls)
    except ValueError:
        pass  # already registered in this process


def _metis17_overrides(server_args, hf_config) -> dict:
    """Server settings Metis-1.7 needs, each yielding to an explicit user value where it can."""
    import os

    # The host gather reads each decode step's input ids, which must be sampled before the step
    # is scheduled.
    out = {"disable_overlap_schedule": True}
    # The NVFP4 folder's experts run W4A16 on the Marlin MoE, the precision its recorded KL was
    # measured at. SGLang picks the FP4 MoE kernel from --moe-runner-backend alone, and its
    # Blackwell default quantizes activations to FP4.
    quant = getattr(hf_config, "quantization_config", None) or {}
    nvfp4 = isinstance(quant, dict) and quant.get("quant_method") == "metis_nvfp4"
    w4a4 = os.environ.get("SGLANG_METIS_NVFP4_ACTIVATIONS", "").lower() == "fp4"
    if nvfp4 and not w4a4 and getattr(server_args, "moe_runner_backend", "auto") in (None, "auto"):
        out["moe_runner_backend"] = "marlin"
    # A request's whole state is one page in the Mamba pool and no layer uses the token KV pool,
    # so the pool gets the memory SGLang would otherwise set aside for an empty KV cache.
    try:
        from sglang.srt.arg_groups.model_override_base import resolving_view

        ratio = resolving_view(server_args).mamba_full_memory_ratio
    except (ImportError, AttributeError):
        ratio = getattr(server_args, "mamba_full_memory_ratio", None)
    if ratio is None:
        out["mamba_full_memory_ratio"] = 20.0
    return out


# SGLang's fused Mamba slot clear/copy kernel unrolls one step per 1024 elements of a slot's row
# at compile time. A Metis-1.7 page is one row of millions of elements, which Triton would spend
# many minutes compiling; such pools take SGLang's per-tensor path (one copy per page) instead.
_WIDEST_FUSED_ROW = 256 * 1024


def _install_wide_slot_fallback() -> None:
    from sglang.srt.mem_cache.memory_pool import MambaPool

    if getattr(MambaPool, "_metis17_patched", False):
        return
    original = MambaPool._should_fuse_slot_ops

    def _should_fuse_slot_ops(self) -> bool:
        if not original(self):
            return False
        wide = self.__dict__.get("_metis17_wide_rows")
        if wide is None:
            wide = max(c[0, 0].numel() for c in self.mamba_cache.conv) > _WIDEST_FUSED_ROW
            self.__dict__["_metis17_wide_rows"] = wide
        return not wide

    MambaPool._should_fuse_slot_ops = _should_fuse_slot_ops
    MambaPool._metis17_patched = True


def _install_prefill_eager() -> None:
    """Run Metis-1.7's prefill eagerly unless the user asked for a prefill CUDA graph."""
    from sglang.srt.arg_groups import cuda_graph_hook as hook

    if getattr(hook, "_metis17_patched", False):
        return
    original = hook.apply_cuda_graph_compatibility

    def apply_cuda_graph_compatibility(server_args):
        original(server_args)
        try:
            arch = hook.model_config_of(server_args).hf_config.architectures[0]
        except Exception:
            return
        if arch != ARCHITECTURE_17:
            return
        from sglang.srt.model_executor.cuda_graph_config import Backend, Phase

        if (Phase.PREFILL, "backend") in server_args._cuda_graph_config_locked:
            return
        cfg = hook.resolving_view(server_args)
        if cfg.cuda_graph_config.prefill.backend != Backend.DISABLED:
            hook.declare_resolution(
                server_args,
                "_metis17_prefill_eager",
                cuda_graph_config=hook.with_phase(cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED),
            )

    hook.apply_cuda_graph_compatibility = apply_cuda_graph_compatibility
    hook._metis17_patched = True


def _install_parser_hooks() -> None:
    """Keep the v2 markers (special tokens) in the decoded text, and learn the chat version."""
    try:
        from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    except Exception:
        return
    if getattr(OpenAIServingChat, "_metis_patched", False):
        return
    from sglang_metis import parser

    patch = OpenAIServingChat._patch_reasoning_skip_special_tokens
    init = OpenAIServingChat.__init__

    def _patch_reasoning_skip_special_tokens(self, request):
        patch(self, request)
        if getattr(self, "reasoning_parser", None) == "metis" or getattr(self, "tool_call_parser", None) == "metis":
            request.skip_special_tokens = False

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        manager = getattr(self, "tokenizer_manager", None)
        parser.note_tokenizer(getattr(manager, "tokenizer", None))

    OpenAIServingChat._patch_reasoning_skip_special_tokens = _patch_reasoning_skip_special_tokens
    OpenAIServingChat.__init__ = __init__
    OpenAIServingChat._metis_patched = True


def _register_multimodal() -> None:
    """Metis-1.7 takes images. SGLang sends a request through a multimodal processor only for an
    architecture its list of multimodal models names, and finds the processor by the model class."""
    from sglang.srt.configs.model_config import multimodal_model_archs
    from sglang.srt.managers.multimodal_processor import PROCESSOR_MAPPING

    from sglang_metis.model17 import Metis17ForCausalLM
    from sglang_metis.multimodal17 import Metis17MultimodalProcessor

    if ARCHITECTURE_17 not in multimodal_model_archs:
        multimodal_model_archs.append(ARCHITECTURE_17)
    PROCESSOR_MAPPING.setdefault(Metis17ForCausalLM, Metis17MultimodalProcessor)

    # SGLang reads a chat template as text-only unless it names an image, and then drops image
    # parts before the processor sees them. Metis-chat templates keep parts lists, so they are
    # read as "openai" format, and their image parts reach the processor.
    from sglang.srt.parser import template_manager

    detect = template_manager.detect_jinja_template_content_format
    if not getattr(detect, "_metis17", False):
        def detect_jinja_template_content_format(chat_template: str) -> str:
            if "metis-chat/" in chat_template:
                return "openai"
            return detect(chat_template)

        detect_jinja_template_content_format._metis17 = True
        template_manager.detect_jinja_template_content_format = detect_jinja_template_content_format


_METIS_ARCHITECTURES = frozenset({ARCHITECTURE, ARCHITECTURE_17})
_METIS_MODEL_TYPES = frozenset({"metis16", "metis17"})

# Every module that binds SGLang's ``get_processor`` by name at import time. Each gets the plugin's
# loader in place of the original, since a rebound name in one module does not reach the others.
_PROCESSOR_CALL_SITES = (
    "sglang.srt.utils.hf_transformers.processor",
    "sglang.srt.utils.hf_transformers",
    "sglang.srt.utils.hf_transformers_utils",
    "sglang.srt.managers.tp_worker",
    "sglang.srt.managers.scheduler",
    "sglang.srt.managers.tokenizer_manager",
    "sglang.srt.disaggregation.encoder.receiver",
)


def _is_metis_repo(name: str) -> bool:
    """Whether a local folder or a Hub id holds a Metis checkpoint, from its config.json."""
    import json
    from pathlib import Path

    try:
        if Path(name).is_dir():
            config_path = Path(name) / "config.json"
        else:
            from huggingface_hub import hf_hub_download

            config_path = Path(hf_hub_download(name, "config.json"))
        config = json.loads(config_path.read_text())
    except Exception:
        return False
    archs = set(config.get("architectures") or [])
    return bool(archs & _METIS_ARCHITECTURES) or config.get("model_type") in _METIS_MODEL_TYPES


def _install_processor_loader() -> None:
    """Load a Metis checkpoint's processor as its tokenizer, never through ``AutoProcessor``.

    SGLang's ``get_processor`` calls ``AutoProcessor`` on any repository that ships processor
    files. Those files carry an ``auto_map``, which Transformers reads as custom code unless
    ``trust_remote_code`` is set, so a Metis repository that gains the Transformers processor
    would fail to start at the default trust. The plugin's own processor needs only the tokenizer
    (it runs the vision tower itself), so for a Metis checkpoint SGLang gets the tokenizer, which
    is the same object it gets for a checkpoint with no processor files. Other models take the
    original path unchanged.
    """
    import importlib

    try:
        from sglang.srt.utils.hf_transformers import processor as hf_processor
    except ImportError:  # an SGLang that keeps get_processor elsewhere: leave its loader as it is
        return

    original = hf_processor.get_processor
    if getattr(original, "_metis17", False):
        return

    def get_processor(tokenizer_name, *args, trust_remote_code=False, **kwargs):
        if not _is_metis_repo(str(tokenizer_name)):
            return original(tokenizer_name, *args, trust_remote_code=trust_remote_code, **kwargs)
        from sglang.srt.utils.hf_transformers.tokenizer import get_tokenizer

        return get_tokenizer(
            tokenizer_name,
            tokenizer_mode=kwargs.get("tokenizer_mode", "auto"),
            trust_remote_code=False,
            tokenizer_revision=kwargs.get("revision"),
            tokenizer_backend=kwargs.get("tokenizer_backend", "huggingface"),
        )

    get_processor._metis17 = True
    for module_name in _PROCESSOR_CALL_SITES:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        if getattr(module, "get_processor", None) is original:
            module.get_processor = get_processor


def register() -> None:
    """Entry point SGLang calls in every process before it parses arguments. Idempotent."""
    from sglang.srt.configs.linear_attn_model_registry import (
        LinearAttnModelSpec,
        get_linear_attn_spec_by_arch,
        register_linear_attn_model,
    )

    from sglang_metis.config import Metis16Config
    from sglang_metis.config17 import Metis17Config

    # SGLang builds the config itself, so no remote code runs and the layer ids it sizes its
    # pools by are the plugin's. Transformers learns the types too: SGLang asks it first.
    _register_config("metis16", Metis16Config)
    _register_config("metis17", Metis17Config)
    if get_linear_attn_spec_by_arch(ARCHITECTURE) is None:
        register_linear_attn_model(
            LinearAttnModelSpec(
                config_class=Metis16Config,
                backend_class_name="sglang.srt.layers.attention.hybrid_linear_attn_backend.Mamba2AttnBackend",
                arch_names=[ARCHITECTURE],
                uses_mamba_radix_cache=True,
                support_mamba_cache=True,
            )
        )
    if get_linear_attn_spec_by_arch(ARCHITECTURE_17) is None:
        register_linear_attn_model(
            LinearAttnModelSpec(
                config_class=Metis17Config,
                backend_class_name="sglang_metis.backend17.Metis17StateBackend",
                arch_names=[ARCHITECTURE_17],
                uses_mamba_radix_cache=True,
                support_mamba_cache=True,
            )
        )

    from sglang.srt.models.registry import ModelRegistry

    if ARCHITECTURE not in ModelRegistry.models:
        from sglang_metis.model import Metis16ForCausalLM

        ModelRegistry.models[ARCHITECTURE] = Metis16ForCausalLM
    if ARCHITECTURE_17 not in ModelRegistry.models:
        from sglang_metis.model17 import Metis17ForCausalLM

        ModelRegistry.models[ARCHITECTURE_17] = Metis17ForCausalLM

    from sglang_metis import quant17

    quant17.register()

    from sglang.srt.arg_groups import model_override_base

    fns = model_override_base._MODEL_OVERRIDE_FNS.get(ARCHITECTURE_17, [])
    if _metis17_overrides not in fns:
        model_override_base.register_model_override(ARCHITECTURE_17)(_metis17_overrides)
    _install_prefill_eager()
    _install_wide_slot_fallback()
    _register_multimodal()
    _install_processor_loader()

    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    from sglang_metis.parser import MetisDetector, MetisReasoningDetector

    FunctionCallParser.ToolCallParserEnum.setdefault("metis", MetisDetector)
    ReasoningParser.DetectorMap.setdefault("metis", MetisReasoningDetector)
    _install_parser_hooks()
