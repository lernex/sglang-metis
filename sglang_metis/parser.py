# SPDX-License-Identifier: Apache-2.0
"""Reasoning and tool-call parsing for Metis-1.6 (``metis-chat/v1``) and Metis-1.7 (``metis-chat/v2``).

One name, ``metis``, serves both: the reasoning parser reads the chat version from the served
model's tokenizer (v2 has its own ``<|think_end|>`` and ``<|tool_call_end|>`` tokens), and the
tool-call parser reads both forms as they are.

metis-chat/v2 (Metis-1.7)
-------------------------
An assistant turn opens with its mode, which the generation prompt already holds::

    <|assistant|><|think_on|><|think_start|>REASONING<|think_end|>CONTENT
    <|tool_call|><function=NAME>
    <parameter=P>
    VALUE
    </parameter>
    </function><|tool_call_end|><|end|>

Direct mode opens with ``<|assistant|><|think_off|>`` and every token is content. Every marker is
a special token, so the plugin keeps special tokens in the decoded text for ``metis``.

metis-chat/v1 (Metis-1.6)
-------------------------
An assistant turn, as the template renders it::

    <think>
    REASONING
    </think>
    CONTENT<|tool_call|><function=NAME>
    <parameter=P>
    VALUE
    </parameter>
    </function><|tool_call|><function=...>...</function><|fim_suffix|>

* Thinking mode (the default): the generation prompt already ends with ``<think>\\n``, so the
  output starts inside the reasoning, which ends at ``</think>``. Direct mode
  (``enable_thinking=false``) renders an empty think block, and every token is content.
* ``<|tool_call|>`` is a special token and ``<think>``/``</think>`` are plain text. Calls follow
  each other with nothing in between and have no closing wrapper; the turn ends with
  ``<|fim_suffix|>``, a stop token.
* A string parameter's VALUE is raw text; any other type is JSON, typed from the tool schema.

The call body is the Qwen3-Coder XML format, so the tool detector reuses SGLang's parser for it
and only changes how a call opens.
"""

from __future__ import annotations

import functools
import json
import os
import re

from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector
from sglang.srt.parser.reasoning_parser import BaseReasoningFormatDetector

TOOL_CALL = "<|tool_call|>"
V2_THINK_START = "<|think_start|>"
V2_THINK_END = "<|think_end|>"
V2_TOOL_END = "<|tool_call_end|>"

# Set from the served model's tokenizer when SGLang's chat server starts (``note_tokenizer``);
# None until then, when ``chat_v2`` reads the tokenizer files of the served model itself.
_CHAT_V2: bool | None = None


def is_metis_chat_v2(tokenizer) -> bool:
    """metis-chat/v2 has its own think-end and call-end tokens; v1's vocabulary has neither."""
    try:
        vocab = tokenizer.get_vocab()
    except Exception:
        return False
    return V2_THINK_END in vocab and V2_TOOL_END in vocab


def note_tokenizer(tokenizer) -> None:
    global _CHAT_V2
    if tokenizer is not None:
        _CHAT_V2 = is_metis_chat_v2(tokenizer)


@functools.cache
def _files_say_v2(path: str) -> bool:
    try:
        if os.path.isdir(path):
            file = os.path.join(path, "tokenizer.json")
        else:
            from huggingface_hub import hf_hub_download

            file = hf_hub_download(path, "tokenizer.json")
        with open(file) as f:
            added = {t.get("content") for t in json.load(f).get("added_tokens", [])}
        return V2_THINK_END in added and V2_TOOL_END in added
    except Exception:
        return False


def chat_v2() -> bool:
    if _CHAT_V2 is not None:
        return _CHAT_V2
    try:
        from sglang.srt.runtime_context import get_server_args

        args = get_server_args()
        path = getattr(args, "tokenizer_path", None) or getattr(args, "model_path", None)
    except Exception:
        path = None
    return bool(path) and _files_say_v2(str(path))


class MetisReasoningDetector(BaseReasoningFormatDetector):
    """``--reasoning-parser metis``"""

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        if chat_v2():
            start, end = V2_THINK_START, V2_THINK_END
            excluded = [TOOL_CALL, "<|end|>", "<|endoftext|>"]
        else:
            start, end = "<think>", "</think>"
            excluded = [TOOL_CALL, "<|fim_suffix|>", "<|endoftext|>"]
        super().__init__(
            start,
            end,
            think_excluded_tokens=excluded,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            # A call straight out of the reasoning ends it implicitly.
            tool_start_token=TOOL_CALL,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            # The template opens the think block in the prompt, so the output carries no start marker.
            thinks_internally=True,
            reasoning_default="enable_thinking",
            force_nonempty_content=force_nonempty_content,
        )


class MetisDetector(Qwen3CoderDetector):
    """``--tool-call-parser metis``: Qwen3-Coder call bodies, opened by ``<|tool_call|>``.

    v2 closes each call with ``<|tool_call_end|>``; v1 calls are unwrapped and simply follow each
    other, and v1 output never holds the v2 closing token, so one detector reads both.
    """

    def __init__(self):
        super().__init__()
        self.tool_call_start_token = TOOL_CALL
        self.tool_call_end_token = V2_TOOL_END
        self.tool_call_regex = re.compile(
            re.escape(TOOL_CALL)
            + r"(.*?)(?="
            + re.escape(V2_TOOL_END)
            + r"|"
            + re.escape(TOOL_CALL)
            + r"|$)",
            re.DOTALL,
        )

    def has_tool_call(self, text: str) -> bool:
        # With special tokens skipped the marker is gone and a call starts at <function=.
        return TOOL_CALL in text or self.tool_call_prefix in text

    def detect_and_parse(self, text, tools):
        if TOOL_CALL not in text and self.tool_call_prefix in text:
            start = text.find(self.tool_call_prefix)
            return super().detect_and_parse(text[:start] + TOOL_CALL + text[start:], tools)
        result = super().detect_and_parse(text, tools)
        if result.normal_text:
            result.normal_text = result.normal_text.replace(V2_TOOL_END, "")
        return result

    def get_structural_tag_name(self) -> str:
        return "metis"
