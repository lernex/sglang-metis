# SPDX-License-Identifier: Apache-2.0
"""SGLang's multimodal processor for Metis-1.7: OpenAI ``image_url`` parts in, image items out.

Each image becomes one ``MultimodalDataItem`` whose feature is its patches (BF16, the tower's own
input dtype) and whose ``image_grids`` are its tile grids. In the prompt the image is laid out as the
training data laid it out: ``<|vision_start|>``, one ``<|image_pad|>`` per token, ``<|vision_end|>``.
The pads are the item's offsets, so SGLang swaps them for the item's pad value (its radix-cache key)
and the model splices the image embeddings there.

The prompt may carry the image as a bare ``<|image_pad|>`` marker, as the expanded block, or not at
all. The chat template that renders image parts is the Metis-1.7 repository's own; until it does,
an image with no marker goes at the start of the last user turn, where an image part is listed
first, the common case.
"""

from __future__ import annotations

import asyncio
import re

import torch

from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)

from sglang_metis.metis17 import vision
from sglang_metis.model17 import Metis17ForCausalLM

VISION_START_ID = 35
IMAGE_PAD_ID = 36
VISION_END_ID = 37
IMAGE_MARKER = "<|image_pad|>"
USER_TURN = "<|user|>"
_BLOCK = re.compile(r"<\|vision_start\|>(?:<\|image_pad\|>)*<\|vision_end\|>|<\|image_pad\|>")


def image_prompt(text: str, count: int) -> str:
    """The prompt with exactly one bare ``<|image_pad|>`` marker per image, in order."""
    blocks = len(_BLOCK.findall(text))
    if blocks:
        if blocks != count:
            raise ValueError(f"the prompt has {blocks} image markers for {count} image(s)")
        return _BLOCK.sub(IMAGE_MARKER, text)
    at = text.rfind(USER_TURN)
    if at < 0:
        raise ValueError("an image needs a user turn to attach to")
    at += len(USER_TURN)
    return text[:at] + IMAGE_MARKER * count + text[at:]


def layout_image_prompt(text: str, tokens: list[int], tokenizer) -> tuple[list[int], list[tuple[int, int]]]:
    """Token ids of a prompt with one bare marker per image, and each image's pad span (inclusive).

    Text touching an image is stripped, as the training layout strips it. The first piece is
    tokenized with special tokens, as a text prompt is; the rest without.
    """
    pieces = text.split(IMAGE_MARKER)
    if len(pieces) != len(tokens) + 1:
        raise ValueError(f"the prompt has {len(pieces) - 1} image markers for {len(tokens)} image(s)")
    ids: list[int] = []
    spans: list[tuple[int, int]] = []
    last = len(pieces) - 1
    for i, piece in enumerate(pieces):
        if i > 0:
            piece = piece.lstrip()
        if i < last:
            piece = piece.rstrip()
        if piece:
            ids.extend(tokenizer(piece, add_special_tokens=i == 0)["input_ids"])
        if i < last:
            ids.append(VISION_START_ID)
            start = len(ids)
            ids.extend([IMAGE_PAD_ID] * tokens[i])
            spans.append((start, len(ids) - 1))
            ids.append(VISION_END_ID)
    return ids, spans


class Metis17MultimodalProcessor(BaseMultimodalProcessor):
    models = [Metis17ForCausalLM]
    gpu_image_decode = False

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.IM_TOKEN_ID = IMAGE_PAD_ID
        self.tokenizer = getattr(_processor, "tokenizer", _processor)
        self.mm_tokens = MultimodalSpecialTokens(
            image_token=IMAGE_MARKER,
            image_token_id=IMAGE_PAD_ID,
        ).build(_processor)

    async def process_mm_data_async(self, image_data, input_text, request_obj, *args, **kwargs):
        text = image_prompt(input_text, len(image_data))
        mm_data = await self.load_mm_data(
            prompt=text,
            multimodal_tokens=self.mm_tokens,
            image_data=image_data,
            return_text=True,
            # The alpha channel is composited on white below, as the training data was.
            discard_alpha_channel=False,
        )
        loop = asyncio.get_running_loop()
        prepared = await loop.run_in_executor(
            None, lambda: [vision.prepare_image(image) for image in mm_data.images]
        )

        ids, spans = layout_image_prompt(text, [image.tokens for image in prepared], self.tokenizer)

        items = []
        for image, span in zip(prepared, spans):
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=image.patches.to(torch.bfloat16),
                offsets=[span],
                model_specific_data={
                    "image_grids": torch.tensor(image.grids, dtype=torch.long),
                    "image_size": (image.height, image.width),
                },
            )
            item.set_pad_value()
            items.append(item)

        padded = MultimodalProcessorOutput.build_padded_input_ids(ids, items)
        items = self._prepare_mm_items_for_transport(items)
        return MultimodalProcessorOutput(
            mm_items=items,
            input_ids=ids,
            padded_input_ids=padded,
            im_token_id=IMAGE_PAD_ID,
            im_start_id=VISION_START_ID,
            im_end_id=VISION_END_ID,
        )
