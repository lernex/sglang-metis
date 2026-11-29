# SPDX-License-Identifier: Apache-2.0
"""Metis-1.7's image path: preprocessing, the prompt layout, the vision routing bias, the checkpoint
names, and the SigLIP2 tower and projector against the training reference's outputs.

The tests that need files skip without them:
METIS17_MODEL_DIR     a Metis-1.7 folder (its tokenizer, and its weights for the tower tests);
METIS17_VISION_REF    a folder with the reference's outputs on fixed images: images.pt (name ->
                      uint8 HxWx3) and vision_ref.pt (name -> {"embeds": [image tokens, 1536]}),
                      the training reference's vision path on those images.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

import sglang_metis  # noqa: E402
from conftest import model_dir_17  # noqa: E402
from sglang_metis import model17  # noqa: E402
from sglang_metis.metis17 import core, vision  # noqa: E402
from sglang_metis.multimodal17 import IMAGE_MARKER, image_prompt, layout_image_prompt  # noqa: E402

sglang_metis.register()


def _rng_image(h: int, w: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(h, w, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------- preprocessing


@pytest.mark.parametrize(
    "size",
    [(100, 60), (1000, 500), (1920, 1080), (640, 4000), (3000, 3000), (33, 4097)],
)
def test_image_size_is_whole_cells_within_the_budget(size):
    width, height = size
    w, h = vision.image_size(width, height)
    assert w % 32 == 0 and h % 32 == 0 and w > 0 and h > 0
    assert (w // 32) * (h // 32) <= vision.MAX_PIXELS // (32 * 32)
    assert w * h <= vision.MAX_PIXELS


def test_small_image_snaps_to_nearest_cells():
    assert vision.image_size(100, 60) == (96, 64)


def test_tiles_and_token_count_for_a_large_image():
    # 544 x 704 is 17 x 22 cells: four tiles (512 px on the long side, the rest on the edges)
    image = vision.prepare_image(_pil(_rng_image(704, 544)))
    assert (image.height, image.width) == (704, 544)
    assert image.grids == ((32, 32), (32, 2), (12, 32), (12, 2))
    assert image.patches.shape == (sum(h * w for h, w in image.grids), vision.PATCH_DIM)
    assert image.tokens == 22 * 17 == sum((h // 2) * (w // 2) for h, w in image.grids)


def test_patches_follow_the_training_layout():
    arr = _rng_image(32, 64, seed=3)
    image = vision.prepare_image(_pil(arr))
    assert image.grids == ((2, 4),)
    flat = image.patches.numpy().reshape(2, 4, 16, 16, 3)
    # patch (py, px) holds its 16 x 16 pixels in row-major order, each value mapped to [-1, 1]
    expected = (arr.reshape(2, 16, 4, 16, 3).transpose(0, 2, 1, 3, 4).astype(np.float32) / 255.0 - 0.5) / 0.5
    np.testing.assert_allclose(flat, expected, rtol=0, atol=1e-6)


def test_transparency_is_composited_on_white():
    from PIL import Image

    rgba = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    rgb = vision.to_rgb(rgba)
    assert rgb.mode == "RGB" and rgb.getpixel((5, 5)) == (255, 255, 255)


# ---------------------------------------------------------------------------- the projector


def test_pixel_unshuffle_orders_each_2x2_block_top_left_first():
    grids = [(4, 6), (2, 2)]
    dim = 3
    feats = torch.arange(sum(h * w for h, w in grids) * dim, dtype=torch.float32).reshape(-1, dim)
    out = vision.pixel_unshuffle_2x2(feats, grids)
    expected = []
    start = 0
    for h, w in grids:
        for yb in range(h // 2):
            for xb in range(w // 2):
                block = []
                for dy in range(2):
                    for dx in range(2):
                        block.append(feats[start + (2 * yb + dy) * w + (2 * xb + dx)])
                expected.append(torch.cat(block))
        start += h * w
    torch.testing.assert_close(out, torch.stack(expected))


def test_projector_maps_to_the_llm_width():
    proj = vision.VisionProjector(dtype=torch.float32)
    out = proj(torch.randn(4 * 4, 1152), [(4, 4)])
    assert out.shape == (4, 1536)


# ---------------------------------------------------------------------------- the prompt


def test_image_prompt_places_a_marker_at_the_last_user_turn():
    text = "<|system|>be brief<|end|><|user|>What is this?<|end|><|assistant|><|think_off|>"
    got = image_prompt(text, 1)
    assert got == "<|system|>be brief<|end|><|user|>" + IMAGE_MARKER + "What is this?<|end|><|assistant|><|think_off|>"


def test_image_prompt_collapses_expanded_blocks_and_checks_the_count():
    block = "<|vision_start|>" + "<|image_pad|>" * 4 + "<|vision_end|>"
    assert image_prompt("<|user|>" + block + "hi", 1) == "<|user|>" + IMAGE_MARKER + "hi"
    with pytest.raises(ValueError):
        image_prompt("<|user|>" + block + "hi", 2)


def _tokenizer():
    d = model_dir_17()
    if d is None or not (d / "tokenizer.json").exists():
        pytest.skip("no Metis-1.7 tokenizer: set METIS17_MODEL_DIR")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(d))


def test_layout_expands_the_marker_into_the_reference_block():
    tok = _tokenizer()
    text = "<|system|>be brief<|end|><|user|>" + IMAGE_MARKER + "\nWhat is shown?<|end|><|assistant|><|think_off|>"
    ids, spans = layout_image_prompt(text, [4], tok)
    (start, end), = spans
    assert end - start + 1 == 4
    assert ids[start - 1] == 35 and ids[end + 1] == 37
    assert ids[start : end + 1] == [36, 36, 36, 36]
    assert tok.decode(ids[end + 2 :]).startswith("What is shown?")  # the text after an image is stripped


def test_layout_without_images_matches_plain_tokenization():
    tok = _tokenizer()
    text = "<|system|>be brief<|end|><|user|>Hello<|end|><|assistant|><|think_off|>"
    ids, spans = layout_image_prompt(text, [], tok)
    assert spans == [] and ids == tok(text, add_special_tokens=True)["input_ids"]


# ---------------------------------------------------------------------------- routing and names


def test_route_pass0_takes_a_bias_per_token():
    E = 8
    logits = torch.zeros(2, E + 1)
    logits[:, :E] = torch.linspace(-2.0, 2.0, E)  # distinct scores: expert 7 is the best, then 6
    bias = torch.zeros(2, E)  # [T, E]: token 0 is text (no bias), token 1 an image
    bias[1, 0] = 10.0  # the image's own bias lifts expert 0 into its top two
    sel, gates = core.route_pass0(logits, bias, 2)
    assert set(sel[0].tolist()) == {6, 7}
    assert 0 in sel[1].tolist()
    torch.testing.assert_close(gates.sum(-1), torch.ones(2))


@pytest.mark.parametrize(
    "name,expected",
    [
        ("layers.3.moe.vision_selection_bias", "layers.3.moe.terms.vision_selection_bias"),
        ("layers.3.moe.pass_vision_selection_bias", "layers.3.moe.terms.pass_vision_selection_bias"),
        ("layers.3.moe.selection_bias", "layers.3.moe.terms.selection_bias"),
        ("vision_tower.embeddings.patch_embedding.weight", "vision_tower.embeddings.patch_embedding.weight"),
        ("vision_projector.fc2.bias", "vision_projector.fc2.bias"),
        ("ngram_memory.tables.0.rows", None),
    ],
)
def test_checkpoint_names_map_to_the_model(name, expected):
    assert model17.Metis17ForCausalLM.map_checkpoint_name(name) == expected


# ---------------------------------------------------------------------------- against weights


def _vision_state(model_dir: Path) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    state: dict[str, torch.Tensor] = {}
    for path in sorted(model_dir.glob("*.safetensors")):
        if "ngram" in path.name:
            continue
        with safe_open(str(path), framework="pt") as f:
            for key in f.keys():
                if key.startswith(("vision_tower.", "vision_projector.")):
                    state[key] = f.get_tensor(key)
    return state


def _tower_in_fp32(model_dir: Path):
    state = _vision_state(model_dir)
    tower = vision.VisionTower(dtype=torch.float32)
    proj = vision.VisionProjector(dtype=torch.float32)
    tower.load_state_dict({k[len("vision_tower.") :]: v.float() for k, v in state.items() if k.startswith("vision_tower.")})
    proj.load_state_dict({k[len("vision_projector.") :]: v.float() for k, v in state.items() if k.startswith("vision_projector.")})
    return tower.eval(), proj.eval()


def _reference(name: str):
    folder = os.environ.get("METIS17_VISION_REF")
    if not folder or not (Path(folder) / "vision_ref.pt").exists():
        pytest.skip("no reference outputs: set METIS17_VISION_REF")
    images = torch.load(Path(folder) / "images.pt", weights_only=False)
    refs = torch.load(Path(folder) / "vision_ref.pt", weights_only=False)
    if name not in images or name not in refs:
        pytest.skip(f"reference has no image {name!r}")
    return images[name].numpy(), refs[name]["embeds"]


@pytest.mark.parametrize(
    "name",
    [
        "sq224_rand",
        "sq256_grad",
        "p43_288x384_rand",
        "p43_320x416_grad",
        "wide_128x384_rand",
        "tall_512x256_rand",
        "tiled_544x704_rand",
    ],
)
def test_tower_and_projector_match_the_reference(name):
    model_dir = model_dir_17(need_weights=True)
    if model_dir is None:
        pytest.skip("no weights: set METIS17_MODEL_DIR")
    arr, want = _reference(name)
    tower, proj = _tower_in_fp32(model_dir)
    image = vision.prepare_image(_pil(arr))
    with torch.no_grad():
        got = vision.encode_images(tower, proj, image.patches, image.grids)
    want = want.float()
    assert got.shape == want.shape
    rel = ((got - want).norm() / want.norm()).item()
    assert rel < 1e-3, f"relative error {rel:.2e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize(
    "name",
    [
        "sq224_rand",
        "p43_320x416_grad",
        "wide_128x384_rand",
        "tall_512x256_rand",
        "tiled_544x704_rand",
    ],
)
def test_bf16_tower_and_projector_on_the_gpu_match_the_reference(name):
    """The served path: the tower and projector in BF16 on the GPU, with BF16 patches, as
    ``get_image_feature`` runs them. The FP32 test above checks the layout; this one checks that
    the BF16 path stays near the reference.

    Measured (RTX 5070 Ti, the BF16 public repository's weights): the relative error against the
    FP32 reference is 4.3% to 8.3% on these five images. That is BF16 activation rounding through
    27 layers, not a layout error (the FP32 test is below 1e-3). The bound below is a sanity
    bound on the BF16 path, set after that measurement; it is not a precision claim. Whether the
    reference itself was computed in BF16 decides what the right target is, and that is not
    established here."""
    model_dir = model_dir_17(need_weights=True)
    if model_dir is None:
        pytest.skip("no weights: set METIS17_MODEL_DIR")
    arr, want = _reference(name)
    state = _vision_state(model_dir)
    tower = vision.VisionTower(dtype=torch.bfloat16)
    proj = vision.VisionProjector(dtype=torch.bfloat16)
    tower.load_state_dict({k[len("vision_tower.") :]: v.to(torch.bfloat16) for k, v in state.items() if k.startswith("vision_tower.")})
    proj.load_state_dict({k[len("vision_projector.") :]: v.to(torch.bfloat16) for k, v in state.items() if k.startswith("vision_projector.")})
    tower, proj = tower.cuda().eval(), proj.cuda().eval()
    image = vision.prepare_image(_pil(arr))
    with torch.no_grad():
        got = vision.encode_images(tower, proj, image.patches.to("cuda", torch.bfloat16), image.grids)
    got = got.float().cpu()
    want = want.float()
    assert got.shape == want.shape
    rel = ((got - want).norm() / want.norm()).item()
    assert rel < 0.15, f"relative error {rel:.2e}"


def _pil(arr: np.ndarray):
    from PIL import Image

    return Image.fromarray(arr, mode="RGB")


def test_metis_chat_templates_keep_their_parts_lists():
    # SGLang reads a template as text-only unless it names an image and drops image parts, so the
    # Metis-chat templates must come back as "openai" (parts lists kept), and others as before.
    from sglang.srt.parser import template_manager

    metis = "{# metis-chat/v2, the Metis-1.7 chat template #}{{ messages }}"
    assert template_manager.detect_jinja_template_content_format(metis) == "openai"
    plain = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    assert template_manager.detect_jinja_template_content_format(plain) == "string"
