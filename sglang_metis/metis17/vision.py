# SPDX-License-Identifier: Apache-2.0
"""Metis-1.7's image path: the SigLIP2 NaFlex tower, the 2x2 pixel-unshuffle projector into the
LLM width, and the preprocessing that turns one image into the patches and tile grids the tower
reads.

An image is resized to whole 32-pixel cells inside a pixel budget and cut into tiles of at most
512 px on a side. Each tile is flattened into 16 x 16 x 3 patches and encoded on its own patch
grid, with no padding and no mask. The projector folds every 2 x 2 block of patches into one
token, so an image of H x W pixels gives (H / 32) * (W / 32) tokens in the LLM's stream.

The layout, the normalization and the snapping rule are the ones the training data was
preprocessed with, so a served image meets the model as it did in training.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

PATCH_PX = 16
TOKEN_PX = 32
TILE_MAX_PX = 512
TILE_MAX_PATCHES = (TILE_MAX_PX // PATCH_PX) ** 2
PATCH_DIM = 3 * PATCH_PX * PATCH_PX
# The pixel budget an image is scaled into before it is cut into cells (1024 tokens at most).
MAX_PIXELS = 1_048_576


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_heads: int = 16
    num_layers: int = 27
    num_position_embeddings: int = 256
    layer_norm_eps: float = 1e-6
    llm_dim: int = 1536


SIGLIP2_NAFLEX = VisionConfig()


# ---------------------------------------------------------------------------- the tower


class _Embeddings(nn.Module):
    def __init__(self, cfg: VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.side = math.isqrt(cfg.num_position_embeddings)
        self.patch_embedding = nn.Linear(PATCH_DIM, cfg.hidden_size, dtype=dtype)
        self.position_embedding = nn.Embedding(cfg.num_position_embeddings, cfg.hidden_size, dtype=dtype)

    def resized_position(self, height: int, width: int) -> Tensor:
        weight = self.position_embedding.weight
        table = weight.reshape(self.side, self.side, -1).permute(2, 0, 1).unsqueeze(0).float()
        resized = F.interpolate(table, size=(height, width), mode="bilinear", align_corners=False, antialias=True)
        return resized.reshape(weight.shape[1], height * width).transpose(0, 1).to(weight.dtype)

    def forward(self, patches: Tensor, grids: Sequence[tuple[int, int]]) -> Tensor:
        cache: dict[tuple[int, int], Tensor] = {}
        positions = []
        for h, w in grids:
            if (h, w) not in cache:
                cache[(h, w)] = self.resized_position(h, w)
            positions.append(cache[(h, w)])
        return self.patch_embedding(patches) + torch.cat(positions, dim=0)


class _SelfAttention(nn.Module):
    def __init__(self, cfg: VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        if cfg.hidden_size % cfg.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, dtype=dtype)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, dtype=dtype)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, dtype=dtype)
        self.out_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, dtype=dtype)

    def forward(self, x: Tensor, lengths: Sequence[int]) -> Tensor:
        """Attention inside each tile only: x is the packed tiles, lengths their patch counts."""
        outs = []
        for chunk in torch.split(x, list(lengths)):
            n = chunk.shape[0]

            def heads(t: Tensor) -> Tensor:
                return t.view(n, self.num_heads, self.head_dim).transpose(0, 1).unsqueeze(0)

            o = F.scaled_dot_product_attention(
                heads(self.q_proj(chunk)), heads(self.k_proj(chunk)), heads(self.v_proj(chunk))
            )
            outs.append(o.squeeze(0).transpose(0, 1).reshape(n, -1))
        return self.out_proj(torch.cat(outs, dim=0))


class _MLP(nn.Module):
    def __init__(self, cfg: VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, dtype=dtype)
        self.fc2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class _EncoderLayer(nn.Module):
    def __init__(self, cfg: VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps, dtype=dtype)
        self.self_attn = _SelfAttention(cfg, dtype)
        self.layer_norm2 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps, dtype=dtype)
        self.mlp = _MLP(cfg, dtype)


class _Encoder(nn.Module):
    def __init__(self, cfg: VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_EncoderLayer(cfg, dtype) for _ in range(cfg.num_layers))


class VisionTower(nn.Module):
    """SigLIP2 so400m NaFlex without its pooling head. Parameter names are the checkpoint's."""

    def __init__(self, cfg: VisionConfig = SIGLIP2_NAFLEX, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.config = cfg
        self.embeddings = _Embeddings(cfg, dtype)
        self.encoder = _Encoder(cfg, dtype)
        self.post_layernorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps, dtype=dtype)

    def forward(self, patches: Tensor, grids: Sequence[tuple[int, int]]) -> Tensor:
        """Packed patches [sum(h*w), 768] and each tile's (h, w) patch grid -> [sum(h*w), hidden]."""
        grids = [(int(h), int(w)) for h, w in grids]
        lengths = [h * w for h, w in grids]
        x = self.embeddings(patches.to(dtype=self.embeddings.patch_embedding.weight.dtype), grids)
        for layer in self.encoder.layers:
            x = x + layer.self_attn(layer.layer_norm1(x), lengths)
            x = x + layer.mlp(layer.layer_norm2(x))
        return self.post_layernorm(x)


# ---------------------------------------------------------------------------- the projector


def pixel_unshuffle_2x2(features: Tensor, grids: Sequence[tuple[int, int]]) -> Tensor:
    """Fold each tile's (h, w) patch grid into (h/2, w/2) tokens of 4 * dim features, the 4-block
    ordered top-left, top-right, bottom-left, bottom-right."""
    dim = features.shape[1]
    out = []
    start = 0
    for h, w in grids:
        if h % 2 or w % 2:
            raise ValueError(f"2x2 unshuffle needs even patch grids, got {(h, w)}")
        tile = features[start : start + h * w].reshape(h // 2, 2, w // 2, 2, dim)
        out.append(tile.permute(0, 2, 1, 3, 4).reshape((h // 2) * (w // 2), 4 * dim))
        start += h * w
    if start != features.shape[0]:
        raise ValueError(f"grids describe {start} patches but {features.shape[0]} were given")
    return torch.cat(out, dim=0)


class VisionProjector(nn.Module):
    """2x2 pixel-unshuffle, then a two-layer MLP into the LLM width."""

    def __init__(self, cfg: VisionConfig = SIGLIP2_NAFLEX, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4 * cfg.hidden_size, cfg.llm_dim, dtype=dtype)
        self.fc2 = nn.Linear(cfg.llm_dim, cfg.llm_dim, dtype=dtype)

    def forward(self, features: Tensor, grids: Sequence[tuple[int, int]]) -> Tensor:
        return self.fc2(F.gelu(self.fc1(pixel_unshuffle_2x2(features, grids))))


@torch.no_grad()
def encode_images(
    tower: VisionTower, projector: VisionProjector, patches: Tensor, grids: Sequence[tuple[int, int]]
) -> Tensor:
    """Packed patches of one or more images and their tile grids -> [image tokens, llm_dim]."""
    return projector(tower(patches, grids), grids)


# ---------------------------------------------------------------------------- preprocessing


def image_size(width: int, height: int, max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """The (width, height) an image is resized to: whole 32-pixel cells, within the pixel budget."""
    scale = min(1.0, math.sqrt(max_pixels / max(1, width * height)))
    max_cells = max(1, max_pixels // (TOKEN_PX * TOKEN_PX))
    cells_w = max(1, round((width * scale) / float(TOKEN_PX)))
    cells_h = max(1, round((height * scale) / float(TOKEN_PX)))
    while cells_w * cells_h > max_cells:
        if cells_w >= cells_h and cells_w > 1:
            cells_w -= 1
        elif cells_h > 1:
            cells_h -= 1
        else:
            break
    return cells_w * TOKEN_PX, cells_h * TOKEN_PX


def image_token_count(height: int, width: int) -> int:
    if height <= 0 or width <= 0 or height % TOKEN_PX or width % TOKEN_PX:
        raise ValueError(f"image sides must be positive multiples of {TOKEN_PX}, got {height}x{width}")
    return (height // TOKEN_PX) * (width // TOKEN_PX)


def tile_boxes(height: int, width: int) -> list[tuple[int, int, int, int]]:
    """Row-major (y0, x0, th, tw) boxes of at most 512 px covering the image."""
    boxes = []
    for y0 in range(0, height, TILE_MAX_PX):
        th = min(TILE_MAX_PX, height - y0)
        for x0 in range(0, width, TILE_MAX_PX):
            boxes.append((y0, x0, th, min(TILE_MAX_PX, width - x0)))
    return boxes


def to_rgb(image):
    """A PIL image as RGB: EXIF orientation applied, transparency composited on white."""
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.split()[3])
        return canvas
    return image.convert("RGB")


@dataclass(frozen=True)
class PreparedImage:
    patches: Tensor  # float32 [sum(h*w), 768], the tiles' patches in order
    grids: tuple[tuple[int, int], ...]  # each tile's (h, w) in patches
    height: int
    width: int

    @property
    def tokens(self) -> int:
        return image_token_count(self.height, self.width)


def prepare_image(image, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """One PIL image -> the patches and tile grids the tower reads, at the size the model was trained on."""
    from PIL import Image

    rgb = to_rgb(image)
    width, height = image_size(rgb.size[0], rgb.size[1], max_pixels)
    if rgb.size != (width, height):
        rgb = rgb.resize((width, height), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.uint8)
    chunks: list[np.ndarray] = []
    grids: list[tuple[int, int]] = []
    for y0, x0, th, tw in tile_boxes(height, width):
        tile = arr[y0 : y0 + th, x0 : x0 + tw]
        flat = (
            tile.reshape(th // PATCH_PX, PATCH_PX, tw // PATCH_PX, PATCH_PX, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape((th // PATCH_PX) * (tw // PATCH_PX), PATCH_DIM)
            .astype(np.float32)
        )
        chunks.append((flat / 255.0 - 0.5) / 0.5)
        grids.append((th // PATCH_PX, tw // PATCH_PX))
    patches = torch.from_numpy(np.concatenate(chunks, axis=0))
    return PreparedImage(patches=patches, grids=tuple(grids), height=height, width=width)


__all__ = [
    "MAX_PIXELS",
    "PATCH_DIM",
    "PreparedImage",
    "SIGLIP2_NAFLEX",
    "VisionConfig",
    "VisionProjector",
    "VisionTower",
    "encode_images",
    "image_size",
    "image_token_count",
    "pixel_unshuffle_2x2",
    "prepare_image",
    "tile_boxes",
    "to_rgb",
]
