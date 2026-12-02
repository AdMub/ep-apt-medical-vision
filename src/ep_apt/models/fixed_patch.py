"""Minimal reproducible fixed-patch ViT for software-only tests.

Not a publication-grade pretrained baseline; the published APT comparisons
must share a stronger pretrained backbone and equivalent training schedule.
"""

from __future__ import annotations

import torch
from torch import nn


class TinyFixedPatchViT(nn.Module):
    def __init__(
        self,
        *,
        image_side: int = 64,
        patch_side: int = 16,
        embed_dim: int = 64,
        depth: int = 1,
        heads: int = 4,
    ) -> None:
        super().__init__()
        if image_side % patch_side or embed_dim % heads:
            raise ValueError("image_side must divide patch_side; embed_dim must divide heads")
        self.image_side = image_side
        self.patch_side = patch_side
        n = (image_side // patch_side) ** 2
        self.patch_embed = nn.Conv2d(3, embed_dim, patch_side, stride=patch_side)
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, embed_dim))
        block = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=heads, dim_feedforward=embed_dim * 2,
            dropout=0.0, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=depth, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 1))
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1:] != (3, self.image_side, self.image_side):
            raise ValueError("Expected RGB BCHW batch matching configured image size")
        tokens = self.patch_embed(image).flatten(2).transpose(1, 2)
        cls = self.cls.expand(image.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed
        return self.head(self.encoder(tokens)[:, 0])
