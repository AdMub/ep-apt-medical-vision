"""Deterministic budgeted spatial partition; a research prototype, NOT published APT."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Region:
    y0: int
    x0: int
    y1: int
    x1: int

    @property
    def area(self) -> int:
        return (self.y1 - self.y0) * (self.x1 - self.x0)


def allocate(utility: np.ndarray, *, max_tokens: int, min_side: int = 8) -> list[Region]:
    """Split highest-utility leaf into four while respecting maximum leaf count.

    One leaf is a conceptual visual token. This is not a latency model or a
    drop-in mixed-patch ViT layer. Utility is synthetic/provided; no GT used.
    """
    scores = np.asarray(utility, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError("Utility map must be a square HxH array")
    n = scores.shape[0]
    if not np.isfinite(scores).all():
        raise ValueError("Utility map must contain only finite scores")
    if n < min_side or n & (n - 1):
        raise ValueError("Map side must be a power of two >= min_side")
    if min_side <= 0 or min_side & (min_side - 1):
        raise ValueError("min_side must be a positive power of two")
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    leaves = [Region(0, 0, n, n)]
    while len(leaves) + 3 <= max_tokens:
        eligible = [(i, r) for i, r in enumerate(leaves) if r.y1 - r.y0 >= 2 * min_side]
        if not eligible:
            break
        # Max mean utility; deterministic tie-break uses stored leaf order.
        idx, region = max(
            eligible,
            key=lambda ir: (float(scores[ir[1].y0:ir[1].y1, ir[1].x0:ir[1].x1].mean()), -ir[0]),
        )
        ym = (region.y0 + region.y1) // 2
        xm = (region.x0 + region.x1) // 2
        leaves[idx : idx + 1] = [
            Region(region.y0, region.x0, ym, xm),
            Region(region.y0, xm, ym, region.x1),
            Region(ym, region.x0, region.y1, xm),
            Region(ym, xm, region.y1, region.x1),
        ]
    return leaves


def coverage_count(regions: list[Region], side: int) -> np.ndarray:
    canvas = np.zeros((side, side), dtype=np.int32)
    for r in regions:
        canvas[r.y0 : r.y1, r.x0 : r.x1] += 1
    return canvas
