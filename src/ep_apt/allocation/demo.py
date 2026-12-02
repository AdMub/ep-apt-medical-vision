"""Visual smoke demo with deliberately synthetic patterns, no radiographs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .quadtree import allocate


def main() -> None:
    ap = argparse.ArgumentParser(description="Visualize a non-APT budget allocation prototype")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", type=Path, default=Path("outputs/synthetic_allocation.png"))
    args = ap.parse_args()
    # A small, high-utility square, not a fabricated clinical lesion.
    heat = np.zeros((args.size, args.size), dtype=np.float32)
    heat[args.size // 4 : args.size // 2, args.size // 4 : args.size // 2] = 1.0
    regions = allocate(heat, max_tokens=args.max_tokens)
    canvas = Image.fromarray(np.uint8(heat * 145 + 40), mode="L").convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for r in regions:
        draw.rectangle((r.x0, r.y0, r.x1 - 1, r.y1 - 1), outline="yellow", width=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(f"Synthetic example only: {len(regions)} regions / budget {args.max_tokens} → {args.out}")


if __name__ == "__main__":
    main()
