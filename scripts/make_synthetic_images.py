"""Generate random geometric software-test images. NOT clinical radiographs."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def main():
    root = Path("data/synthetic/images")
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1024)
    frame = pd.read_csv("examples/fixtures/nih_synthetic.csv")
    for name in frame["Image Index"]:
        noise = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)
        Image.fromarray(noise, mode="L").save(root / name)
    print(f"Generated {len(frame)} synthetic non-medical PNGs at {root}")


if __name__ == "__main__":
    main()
