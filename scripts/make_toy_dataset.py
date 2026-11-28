#!/usr/bin/env python3
"""Generate the bundled synthetic toy dataset (red vs blue shapes) used for
the preset smoke-test benchmark. Deterministic (seeded) — the same images
every run. Only creates files that don't exist yet; safe to re-run.

Not a real dataset and never presented as one: it exists so a fresh install
can verify "does every pre-made architecture build and train on THIS machine"
without downloading anything.
"""
import math
import os
import random

from PIL import Image, ImageDraw

SIZE = 48
PER_CLASS = 12
ROOT = os.path.join(os.path.dirname(__file__), "..", "backend", "data", "custom", "toy_colors")

def make_image(kind: str, seed: int) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", (SIZE, SIZE), (28 + rng.randint(0, 14),) * 3)
    draw = ImageDraw.Draw(img)
    # faint background texture so images aren't single-flat-color
    for _ in range(60):
        x, y = rng.randrange(SIZE), rng.randrange(SIZE)
        v = rng.randint(20, 70)
        draw.point((x, y), fill=(v, v, v + rng.randint(0, 10)))
    cx, cy = SIZE // 2 + rng.randint(-8, 8), SIZE // 2 + rng.randint(-8, 8)
    r = rng.randint(9, 13)
    if kind == "reds":
        shape_color = (200 + rng.randint(0, 55), 60 + rng.randint(0, 40), 55 + rng.randint(0, 30))
    else:
        shape_color = (60 + rng.randint(0, 40), 90 + rng.randint(0, 40), 205 + rng.randint(0, 50))
    if rng.random() < 0.5:
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=shape_color)
    else:
        draw.rounded_rectangle([cx - r, cy - r, cx + r, cy + r], radius=5, fill=shape_color)
    return img

def main():
    made = 0
    for kind, base in (("reds", 1000), ("blues", 2000)):
        folder = os.path.join(ROOT, kind)
        os.makedirs(folder, exist_ok=True)
        for i in range(PER_CLASS):
            path = os.path.join(folder, f"{i}.png")
            if os.path.exists(path):
                continue
            make_image(kind, base + i).save(path)
            made += 1
    total = sum(len(files) for _, _, files in os.walk(ROOT))
    print(f"toy_colors ready — {total} images in {ROOT} ({made} new)")

if __name__ == "__main__":
    main()
