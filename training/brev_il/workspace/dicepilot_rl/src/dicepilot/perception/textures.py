"""Face textures for the D2 dice perception renders: two looks x 4 colours x numerals 1-6 (6 underlined).

  wood    : muted colour with a slight brown tint and visible grain, cream numeral (rendered matte, roughness 0.65)
  plastic : saturated flat colour, pure white numeral (rendered glossy, roughness 0.22 + clearcoat)
Same font (DejaVu Sans Bold) for both, so the comparison isolates colour/gloss rather than typography.
Run on the host (the sim container has no fonts):
  envs/vision/bin/python src/dicepilot/perception/textures.py      # -> outputs/dice_vlm/textures/{wood,plastic}/<colour>_<n>.png
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
OUT = os.path.join(ROOT, "outputs", "dice_vlm", "textures")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
N = 512
LOOKS = {
    "wood": {"red": (180, 48, 38), "yellow": (222, 172, 52), "green": (52, 128, 62), "blue": (40, 72, 150)},
    "plastic": {"red": (222, 16, 24), "yellow": (255, 206, 0), "green": (0, 158, 70), "blue": (0, 72, 214)},
}
INK = {"wood": (246, 240, 224), "plastic": (255, 255, 255)}
WOOD_TINT = np.array([150, 105, 60], float)


def centered(dr, cx, cy, text, font, fill):
    x0, y0, x1, y1 = dr.textbbox((0, 0), text, font=font)
    dr.text((cx - (x1 - x0) / 2 - x0, cy - (y1 - y0) / 2 - y0), text, fill=fill, font=font)


def face(look, rgb, num, seed):
    rng = np.random.default_rng(seed)
    if look == "wood":
        y = np.arange(N)[:, None]
        phase = rng.normal(0, 0.6, (1, N)).cumsum(1) * 0.05
        grain = 0.08 * np.sin(y / N * 46 + phase) + 0.03 * np.sin(y / N * 170 + 2 * phase) + rng.normal(0, 0.02, (N, N))
        base = 0.85 * np.array(rgb, float) + 0.15 * WOOD_TINT
        img = np.clip(base[None, None] * (1 + grain[..., None]), 0, 255)
    else:
        img = np.clip(np.array(rgb, float)[None, None] * (1 + rng.normal(0, 0.006, (N, N))[..., None]), 0, 255)
    img = Image.fromarray(img.astype(np.uint8))
    dr = ImageDraw.Draw(img)
    centered(dr, N / 2, N / 2 - (12 if num == 6 else 0), str(num), ImageFont.truetype(FONT, 320), INK[look])
    if num == 6:
        dr.rectangle([N / 2 - 70, N / 2 + 148, N / 2 + 70, N / 2 + 170], fill=INK[look])
    edge = Image.new("L", (N, N), 0)  # darker bevel band so cube edges read (both looks)
    ImageDraw.Draw(edge).rectangle([0, 0, N - 1, N - 1], outline=255, width=14 if look == "wood" else 10)
    edge = edge.filter(ImageFilter.GaussianBlur(8 if look == "wood" else 6))
    dark = Image.new("RGB", (N, N), tuple(int(c * (0.6 if look == "wood" else 0.72)) for c in rgb))
    return Image.composite(dark, img, edge)


def main():
    for li, (look, cols) in enumerate(LOOKS.items()):
        os.makedirs(os.path.join(OUT, look), exist_ok=True)
        for ci, (name, rgb) in enumerate(cols.items()):
            for n in range(1, 7):
                face(look, rgb, n, 100 * li + 10 * ci + n).save(os.path.join(OUT, look, f"{name}_{n}.png"))
    print(f"wrote {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
