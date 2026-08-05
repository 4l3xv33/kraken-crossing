"""Build compact, deterministic animation sheets from the source artwork."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "kraken_crossing" / "assets" / "base"
OUT = ROOT / "kraken_crossing" / "assets" / "runtime"
SIZE = 128
FRAMES = 8


def fitted(name: str, extent: int) -> Image.Image:
    image = Image.open(BASE / name).convert("RGBA")
    alpha = image.getchannel("A")
    box = alpha.getbbox()
    if box:
        image = image.crop(box)
    image.thumbnail((extent, extent), Image.Resampling.LANCZOS)
    frame = Image.new("RGBA", (SIZE, SIZE))
    frame.alpha_composite(image, ((SIZE - image.width) // 2, (SIZE - image.height) // 2))
    return frame


def sheet(frames: list[Image.Image], name: str) -> None:
    result = Image.new("RGBA", (SIZE * len(frames), SIZE))
    for index, frame in enumerate(frames):
        result.alpha_composite(frame, (index * SIZE, 0))
    result.save(OUT / name, optimize=True)


def pulse(source: Image.Image, index: int, amount: float = 0.035) -> Image.Image:
    phase = (0, 1, 2, 1, 0, -1, -2, -1)[index]
    scale = 1 + phase * amount
    resized = source.resize((round(SIZE * scale), round(SIZE * scale)), Image.Resampling.LANCZOS)
    frame = Image.new("RGBA", (SIZE, SIZE))
    frame.alpha_composite(resized, ((SIZE - resized.width) // 2, (SIZE - resized.height) // 2))
    return frame


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ship = fitted("ship.png", 112)
    kraken = fitted("kraken.png", 118)
    whirlpool = fitted("whirlpool.png", 116)
    treasure = fitted("treasure.png", 92)

    sheet([pulse(ship, i, 0.012) for i in range(FRAMES)], "ship_idle.png")
    sheet([pulse(kraken.rotate((-2, -1, 0, 1, 2, 1, 0, -1)[i], Image.Resampling.BICUBIC), i, 0.018) for i in range(FRAMES)], "kraken_idle.png")
    sheet([whirlpool.rotate(i * 12, Image.Resampling.BICUBIC) for i in range(FRAMES)], "whirlpool.png")

    chest_frames = []
    for i in range(FRAMES):
        glow = treasure.getchannel("A").filter(ImageFilter.GaussianBlur(8 + (i % 4) * 2))
        glow_layer = Image.new("RGBA", treasure.size, (35, 225, 255, 0))
        glow_layer.putalpha(glow.point(lambda a: a // (4 if i % 4 < 2 else 3)))
        frame = Image.alpha_composite(glow_layer, ImageEnhance.Brightness(treasure).enhance(0.92 + 0.035 * (i % 4)))
        chest_frames.append(frame)
    sheet(chest_frames, "treasure.png")

    death_frames = []
    for i in range(FRAMES):
        frame = kraken.copy()
        frame.putalpha(frame.getchannel("A").point(lambda a, n=i: round(a * (FRAMES - 1 - n) / (FRAMES - 1))))
        death_frames.append(pulse(frame, i, -0.02))
    sheet(death_frames, "kraken_defeat.png")

    ocean = Image.open(BASE / "ocean.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    ocean.save(OUT / "ocean.png", optimize=True)


if __name__ == "__main__":
    main()
