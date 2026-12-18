"""Generate a clean multi-resolution Windows .ico icon for Intent3D Studio using Pillow."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw


def make_icon(output_path: Path) -> None:
    """Render a crisp geometric isometric cube icon and save as multi-size .ico."""
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Dark rounded square badge (#16181c)
    pad = 24
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=104,
        fill=(22, 24, 28, 255),
    )

    # Isometric cube coordinates centered in badge
    cx, cy = size * 0.5, size * 0.51
    r = 156.0
    dx = r * math.cos(math.radians(30))
    dy = r * math.sin(math.radians(30))

    top = (cx, cy - r)
    top_r = (cx + dx, cy - dy)
    bot_r = (cx + dx, cy + dy)
    bot = (cx, cy + r)
    bot_l = (cx - dx, cy + dy)
    top_l = (cx - dx, cy - dy)
    center = (cx, cy)

    # Subtle shaded faces (light silver top, cool gray left, warm brass right accent)
    draw.polygon([top, top_r, center, top_l], fill=(242, 244, 247, 255))
    draw.polygon([top_l, center, bot, bot_l], fill=(176, 182, 192, 255))
    draw.polygon([center, top_r, bot_r, bot], fill=(208, 165, 76, 255))

    # Crisp outline strokes
    stroke = (22, 24, 28, 255)
    for a, b in (
        (top, top_r),
        (top_r, bot_r),
        (bot_r, bot),
        (bot, bot_l),
        (bot_l, top_l),
        (top_l, top),
        (center, top_l),
        (center, top_r),
        (center, bot),
    ):
        draw.line([a, b], fill=stroke, width=10)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(
        output_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"Generated Windows icon -> {output_path}")


if __name__ == "__main__":
    make_icon(Path(__file__).resolve().parent / "intent3d.ico")
