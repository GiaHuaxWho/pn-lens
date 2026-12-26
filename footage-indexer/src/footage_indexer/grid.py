"""Numbered 4x4 contact grids ([01]..[16]) sent to the vision API in ONE request."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

RED = (230, 20, 20)


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def make_grid(images: Sequence[str | Path | Image.Image], cols: int = 4, tile: int = 256,
              start_number: int = 1, gap: int = 4) -> Image.Image:
    """Tile up to cols*cols images; each tile gets a bold red [NN] label in its top-left corner.

    Tiles keep the aspect ratio of the FIRST image (letterboxed in black), long side = `tile` px.
    """
    if not images:
        raise ValueError("no images")
    loaded = [im if isinstance(im, Image.Image) else Image.open(im) for im in images]
    w0, h0 = loaded[0].size
    s = tile / max(w0, h0)
    tw, th = max(1, int(w0 * s)), max(1, int(h0 * s))
    rows = (len(loaded) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tw + (cols - 1) * gap, rows * th + (rows - 1) * gap), (24, 24, 24))
    draw = ImageDraw.Draw(grid)
    font = _font(max(14, th // 7))
    for i, im in enumerate(loaded):
        cell = Image.new("RGB", (tw, th), (0, 0, 0))
        im = im.convert("RGB")
        im.thumbnail((tw, th), Image.LANCZOS)
        cell.paste(im, ((tw - im.width) // 2, (th - im.height) // 2))
        x, y = (i % cols) * (tw + gap), (i // cols) * (th + gap)
        grid.paste(cell, (x, y))
        label = f"[{start_number + i:02d}]"
        box = draw.textbbox((0, 0), label, font=font)
        lw, lh = box[2] - box[0], box[3] - box[1]
        draw.rectangle([x, y, x + lw + 10, y + lh + 10], fill=(255, 255, 255))
        draw.text((x + 5 - box[0], y + 5 - box[1]), label, font=font, fill=RED)
    return grid
