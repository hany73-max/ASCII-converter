"""High-resolution vectorized PNG renderer with optional CRT phosphor bloom and scanlines."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .config import RenderConfig
from .fonts import FontAtlas

_STRIP_ROWS = 32


def _finalize_canvas(
    canvas: np.ndarray,
    fg_emission: np.ndarray | None,
    base_cell_w: int,
    config: RenderConfig,
) -> Image.Image:
    """Apply optional CRT phosphor bloom, scanlines, and padding to ``canvas``."""
    grid_h, grid_w = canvas.shape[:2]

    if fg_emission is not None:
        em_img = Image.fromarray(fg_emission, mode="RGB")
        tight = np.asarray(
            em_img.filter(
                ImageFilter.GaussianBlur(radius=max(1.2, base_cell_w * 0.32))
            ),
            dtype=np.float32,
        )
        half_w = max(1, grid_w // 2)
        half_h = max(1, grid_h // 2)
        wide_img = (
            em_img.resize((half_w, half_h), Image.Resampling.BILINEAR)
            .filter(ImageFilter.GaussianBlur(radius=max(2.0, base_cell_w * 0.65)))
            .resize((grid_w, grid_h), Image.Resampling.BILINEAR)
        )
        wide = np.asarray(wide_img, dtype=np.float32)

        c = canvas.astype(np.float32) / 255.0
        b = ((0.70 * tight + 0.65 * wide) / 255.0) * config.glow
        bloomed = 1.0 - (1.0 - c) * np.exp(-b * 1.35)
        canvas = np.clip(bloomed * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    if config.scanlines > 0.0 and grid_h > 1:
        factor = np.float32(1.0 - 0.30 * config.scanlines)
        modulated = canvas[1::2].astype(np.float32) * factor
        canvas[1::2] = np.clip(modulated + 0.5, 0.0, 255.0).astype(np.uint8)

    img = Image.fromarray(canvas, mode="RGB")
    if config.padding > 0:
        img = ImageOps.expand(img, border=config.padding, fill=config.bg_color)
    return img


def render_ascii_png(
    indices: np.ndarray,
    fg_colors: np.ndarray,
    atlas: FontAtlas,
    config: RenderConfig,
) -> Image.Image:
    """Render mapped glyph indices and RGB colors to a crisp full-color ``Image``."""
    rows, cols = indices.shape
    cell_h, cell_w = atlas.cell_h, atlas.cell_w
    grid_h = rows * cell_h
    grid_w = cols * cell_w

    canvas = np.empty((grid_h, grid_w, 3), dtype=np.uint8)
    use_glow = config.glow > 0.0
    fg_emission = np.empty((grid_h, grid_w, 3), dtype=np.uint8) if use_glow else None

    bg = np.asarray(config.bg_color, dtype=np.float32).reshape(1, 1, 3)

    for r0 in range(0, rows, _STRIP_ROWS):
        r1 = min(r0 + _STRIP_ROWS, rows)
        sr = r1 - r0
        y0 = r0 * cell_h
        y1 = r1 * cell_h

        alpha = (
            atlas.bitmaps[indices[r0:r1]]
            .transpose(0, 2, 1, 3)
            .reshape(sr * cell_h, cols * cell_w, 1)
        )
        fg = np.repeat(
            np.repeat(fg_colors[r0:r1].astype(np.float32, copy=False), cell_h, axis=0),
            cell_w,
            axis=1,
        )

        if config.bg_tint > 0.0:
            bg_strip = bg * (1.0 - config.bg_tint) + fg * config.bg_tint
        else:
            bg_strip = bg

        comp = bg_strip * (1.0 - alpha) + fg * alpha
        canvas[y0:y1] = np.clip(comp + 0.5, 0.0, 255.0).astype(np.uint8)

        if fg_emission is not None:
            fg_emission[y0:y1] = np.clip(fg * alpha + 0.5, 0.0, 255.0).astype(
                np.uint8
            )

    return _finalize_canvas(canvas, fg_emission, cell_w, config)
