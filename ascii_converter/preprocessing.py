"""Image loading, EXIF normalization, tone-mapping, and color-pop preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .config import RenderConfig, RGBColor


@dataclass(frozen=True, slots=True)
class PreparedImage:
    """Normalized luminance grids and boosted foreground colors for ASCII mapping."""

    original_size: tuple[int, int]
    grid_size: tuple[int, int]
    subcell_luma: np.ndarray
    cell_luma: np.ndarray
    edge_luma: np.ndarray
    fg_colors: np.ndarray


def load_image_rgb(path: Path, bg_color: RGBColor = (11, 12, 16)) -> Image.Image:
    """Load an image, apply EXIF orientation, and composite alpha over ``bg_color``."""
    with Image.open(path) as raw:
        transposed = ImageOps.exif_transpose(raw)
        has_alpha = transposed.mode in ("RGBA", "LA") or (
            transposed.mode == "P" and "transparency" in transposed.info
        )
        if has_alpha:
            rgba = transposed.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (*bg_color, 255))
            return Image.alpha_composite(bg, rgba).convert("RGB")
        return transposed.convert("RGB")


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Convert an ``(..., 3)`` ``float32`` RGB array in ``[0, 1]`` to HSV in ``[0, 1]``."""
    rgb = np.clip(rgb.astype(np.float32, copy=False), 0.0, 1.0)
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc

    v = maxc
    s = np.where(maxc > 1e-7, delta / np.maximum(maxc, 1e-7), 0.0)

    h = np.zeros_like(maxc)
    nonzero = delta > 1e-7
    safe_delta = np.where(nonzero, delta, 1.0)

    r_dom = nonzero & (maxc == r)
    g_dom = nonzero & (maxc == g) & ~r_dom
    b_dom = nonzero & ~r_dom & ~g_dom

    h = np.where(r_dom, ((g - b) / safe_delta) % 6.0, h)
    h = np.where(g_dom, ((b - r) / safe_delta) + 2.0, h)
    h = np.where(b_dom, ((r - g) / safe_delta) + 4.0, h)
    h = (h / 6.0) % 1.0

    return np.stack((h, s, v), axis=-1).astype(np.float32)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """Convert an ``(..., 3)`` ``float32`` HSV array in ``[0, 1]`` to RGB in ``[0, 1]``."""
    h = (hsv[..., 0].astype(np.float32, copy=False) % 1.0) * 6.0
    s = np.clip(hsv[..., 1].astype(np.float32, copy=False), 0.0, 1.0)
    v = np.clip(hsv[..., 2].astype(np.float32, copy=False), 0.0, 1.0)

    sector = np.floor(h).astype(np.int32) % 6
    f = h - np.floor(h)
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))

    r = np.choose(sector, [v, q, p, p, t, v])
    g = np.choose(sector, [t, v, v, q, p, p])
    b = np.choose(sector, [p, p, t, v, v, q])

    return np.clip(np.stack((r, g, b), axis=-1), 0.0, 1.0).astype(np.float32)


def _compute_tonemap_bounds(subcell_luma: np.ndarray) -> tuple[float, float] | None:
    p_low = float(np.percentile(subcell_luma, 0.5))
    p_high = float(np.percentile(subcell_luma, 99.5))
    if p_high - p_low <= 0.12:
        return None
    low = 0.0 if p_low < 0.05 else p_low * 0.6
    high = min(1.0, max(p_high, low + 0.25))
    return low, high


def _tonemap_luma(
    luma: np.ndarray,
    config: RenderConfig,
    auto_bounds: tuple[float, float] | None,
) -> np.ndarray:
    y = luma.astype(np.float32, copy=True)
    if config.auto_contrast and auto_bounds is not None:
        low, high = auto_bounds
        y = np.clip((y - low) / (high - low), 0.0, 1.0)
    if config.gamma != 1.0:
        y = np.power(np.clip(y, 0.0, 1.0), config.gamma)
    if config.contrast != 1.0:
        y = np.clip((y - 0.5) * config.contrast + 0.5, 0.0, 1.0)
    if config.brightness != 1.0:
        y = np.clip(y * config.brightness, 0.0, 1.0)
    if config.invert:
        y = 1.0 - y
    return y.astype(np.float32, copy=False)


def _rgb_to_luma(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(
        np.float32
    )


def prepare_image(
    img: Image.Image, cols: int, rows: int, config: RenderConfig
) -> PreparedImage:
    """Prepare sub-cell luminance, square-pixel edge luminance, and boosted colors."""
    rgb_img = img.convert("RGB") if img.mode != "RGB" else img
    orig_w, orig_h = rgb_img.size

    work_w = max(cols * 2, min(orig_w, cols * 4))
    work_h = max(rows * 3, min(orig_h, rows * 6))
    if (orig_w, orig_h) != (work_w, work_h):
        work_img = rgb_img.resize((work_w, work_h), Image.Resampling.LANCZOS)
    else:
        work_img = rgb_img

    if config.sharpness > 0.0:
        percent = int(round(65.0 * config.sharpness))
        detail_img = work_img.filter(
            ImageFilter.UnsharpMask(radius=1.1, percent=percent, threshold=2)
        )
    else:
        detail_img = work_img

    sub_img = detail_img.resize((cols * 2, rows * 3), Image.Resampling.BOX)
    raw_subcell_luma = _rgb_to_luma(sub_img)

    edge_w = cols * 2
    edge_h = max(3, int(round(edge_w * (orig_h / orig_w))))
    edge_img = detail_img.resize((edge_w, edge_h), Image.Resampling.BILINEAR)
    raw_edge_luma = _rgb_to_luma(edge_img)

    auto_bounds = (
        _compute_tonemap_bounds(raw_subcell_luma) if config.auto_contrast else None
    )
    subcell_luma = _tonemap_luma(raw_subcell_luma, config, auto_bounds)
    edge_luma = _tonemap_luma(raw_edge_luma, config, auto_bounds)
    cell_luma = (
        subcell_luma.reshape(rows, 3, cols, 2)
        .mean(axis=(1, 3))
        .astype(np.float32)
    )

    color_img = work_img.resize((cols, rows), Image.Resampling.BOX)
    color_rgb = np.asarray(color_img, dtype=np.float32) / 255.0
    hsv = rgb_to_hsv(color_rgb)

    if config.saturation == 0.0:
        hsv[..., 1] = 0.0
    elif config.saturation > 1.0:
        s = hsv[..., 1]
        hsv[..., 1] = np.clip(
            s * (1.0 + (config.saturation - 1.0) * (1.0 - 0.35 * s)), 0.0, 1.0
        )
    else:
        hsv[..., 1] = np.clip(hsv[..., 1] * config.saturation, 0.0, 1.0)

    if config.color_boost > 0.0:
        v = hsv[..., 2]
        v_floor = 0.28 * config.color_boost
        v_gamma = 1.0 - 0.45 * config.color_boost
        hsv[..., 2] = np.where(
            v > 1e-4,
            v_floor + (1.0 - v_floor) * np.power(np.clip(v, 0.0, 1.0), v_gamma),
            0.0,
        )

    if config.brightness != 1.0:
        hsv[..., 2] = np.clip(hsv[..., 2] * config.brightness, 0.0, 1.0)

    fg_colors = (hsv_to_rgb(hsv) * 255.0).astype(np.float32)

    return PreparedImage(
        original_size=(orig_w, orig_h),
        grid_size=(cols, rows),
        subcell_luma=subcell_luma,
        cell_luma=cell_luma,
        edge_luma=edge_luma,
        fg_colors=fg_colors,
    )
