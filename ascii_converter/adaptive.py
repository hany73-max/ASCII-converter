"""Uniform-font, spatially smooth complexity-adaptive ASCII mapping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RenderConfig
from .fonts import FontAtlas
from .mapping import compute_sobel_edges, map_density_subset, map_image_to_ascii
from .preprocessing import PreparedImage

CALM_SHADING_CHARS = " .:-=+*#%@"


@dataclass(frozen=True, slots=True)
class AdaptiveResult:
    """Mapped indices, smoothed colors, and local complexity diagnostics."""

    indices: np.ndarray
    fg_colors: np.ndarray
    complexity_map: np.ndarray
    detail_weight: np.ndarray
    calm_ratio: float
    detail_ratio: float


def _gaussian_blur_2d(arr: np.ndarray, radius: float) -> np.ndarray:
    """Apply a fast separable 2D Gaussian blur over a 2D ``float32`` array."""
    if radius <= 0.0:
        return arr.astype(np.float32, copy=False)

    sigma = max(float(radius), 1e-4)
    half = max(1, int(np.ceil(2.5 * sigma)))
    x = np.arange(-half, half + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2).astype(np.float32)
    kernel /= kernel.sum()

    h, w = arr.shape
    src = arr.astype(np.float32, copy=False)

    pad_x = np.pad(src, ((0, 0), (half, half)), mode="edge")
    horiz = np.zeros((h, w), dtype=np.float32)
    for k, weight in enumerate(kernel):
        horiz += weight * pad_x[:, k : k + w]

    pad_y = np.pad(horiz, ((half, half), (0, 0)), mode="edge")
    out = np.zeros((h, w), dtype=np.float32)
    for k, weight in enumerate(kernel):
        out += weight * pad_y[k : k + h, :]
    return out


def _local_3x3_std(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape
    padded = np.pad(arr.astype(np.float32, copy=False), 1, mode="edge")
    neighborhood = np.stack(
        [padded[dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3)],
        axis=0,
    )
    return neighborhood.std(axis=0).astype(np.float32)


def compute_complexity_map(prepared: PreparedImage) -> np.ndarray:
    """Compute a normalized, spatially smooth ``(rows, cols)`` complexity map."""
    cols, rows = prepared.grid_size

    local_luma_std = _local_3x3_std(prepared.cell_luma)

    sub_cells = (
        prepared.subcell_luma.reshape(rows, 3, cols, 2)
        .transpose(0, 2, 1, 3)
        .reshape(rows, cols, 6)
    )
    subcell_range = (sub_cells.max(axis=2) - sub_cells.min(axis=2)).astype(np.float32)

    rgb_norm = prepared.fg_colors / np.float32(255.0)
    local_rgb_std = np.maximum.reduce(
        [_local_3x3_std(rgb_norm[..., c]) for c in range(3)]
    )

    _, mag = compute_sobel_edges(prepared.edge_luma, rows, cols)
    if float(mag.max()) < 1e-5:
        edge_mag_norm = np.zeros((rows, cols), dtype=np.float32)
    else:
        scale = max(float(np.percentile(mag, 99.0)), 1e-4)
        edge_mag_norm = np.clip(mag / scale, 0.0, 2.0).astype(np.float32)

    raw = np.maximum.reduce(
        [
            local_luma_std * 2.4,
            subcell_range * 0.45,
            local_rgb_std * 2.0,
            edge_mag_norm * 0.45,
        ]
    )
    return np.clip(_gaussian_blur_2d(raw, radius=1.2), 0.0, 2.0).astype(np.float32)


def map_adaptive_ascii(
    prepared: PreparedImage, atlas: FontAtlas, config: RenderConfig
) -> AdaptiveResult:
    """Smoothly reduce spatial noise in calm regions while keeping intricate areas sharp."""
    complexity = compute_complexity_map(prepared)

    lo = config.adaptive_threshold * 0.45
    hi = config.adaptive_threshold * 1.45
    t = np.clip((complexity - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    detail_weight = (t * t * (3.0 - 2.0 * t)).astype(np.float32)

    r_cell = 1.1 * config.adaptive_levels
    smooth_cell_luma = _gaussian_blur_2d(prepared.cell_luma, radius=r_cell)
    smooth_subcell_luma = _gaussian_blur_2d(
        prepared.subcell_luma, radius=r_cell * 2.0
    )
    smooth_fg = np.stack(
        [
            _gaussian_blur_2d(prepared.fg_colors[..., c], radius=r_cell)
            for c in range(3)
        ],
        axis=-1,
    ).astype(np.float32)

    eff_cell_luma = (
        detail_weight * prepared.cell_luma
        + (1.0 - detail_weight) * smooth_cell_luma
    ).astype(np.float32)
    w_sub = np.repeat(np.repeat(detail_weight, 3, axis=0), 2, axis=1)
    eff_subcell_luma = (
        w_sub * prepared.subcell_luma + (1.0 - w_sub) * smooth_subcell_luma
    ).astype(np.float32)
    eff_fg = np.clip(
        detail_weight[..., None] * prepared.fg_colors
        + (1.0 - detail_weight[..., None]) * smooth_fg,
        0.0,
        255.0,
    ).astype(np.float32)

    eff_prepared = PreparedImage(
        original_size=prepared.original_size,
        grid_size=prepared.grid_size,
        subcell_luma=eff_subcell_luma,
        cell_luma=eff_cell_luma,
        edge_luma=prepared.edge_luma,
        fg_colors=eff_fg,
    )

    detailed_indices = map_image_to_ascii(eff_prepared, atlas, config)
    calm_indices = map_density_subset(
        eff_cell_luma,
        atlas,
        CALM_SHADING_CHARS,
        black_point=config.black_point,
    )
    indices = np.where(detail_weight >= 0.5, detailed_indices, calm_indices).astype(
        np.int32
    )

    calm_ratio = float((detail_weight < 0.5).mean())
    return AdaptiveResult(
        indices=indices,
        fg_colors=eff_fg,
        complexity_map=complexity,
        detail_weight=detail_weight,
        calm_ratio=calm_ratio,
        detail_ratio=1.0 - calm_ratio,
    )
