"""ASCII character mapping engines: density, Sobel edge-aware, and 6D shape matching."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .config import RenderConfig
from .fonts import FontAtlas
from .preprocessing import PreparedImage


def _apply_black_point(
    indices: np.ndarray, cell_luma: np.ndarray, atlas: FontAtlas, black_point: float
) -> np.ndarray:
    space_idx = atlas.char_to_index.get(" ")
    if space_idx is not None and black_point > 0.0:
        indices = np.where(cell_luma < black_point, space_idx, indices)
    return indices.astype(np.int32, copy=False)


def map_density(
    cell_luma: np.ndarray, atlas: FontAtlas, black_point: float = 0.025
) -> np.ndarray:
    """Map cell luminance to the closest-density character in the active ramp."""
    pos = np.searchsorted(atlas.ramp_sorted_midpoints, cell_luma, side="left")
    pos = np.clip(pos, 0, len(atlas.ramp_sorted_order) - 1)
    indices = atlas.ramp_sorted_order[pos]
    return _apply_black_point(indices, cell_luma, atlas, black_point)


def map_density_subset(
    cell_luma: np.ndarray,
    atlas: FontAtlas,
    allowed_chars: str,
    black_point: float = 0.025,
) -> np.ndarray:
    """Map cell luminance using only a calm subset of characters in ``atlas``."""
    allowed = set(allowed_chars)
    subset_order = np.array(
        [int(idx) for idx in atlas.ramp_sorted_order if atlas.chars[int(idx)] in allowed],
        dtype=np.int32,
    )
    if subset_order.size < 3:
        return map_density(cell_luma, atlas, black_point=black_point)

    subset_densities = atlas.densities[subset_order]
    midpoints = (0.5 * (subset_densities[:-1] + subset_densities[1:])).astype(np.float32)
    pos = np.searchsorted(midpoints, cell_luma, side="left")
    pos = np.clip(pos, 0, len(subset_order) - 1)
    indices = subset_order[pos]
    return _apply_black_point(indices, cell_luma, atlas, black_point)


def _resize_float_box(arr: np.ndarray, cols: int, rows: int) -> np.ndarray:
    img = Image.fromarray(arr.astype(np.float32, copy=False), mode="F")
    resized = img.resize((cols, rows), Image.Resampling.BOX)
    return np.asarray(resized, dtype=np.float32)


def compute_sobel_edges(
    edge_luma: np.ndarray, rows: int, cols: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-cell dominant edge angle (0..180 deg) and gradient magnitude."""
    p = np.pad(edge_luma.astype(np.float32, copy=False), 1, mode="edge")
    smooth = (
        p[:-2, :-2]
        + 2.0 * p[:-2, 1:-1]
        + p[:-2, 2:]
        + 2.0 * p[1:-1, :-2]
        + 4.0 * p[1:-1, 1:-1]
        + 2.0 * p[1:-1, 2:]
        + p[2:, :-2]
        + 2.0 * p[2:, 1:-1]
        + p[2:, 2:]
    ) / 16.0

    sp = np.pad(smooth, 1, mode="edge")
    gx = (
        -sp[:-2, :-2]
        + sp[:-2, 2:]
        - 2.0 * sp[1:-1, :-2]
        + 2.0 * sp[1:-1, 2:]
        - sp[2:, :-2]
        + sp[2:, 2:]
    )
    gy = (
        -sp[:-2, :-2]
        - 2.0 * sp[:-2, 1:-1]
        - sp[:-2, 2:]
        + sp[2:, :-2]
        + 2.0 * sp[2:, 1:-1]
        + sp[2:, 2:]
    )

    mag = np.hypot(gx, gy)
    jxx = gx * gx
    jyy = gy * gy
    jxy = gx * gy

    jxx_cell = _resize_float_box(jxx, cols, rows)
    jyy_cell = _resize_float_box(jyy, cols, rows)
    jxy_cell = _resize_float_box(jxy, cols, rows)
    mag_cell = _resize_float_box(mag, cols, rows)

    theta_deg = (0.5 * np.degrees(np.arctan2(2.0 * jxy_cell, jxx_cell - jyy_cell))) % 180.0
    return theta_deg.astype(np.float32), mag_cell.astype(np.float32)


def map_edges(
    cell_luma: np.ndarray,
    edge_luma: np.ndarray,
    atlas: FontAtlas,
    edge_threshold: float = 0.30,
    black_point: float = 0.025,
) -> np.ndarray:
    """Map cells using density shading plus Sobel directional edge overrides."""
    rows, cols = cell_luma.shape
    indices = map_density(cell_luma, atlas, black_point=black_point).copy()
    theta_deg, mag = compute_sobel_edges(edge_luma, rows, cols)

    scale = max(float(np.percentile(mag, 99.0)), 1e-4)
    mag_norm = mag / scale
    edge_mask = (mag_norm >= edge_threshold) & (
        cell_luma >= max(black_point, 0.08)
    )

    vert_idx = atlas.char_to_index.get("|")
    slash_idx = atlas.char_to_index.get("/")
    horiz_idx = atlas.char_to_index.get("-")
    backslash_idx = atlas.char_to_index.get("\\")

    if vert_idx is not None:
        m = edge_mask & ((theta_deg < 22.5) | (theta_deg >= 157.5))
        indices[m] = vert_idx
    if slash_idx is not None:
        m = edge_mask & (theta_deg >= 22.5) & (theta_deg < 67.5)
        indices[m] = slash_idx
    if horiz_idx is not None:
        m = edge_mask & (theta_deg >= 67.5) & (theta_deg < 112.5)
        indices[m] = horiz_idx
    if backslash_idx is not None:
        m = edge_mask & (theta_deg >= 112.5) & (theta_deg < 157.5)
        indices[m] = backslash_idx

    return indices


def map_shape(
    subcell_luma: np.ndarray,
    cell_luma: np.ndarray,
    atlas: FontAtlas,
    edge_boost: float = 1.5,
    black_point: float = 0.025,
) -> np.ndarray:
    """Match 3x2 sub-cell luminance patterns against calibrated glyph shape vectors."""
    rows, cols = cell_luma.shape
    if edge_boost > 0.0:
        padded = np.pad(subcell_luma, 1, mode="edge")
        h, w = subcell_luma.shape
        local_max = np.maximum.reduce(
            [
                padded[dy : dy + h, dx : dx + w]
                for dy in range(3)
                for dx in range(3)
            ]
        )
        exponent = 1.0 + 0.75 * edge_boost
        boosted = (
            np.power(
                np.clip(subcell_luma / np.maximum(local_max, 1e-5), 0.0, 1.0),
                exponent,
            )
            * local_max
        )
        sharpened = (0.60 * boosted + 0.40 * subcell_luma).astype(np.float32)
    else:
        sharpened = subcell_luma

    s_flat = (
        sharpened.reshape(rows, 3, cols, 2)
        .transpose(0, 2, 1, 3)
        .reshape(rows * cols, 6)
        .astype(np.float32, copy=False)
    )
    v = atlas.shape_vecs[atlas.ramp_indices]
    v_norm2 = np.sum(v * v, axis=1, keepdims=True).T
    dists = v_norm2 - 2.0 * (s_flat @ v.T)
    best_ramp_pos = np.argmin(dists, axis=1)
    indices = atlas.ramp_indices[best_ramp_pos].reshape(rows, cols)

    return _apply_black_point(indices, cell_luma, atlas, black_point)


def map_image_to_ascii(
    prepared: PreparedImage, atlas: FontAtlas, config: RenderConfig
) -> np.ndarray:
    """Map a ``PreparedImage`` into glyph indices according to ``config.mode``."""
    if config.mode == "shape":
        return map_shape(
            prepared.subcell_luma,
            prepared.cell_luma,
            atlas,
            edge_boost=config.edge_boost,
            black_point=config.black_point,
        )
    if config.mode == "edge":
        return map_edges(
            prepared.cell_luma,
            prepared.edge_luma,
            atlas,
            edge_threshold=config.edge_threshold,
            black_point=config.black_point,
        )
    if config.mode == "density":
        return map_density(
            prepared.cell_luma, atlas, black_point=config.black_point
        )
    raise ValueError(f"Unsupported mapping mode: {config.mode!r}")


def indices_to_text(indices: np.ndarray, atlas: FontAtlas) -> str:
    """Convert a 2D array of glyph indices into a newline-delimited ASCII string."""
    chars = atlas.chars
    return "\n".join("".join(chars[int(idx)] for idx in row) for row in indices)
