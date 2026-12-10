"""Complexity-driven quadtree adaptive resolution mapping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RenderConfig
from .fonts import FontAtlas
from .mapping import compute_sobel_edges, map_image_to_ascii
from .preprocessing import PreparedImage


@dataclass(frozen=True, slots=True)
class AdaptiveMap:
    """Multi-scale quadtree tile assignment and per-scale coverage stats."""

    rows: int
    cols: int
    scales: tuple[int, ...]
    scale_grid: np.ndarray
    level_tiles: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    coverage_by_scale: dict[int, float]

    @property
    def total_tiles(self) -> int:
        """Total number of rendered character tiles across all scales."""
        return sum(int(tiles[0].shape[0]) for tiles in self.level_tiles.values())


def _normalized_edge_magnitude(
    edge_luma: np.ndarray, rows: int, cols: int
) -> np.ndarray:
    _, mag = compute_sobel_edges(edge_luma, rows, cols)
    max_mag = float(mag.max())
    if max_mag < 1e-5:
        return np.zeros((rows, cols), dtype=np.float32)
    scale = max(float(np.percentile(mag, 99.0)), 1e-4)
    return np.clip(mag / scale, 0.0, 2.0).astype(np.float32)


def build_adaptive_map(
    prepared: PreparedImage,
    atlases: dict[int, FontAtlas],
    config: RenderConfig,
) -> AdaptiveMap:
    """Partition the grid via a top-down quadtree driven by local visual complexity."""
    cols, rows = prepared.grid_size
    scales = tuple(sorted(atlases.keys()))
    if not scales or scales[0] != 1:
        raise ValueError(f"Atlas pyramid must include scale 1, got {scales}")

    max_scale = scales[-1]
    if rows % max_scale != 0 or cols % max_scale != 0:
        raise ValueError(
            f"Grid {(cols, rows)} must be divisible by max_scale={max_scale}"
        )

    edge_mag_norm = _normalized_edge_magnitude(prepared.edge_luma, rows, cols)
    rgb_norm = prepared.fg_colors / np.float32(255.0)

    assigned = np.zeros((rows, cols), dtype=bool)
    scale_grid = np.ones((rows, cols), dtype=np.int16)

    for s in reversed(scales):
        if s == 1:
            continue
        bh = rows // s
        bw = cols // s

        sub_blocks = (
            prepared.subcell_luma.reshape(bh, 3 * s, bw, 2 * s)
            .transpose(0, 2, 1, 3)
            .reshape(bh, bw, 6 * s * s)
        )
        luma_std = sub_blocks.std(axis=2)
        luma_range = sub_blocks.max(axis=2) - sub_blocks.min(axis=2)

        rgb_blocks = (
            rgb_norm.reshape(bh, s, bw, s, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(bh, bw, s * s, 3)
        )
        color_std = rgb_blocks.std(axis=2).max(axis=2)

        edge_blocks = (
            edge_mag_norm.reshape(bh, s, bw, s)
            .transpose(0, 2, 1, 3)
            .reshape(bh, bw, s * s)
        )
        edge_peak = np.percentile(edge_blocks, 90.0, axis=2)

        complexity = np.maximum.reduce(
            [
                luma_std * 2.2,
                luma_range * 0.50,
                color_std * 1.8,
                edge_peak * 0.45,
            ]
        )

        unassigned = ~assigned.reshape(bh, s, bw, s).any(axis=(1, 3))
        accept = unassigned & (complexity <= config.adaptive_threshold)
        if np.any(accept):
            mask = np.repeat(np.repeat(accept, s, axis=0), s, axis=1)
            assigned[mask] = True
            scale_grid[mask] = s

    level_tiles: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    coverage_by_scale: dict[int, float] = {}

    for s in scales:
        chosen = scale_grid[0::s, 0::s] == s
        coverage_by_scale[s] = float((scale_grid == s).mean())

        if not np.any(chosen):
            empty_i = np.empty((0,), dtype=np.int32)
            empty_c = np.empty((0, 3), dtype=np.float32)
            level_tiles[s] = (empty_i, empty_i, empty_i, empty_c)
            continue

        if s == 1:
            prep_s = prepared
        else:
            bh = rows // s
            bw = cols // s
            sub_s = (
                prepared.subcell_luma.reshape(bh * 3, s, bw * 2, s)
                .mean(axis=(1, 3))
                .astype(np.float32)
            )
            cell_s = sub_s.reshape(bh, 3, bw, 2).mean(axis=(1, 3)).astype(np.float32)
            fg_s = (
                prepared.fg_colors.reshape(bh, s, bw, s, 3)
                .mean(axis=(1, 3))
                .astype(np.float32)
            )
            prep_s = PreparedImage(
                original_size=prepared.original_size,
                grid_size=(bw, bh),
                subcell_luma=sub_s,
                cell_luma=cell_s,
                edge_luma=prepared.edge_luma,
                fg_colors=fg_s,
            )

        indices_s = map_image_to_ascii(prep_s, atlases[s], config)
        tr, tc = np.nonzero(chosen)
        tile_rows = (tr * s).astype(np.int32)
        tile_cols = (tc * s).astype(np.int32)
        tile_glyphs = indices_s[tr, tc].astype(np.int32)
        tile_colors = prep_s.fg_colors[tr, tc].astype(np.float32)
        level_tiles[s] = (tile_rows, tile_cols, tile_glyphs, tile_colors)

    return AdaptiveMap(
        rows=rows,
        cols=cols,
        scales=scales,
        scale_grid=scale_grid,
        level_tiles=level_tiles,
        coverage_by_scale=coverage_by_scale,
    )


def adaptive_map_to_text(
    adaptive_map: AdaptiveMap, atlases: dict[int, FontAtlas]
) -> str:
    """Expand an ``AdaptiveMap`` onto its base ``(rows, cols)`` character grid."""
    grid = np.full((adaptive_map.rows, adaptive_map.cols), " ", dtype="<U1")
    for s in adaptive_map.scales:
        chars = atlases[s].chars
        tile_rows, tile_cols, tile_glyphs, _ = adaptive_map.level_tiles[s]
        for r0, c0, g in zip(tile_rows, tile_cols, tile_glyphs):
            grid[int(r0) : int(r0) + s, int(c0) : int(c0) + s] = chars[int(g)]
    return "\n".join("".join(row) for row in grid)
