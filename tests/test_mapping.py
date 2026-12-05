"""Unit tests for density, Sobel edge-aware, and 6D shape-matching mappers."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from ascii_converter.config import RenderConfig, resolve_ramp_chars
from ascii_converter.fonts import build_font_atlas
from ascii_converter.mapping import (
    indices_to_text,
    map_density,
    map_edges,
    map_shape,
)
from ascii_converter.preprocessing import prepare_image


class TestMapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.atlas = build_font_atlas(
            chars=resolve_ramp_chars("standard"),
            font_size=16,
            include_edge_chars=True,
        )

    def test_density_mapping_extremes(self) -> None:
        luma = np.array([[0.0, 1.0]], dtype=np.float32)
        indices = map_density(luma, self.atlas, black_point=0.02)
        dark_ch = self.atlas.chars[int(indices[0, 0])]
        bright_ch = self.atlas.chars[int(indices[0, 1])]
        self.assertEqual(dark_ch, " ")
        self.assertEqual(
            bright_ch, self.atlas.chars[int(self.atlas.ramp_sorted_order[-1])]
        )

    def test_edge_mode_detects_four_orientations(self) -> None:
        cols, rows = 24, 12
        cases = []

        # 1. Vertical step edge -> '|'
        vert = np.zeros((120, 120), dtype=np.uint8)
        vert[:, 60:] = 255
        cases.append((vert, "|", (rows // 2, cols // 2)))

        # 2. Horizontal step edge -> '-'
        horiz = np.zeros((120, 120), dtype=np.uint8)
        horiz[60:, :] = 255
        cases.append((horiz, "-", (rows // 2, cols // 2)))

        # 3. Bottom-left to top-right diagonal edge -> '/'
        yy, xx = np.mgrid[0:120, 0:120]
        diag_slash = np.where((xx + yy) >= 120, 255, 0).astype(np.uint8)
        cases.append((diag_slash, "/", (rows // 2, cols // 2)))

        # 4. Top-left to bottom-right diagonal edge -> '\'
        diag_bslash = np.where(yy >= xx, 255, 0).astype(np.uint8)
        cases.append((diag_bslash, "\\", (rows // 2, cols // 2)))

        cfg = RenderConfig(
            columns=cols,
            mode="edge",
            ramp="standard",
            auto_contrast=False,
            contrast=1.0,
            gamma=1.0,
            sharpness=0.0,
            edge_threshold=0.25,
        )
        for arr, expected_char, (cy, cx) in cases:
            img = Image.fromarray(arr, mode="L").convert("RGB")
            prep = prepare_image(img, cols=cols, rows=rows, config=cfg)
            idx = map_edges(
                prep.cell_luma,
                prep.edge_luma,
                self.atlas,
                edge_threshold=cfg.edge_threshold,
                black_point=cfg.black_point,
            )
            patch = [
                self.atlas.chars[int(idx[r, c])]
                for r in range(cy - 1, cy + 2)
                for c in range(cx - 1, cx + 2)
            ]
            self.assertIn(
                expected_char,
                patch,
                f"Expected {expected_char!r} near center, got {patch}",
            )

    def test_shape_mode_distinguishes_top_vs_bottom_half_and_black_point(self) -> None:
        detailed_atlas = build_font_atlas(
            chars=resolve_ramp_chars("detailed"),
            font_size=16,
        )
        subcell = np.zeros((6, 4), dtype=np.float32)
        # Row 0: left cell has top 2 subcell rows bright; right cell has bottom 2 subcell rows bright
        subcell[0:2, 0:2] = 1.0
        subcell[1:3, 2:4] = 1.0
        cell_luma = subcell.reshape(2, 3, 2, 2).mean(axis=(1, 3))

        indices = map_shape(
            subcell, cell_luma, detailed_atlas, edge_boost=1.5, black_point=0.02
        )
        self.assertEqual(detailed_atlas.chars[int(indices[1, 0])], " ")
        self.assertEqual(detailed_atlas.chars[int(indices[1, 1])], " ")
        top_vec = detailed_atlas.shape_vecs[int(indices[0, 0])]
        bot_vec = detailed_atlas.shape_vecs[int(indices[0, 1])]
        self.assertGreater(top_vec[0] + top_vec[1], top_vec[4] + top_vec[5])
        self.assertGreater(bot_vec[4] + bot_vec[5], bot_vec[0] + bot_vec[1])

        text = indices_to_text(indices, detailed_atlas)
        self.assertEqual(len(text.splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
