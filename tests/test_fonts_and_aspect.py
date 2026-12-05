"""Unit tests for font discovery, calibrated atlas metrics, and aspect ratio."""

from __future__ import annotations

import unittest

import numpy as np

from ascii_converter.config import resolve_ramp_chars
from ascii_converter.fonts import (
    SUPPORTED_EDGE_CHARS,
    build_font_atlas,
    compute_grid_dimensions,
    discover_monospace_font,
)


class TestFontsAndAspect(unittest.TestCase):
    def test_discover_explicit_missing_font_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            discover_monospace_font("definitely_nonexistent_font_xyz_123.ttf")

    def test_atlas_metrics_monotonic_densities_and_edge_chars(self) -> None:
        chars = resolve_ramp_chars("standard")
        atlas = build_font_atlas(
            chars=chars,
            font_size=16,
            include_edge_chars=True,
        )
        self.assertGreater(atlas.cell_w, 0)
        self.assertGreater(atlas.cell_h, 0)
        self.assertEqual(atlas.bitmaps.shape[1:], (atlas.cell_h, atlas.cell_w))
        self.assertEqual(atlas.shape_vecs.shape[1], 6)

        space_idx = atlas.char_to_index[" "]
        self.assertEqual(float(atlas.densities[space_idx]), 0.0)
        self.assertTrue(np.all(atlas.bitmaps[space_idx] == 0.0))

        # Edge override glyphs must exist even when not part of the active shading ramp.
        for edge_ch in SUPPORTED_EDGE_CHARS:
            self.assertIn(edge_ch, atlas.char_to_index)

        sorted_densities = atlas.densities[atlas.ramp_sorted_order]
        self.assertTrue(np.all(np.diff(sorted_densities) >= -1e-6))

        # Active ramp must only contain requested standard ramp chars.
        ramp_chars = {atlas.chars[i] for i in atlas.ramp_indices}
        self.assertEqual(ramp_chars, set(chars))

    def test_aspect_ratio_preserved_across_orientations(self) -> None:
        atlas = build_font_atlas(chars=resolve_ramp_chars("standard"), font_size=15)
        for img_w, img_h in ((1920, 1080), (1080, 1920), (1000, 1000)):
            cols, rows = compute_grid_dimensions(
                img_w, img_h, columns=220, cell_w=atlas.cell_w, cell_h=atlas.cell_h
            )
            rendered_ratio = (cols * atlas.cell_w) / (rows * atlas.cell_h)
            source_ratio = img_w / img_h
            rel_err = abs(rendered_ratio - source_ratio) / source_ratio
            self.assertLess(rel_err, 0.03)


if __name__ == "__main__":
    unittest.main()
