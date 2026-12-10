"""Unit tests for complexity-driven quadtree adaptive resolution."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

from ascii_converter.adaptive import adaptive_map_to_text, build_adaptive_map
from ascii_converter.cli import main as cli_main
from ascii_converter.config import RenderConfig, get_preset_config, resolve_ramp_chars
from ascii_converter.fonts import build_font_atlas_pyramid, compute_grid_dimensions
from ascii_converter.preprocessing import prepare_image
from ascii_converter.renderer import render_adaptive_png


class TestAdaptiveResolution(unittest.TestCase):
    def test_config_validation_and_adaptive_preset(self) -> None:
        preset = get_preset_config("adaptive")
        self.assertTrue(preset.adaptive)
        self.assertEqual(preset.adaptive_levels, 2)

        for bad_thresh in (0.0, -0.1, 1.2):
            with self.assertRaises(ValueError):
                RenderConfig(adaptive=True, adaptive_threshold=bad_thresh)

        for bad_levels in (1, 5):
            with self.assertRaises(ValueError):
                RenderConfig(adaptive=True, adaptive_levels=bad_levels)

    def test_font_atlas_pyramid_exact_multi_scale_alignment(self) -> None:
        chars = resolve_ramp_chars("standard")
        pyramid = build_font_atlas_pyramid(chars=chars, font_size=15, levels=4)
        self.assertEqual(tuple(sorted(pyramid.keys())), (1, 2, 4, 8))

        base = pyramid[1]
        for scale, atlas in pyramid.items():
            self.assertEqual(atlas.cell_w, base.cell_w * scale)
            self.assertEqual(atlas.cell_h, base.cell_h * scale)
            self.assertEqual(
                atlas.bitmaps.shape[1:], (base.cell_h * scale, base.cell_w * scale)
            )

    def test_grid_alignment_to_max_scale(self) -> None:
        cols, rows = compute_grid_dimensions(
            1920, 1080, columns=242, cell_w=9, cell_h=18, align_multiple=4
        )
        self.assertEqual(cols % 4, 0)
        self.assertEqual(rows % 4, 0)

    def test_flat_vs_noisy_vs_split_complexity_routing(self) -> None:
        cfg = RenderConfig(
            columns=32,
            adaptive=True,
            adaptive_threshold=0.14,
            adaptive_levels=3,
            auto_contrast=False,
        )
        atlases = build_font_atlas_pyramid(
            resolve_ramp_chars(cfg.ramp), cfg.font_size, levels=cfg.adaptive_levels
        )
        cols, rows = 32, 16

        # 1. Flat image -> 100% coarsest 4x scale
        flat_img = Image.new("RGB", (320, 320), (140, 150, 165))
        flat_prep = prepare_image(flat_img, cols=cols, rows=rows, config=cfg)
        flat_map = build_adaptive_map(flat_prep, atlases, cfg)
        self.assertAlmostEqual(flat_map.coverage_by_scale[4], 1.0)
        self.assertEqual(flat_map.total_tiles, (rows // 4) * (cols // 4))

        # 2. High-frequency checkerboard -> 100% finest 1x scale
        yy, xx = np.mgrid[0:160, 0:320]
        checker = (((xx // 4) + (yy // 4)) % 2 * 255).astype(np.uint8)
        noisy_img = Image.fromarray(np.stack([checker] * 3, axis=-1), mode="RGB")
        noisy_prep = prepare_image(noisy_img, cols=cols, rows=rows, config=cfg)
        noisy_map = build_adaptive_map(noisy_prep, atlases, cfg)
        self.assertAlmostEqual(noisy_map.coverage_by_scale[1], 1.0)

        # 3. Split image (left half flat, right half noisy) -> coarse left, fine right
        split_arr = np.full((160, 320, 3), 120, dtype=np.uint8)
        split_arr[:, 160:] = np.stack([checker[:, 160:]] * 3, axis=-1)
        split_img = Image.fromarray(split_arr, mode="RGB")
        split_prep = prepare_image(split_img, cols=cols, rows=rows, config=cfg)
        split_map = build_adaptive_map(split_prep, atlases, cfg)
        self.assertGreater(split_map.coverage_by_scale[4], 0.35)
        self.assertGreater(split_map.coverage_by_scale[1], 0.35)
        self.assertTrue(np.all(split_map.scale_grid[:, : cols // 2 - 4] == 4))
        self.assertTrue(np.all(split_map.scale_grid[:, cols // 2 :] == 1))

    def test_threshold_monotonicity_and_renderer_modes(self) -> None:
        yy, xx = np.mgrid[0:160, 0:320]
        arr = np.zeros((160, 320, 3), dtype=np.uint8)
        arr[..., 0] = np.clip((xx * 255) // 320, 0, 255).astype(np.uint8)
        arr[..., 1] = np.where((xx > 180) & ((yy // 5) % 2 == 0), 220, 60)
        arr[..., 2] = 100
        img = Image.fromarray(arr, mode="RGB")

        cols, rows = 32, 16
        atlases = build_font_atlas_pyramid(
            resolve_ramp_chars("detailed"), 14, levels=3, include_edge_chars=True
        )
        base_cfg = RenderConfig(columns=cols, adaptive=True, adaptive_threshold=0.06)
        prep = prepare_image(img, cols=cols, rows=rows, config=base_cfg)

        low_map = build_adaptive_map(prep, atlases, base_cfg)
        high_map = build_adaptive_map(
            prep,
            atlases,
            RenderConfig(columns=cols, adaptive=True, adaptive_threshold=0.35),
        )
        self.assertGreaterEqual(
            high_map.coverage_by_scale[4], low_map.coverage_by_scale[4]
        )

        for mode in ("shape", "edge", "density"):
            mode_cfg = RenderConfig(
                columns=cols,
                mode=mode,  # type: ignore[arg-type]
                adaptive=True,
                glow=0.3,
                scanlines=0.2,
                padding=6,
            )
            amap = build_adaptive_map(prep, atlases, mode_cfg)
            rendered = render_adaptive_png(amap, atlases, mode_cfg)
            expected_w = cols * atlases[1].cell_w + 12
            expected_h = rows * atlases[1].cell_h + 12
            self.assertEqual(rendered.size, (expected_w, expected_h))
            txt = adaptive_map_to_text(amap, atlases)
            self.assertEqual(len(txt.splitlines()), rows)

    def test_cli_adaptive_preset_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_path = root / "scene.png"
            out_path = root / "scene_adaptive.png"

            arr = np.full((120, 200, 3), 190, dtype=np.uint8)
            arr[40:80, 80:120] = (20, 220, 120)
            Image.fromarray(arr, mode="RGB").save(in_path)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        str(in_path),
                        "-o",
                        str(out_path),
                        "--preset",
                        "adaptive",
                        "--columns",
                        "40",
                        "--adaptive-levels",
                        "2",
                        "--save-txt",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())
            self.assertTrue(out_path.with_suffix(".txt").is_file())
            self.assertIn("2x:", buf.getvalue())
            self.assertIn("1x:", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
