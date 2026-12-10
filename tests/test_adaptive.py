"""Unit tests for uniform-font complexity-adaptive resolution and graphic ramps."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

from ascii_converter.adaptive import (
    CALM_SHADING_CHARS,
    compute_complexity_map,
    map_adaptive_ascii,
)
from ascii_converter.cli import main as cli_main
from ascii_converter.config import (
    RAMP_PRESETS,
    RenderConfig,
    get_preset_config,
    resolve_ramp_chars,
)
from ascii_converter.fonts import build_font_atlas
from ascii_converter.preprocessing import prepare_image
from ascii_converter.renderer import render_ascii_png


class TestAdaptiveResolution(unittest.TestCase):
    def test_graphic_default_ramp_has_no_digits_and_alphanumeric_preserved(self) -> None:
        detailed = RAMP_PRESETS["detailed"]
        self.assertFalse(any(ch.isdigit() for ch in detailed))
        self.assertEqual(len(RAMP_PRESETS["alphanumeric"]), 95)

    def test_config_validation_and_adaptive_preset(self) -> None:
        preset = get_preset_config("adaptive")
        self.assertTrue(preset.adaptive)
        self.assertEqual(preset.adaptive_levels, 2)
        self.assertEqual(preset.columns, 340)
        self.assertEqual(preset.font_size, 10)

        for bad_thresh in (0.0, -0.1, 1.2):
            with self.assertRaises(ValueError):
                RenderConfig(adaptive=True, adaptive_threshold=bad_thresh)

        for bad_levels in (0, 5):
            with self.assertRaises(ValueError):
                RenderConfig(adaptive=True, adaptive_levels=bad_levels)

    def test_flat_vs_noisy_vs_split_complexity_routing(self) -> None:
        cfg = RenderConfig(
            columns=64,
            font_size=10,
            adaptive=True,
            adaptive_threshold=0.18,
            adaptive_levels=2,
            auto_contrast=False,
        )
        atlas = build_font_atlas(resolve_ramp_chars(cfg.ramp), cfg.font_size)
        cols, rows = 64, 32

        # 1. Flat image -> 100% calm simplified shading
        flat_img = Image.new("RGB", (320, 160), (140, 150, 165))
        flat_prep = prepare_image(flat_img, cols=cols, rows=rows, config=cfg)
        flat_res = map_adaptive_ascii(flat_prep, atlas, cfg)
        self.assertAlmostEqual(flat_res.calm_ratio, 1.0)
        self.assertAlmostEqual(flat_res.detail_ratio, 0.0)
        used_chars = {atlas.chars[int(i)] for i in np.unique(flat_res.indices)}
        self.assertTrue(used_chars.issubset(set(CALM_SHADING_CHARS)))

        # 2. High-frequency checkerboard -> 100% detailed resolution
        yy, xx = np.mgrid[0:160, 0:320]
        checker = (((xx // 4) + (yy // 4)) % 2 * 255).astype(np.uint8)
        noisy_img = Image.fromarray(np.stack([checker] * 3, axis=-1), mode="RGB")
        noisy_prep = prepare_image(noisy_img, cols=cols, rows=rows, config=cfg)
        noisy_res = map_adaptive_ascii(noisy_prep, atlas, cfg)
        self.assertAlmostEqual(noisy_res.detail_ratio, 1.0)

        # 3. Split image (left half flat, right half noisy) -> calm left, detailed right
        split_arr = np.full((160, 320, 3), 120, dtype=np.uint8)
        split_arr[:, 160:] = np.stack([checker[:, 160:]] * 3, axis=-1)
        split_img = Image.fromarray(split_arr, mode="RGB")
        split_prep = prepare_image(split_img, cols=cols, rows=rows, config=cfg)
        split_res = map_adaptive_ascii(split_prep, atlas, cfg)
        self.assertGreater(split_res.calm_ratio, 0.35)
        self.assertGreater(split_res.detail_ratio, 0.35)
        self.assertTrue(np.all(split_res.detail_weight[:, : cols // 2 - 5] < 0.5))
        self.assertTrue(np.all(split_res.detail_weight[:, cols // 2 + 2 :] >= 0.5))

    def test_threshold_monotonicity_and_all_modes_render(self) -> None:
        yy, xx = np.mgrid[0:160, 0:320]
        arr = np.zeros((160, 320, 3), dtype=np.uint8)
        arr[..., 0] = np.clip((xx * 255) // 320, 0, 255).astype(np.uint8)
        arr[..., 1] = np.where((xx > 180) & ((yy // 4) % 2 == 0), 220, 60)
        arr[..., 2] = 100
        img = Image.fromarray(arr, mode="RGB")

        cols, rows = 48, 24
        atlas = build_font_atlas(
            resolve_ramp_chars("detailed"), 10, include_edge_chars=True
        )
        low_cfg = RenderConfig(columns=cols, font_size=10, adaptive=True, adaptive_threshold=0.06)
        prep = prepare_image(img, cols=cols, rows=rows, config=low_cfg)

        cmap = compute_complexity_map(prep)
        self.assertEqual(cmap.shape, (rows, cols))

        low_res = map_adaptive_ascii(prep, atlas, low_cfg)
        high_res = map_adaptive_ascii(
            prep,
            atlas,
            RenderConfig(columns=cols, font_size=10, adaptive=True, adaptive_threshold=0.35),
        )
        self.assertGreaterEqual(high_res.calm_ratio, low_res.calm_ratio)

        for mode in ("shape", "edge", "density"):
            mode_cfg = RenderConfig(
                columns=cols,
                font_size=10,
                mode=mode,  # type: ignore[arg-type]
                adaptive=True,
                glow=0.25,
                scanlines=0.2,
                padding=4,
            )
            res = map_adaptive_ascii(prep, atlas, mode_cfg)
            rendered = render_ascii_png(res.indices, res.fg_colors, atlas, mode_cfg)
            self.assertEqual(
                rendered.size,
                (cols * atlas.cell_w + 8, rows * atlas.cell_h + 8),
            )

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
                        "60",
                        "--adaptive-levels",
                        "3",
                        "--save-txt",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())
            self.assertTrue(out_path.with_suffix(".txt").is_file())
            self.assertIn("detail:", buf.getvalue())
            self.assertIn("calm:", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
