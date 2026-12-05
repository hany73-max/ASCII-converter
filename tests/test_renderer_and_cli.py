"""Unit tests for PNG rendering, CRT glow/scanlines, and CLI execution."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

from ascii_converter.cli import main as cli_main
from ascii_converter.config import RenderConfig, resolve_ramp_chars
from ascii_converter.fonts import build_font_atlas
from ascii_converter.renderer import render_ascii_png


class TestRendererAndCLI(unittest.TestCase):
    def test_render_dimensions_padding_glow_and_scanlines(self) -> None:
        atlas = build_font_atlas(chars=resolve_ramp_chars("standard"), font_size=14)
        rows, cols = 6, 8
        indices = np.full((rows, cols), atlas.char_to_index[" "], dtype=np.int32)
        indices[2, 3] = atlas.char_to_index["@"]

        fg = np.zeros((rows, cols, 3), dtype=np.float32)
        fg[2, 3] = (0.0, 255.0, 140.0)

        no_glow_cfg = RenderConfig(glow=0.0, bg_color=(0, 0, 0), padding=4)
        img_plain = render_ascii_png(indices, fg, atlas, no_glow_cfg)
        self.assertEqual(
            img_plain.size,
            (cols * atlas.cell_w + 8, rows * atlas.cell_h + 8),
        )

        glow_cfg = RenderConfig(glow=0.8, bg_color=(0, 0, 0), padding=0)
        img_glow = render_ascii_png(indices, fg, atlas, glow_cfg)
        arr_glow = np.asarray(img_glow)
        # Adjacent dark cell next to bright '@' should receive green phosphor bloom.
        neighbor_patch = arr_glow[
            2 * atlas.cell_h : 3 * atlas.cell_h, 4 * atlas.cell_w : 5 * atlas.cell_w
        ]
        self.assertGreater(int(neighbor_patch[..., 1].max()), 0)

        scan_cfg = RenderConfig(glow=0.0, scanlines=0.8, bg_color=(100, 100, 100))
        img_scan = render_ascii_png(indices, fg, atlas, scan_cfg)
        arr_scan = np.asarray(img_scan)
        self.assertLess(float(arr_scan[1::2].mean()), float(arr_scan[0::2].mean()))

    def test_cli_single_image_and_batch_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()

            grad = np.zeros((80, 120, 3), dtype=np.uint8)
            grad[..., 0] = np.linspace(0, 255, 120, dtype=np.uint8)[None, :]
            grad[..., 2] = np.linspace(255, 0, 80, dtype=np.uint8)[:, None]
            Image.fromarray(grad, mode="RGB").save(in_dir / "sample1.jpg")
            Image.new("RGB", (90, 90), (40, 180, 220)).save(in_dir / "sample2.png")

            single_out = root / "single.png"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        str(in_dir / "sample1.jpg"),
                        "-o",
                        str(single_out),
                        "--columns",
                        "40",
                        "--save-txt",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(single_out.is_file())
            self.assertTrue(single_out.with_suffix(".txt").is_file())

            with redirect_stdout(io.StringIO()):
                rc_batch = cli_main(
                    [
                        str(in_dir),
                        "-o",
                        str(out_dir),
                        "--preset",
                        "crt",
                        "--columns",
                        "32",
                    ]
                )
            self.assertEqual(rc_batch, 0)
            self.assertTrue((out_dir / "sample1.png").is_file())
            self.assertTrue((out_dir / "sample2.png").is_file())


if __name__ == "__main__":
    unittest.main()
