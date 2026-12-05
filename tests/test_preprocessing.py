"""Unit tests for EXIF orientation handling, alpha compositing, and color prep."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ascii_converter.config import RenderConfig
from ascii_converter.preprocessing import (
    hsv_to_rgb,
    load_image_rgb,
    prepare_image,
    rgb_to_hsv,
)


class TestPreprocessing(unittest.TestCase):
    def test_exif_orientation_8_is_transposed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rotated.jpg"
            raw = Image.new("RGB", (60, 120), (10, 200, 50))
            exif = raw.getexif()
            exif[274] = 8  # Rotate 270 CW / 90 CCW
            raw.save(path, format="JPEG", exif=exif)

            loaded = load_image_rgb(path)
            self.assertEqual(loaded.size, (120, 60))

    def test_rgba_alpha_composites_over_bg_color(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "alpha.png"
            rgba = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
            rgba.save(path)

            loaded = load_image_rgb(path, bg_color=(12, 34, 56))
            arr = np.asarray(loaded)
            self.assertEqual(tuple(arr[10, 10]), (12, 34, 56))

    def test_hsv_roundtrip_and_grey_invariance(self) -> None:
        rng = np.random.default_rng(42)
        rgb = rng.uniform(0.0, 1.0, size=(32, 32, 3)).astype(np.float32)
        reconstructed = hsv_to_rgb(rgb_to_hsv(rgb))
        self.assertTrue(np.allclose(rgb, reconstructed, atol=1e-4))

        greys = np.repeat(
            np.linspace(0.0, 1.0, 16, dtype=np.float32)[:, None, None], 3, axis=2
        )
        hsv = rgb_to_hsv(greys)
        self.assertTrue(np.allclose(hsv[..., 1], 0.0, atol=1e-6))

    def test_color_boost_lifts_dark_chromatic_pixels(self) -> None:
        img = Image.new("RGB", (40, 40), (10, 45, 25))
        base_cfg = RenderConfig(
            columns=10, saturation=1.0, color_boost=0.0, brightness=1.0
        )
        boosted_cfg = RenderConfig(
            columns=10, saturation=1.3, color_boost=0.7, brightness=1.0
        )

        prep_base = prepare_image(img, cols=10, rows=5, config=base_cfg)
        prep_boosted = prepare_image(img, cols=10, rows=5, config=boosted_cfg)

        self.assertGreater(
            float(prep_boosted.fg_colors[..., 1].mean()),
            float(prep_base.fg_colors[..., 1].mean()),
        )

    def test_invert_flips_cell_luma(self) -> None:
        arr = np.zeros((30, 60, 3), dtype=np.uint8)
        arr[:, :30] = 20
        arr[:, 30:] = 235
        img = Image.fromarray(arr, mode="RGB")

        norm = prepare_image(
            img,
            cols=12,
            rows=6,
            config=RenderConfig(columns=12, auto_contrast=False, contrast=1.0, gamma=1.0),
        )
        inv = prepare_image(
            img,
            cols=12,
            rows=6,
            config=RenderConfig(
                columns=12, auto_contrast=False, contrast=1.0, gamma=1.0, invert=True
            ),
        )
        self.assertLess(norm.cell_luma[:, :4].mean(), norm.cell_luma[:, 8:].mean())
        self.assertGreater(inv.cell_luma[:, :4].mean(), inv.cell_luma[:, 8:].mean())


if __name__ == "__main__":
    unittest.main()
