"""Unit tests for configuration, color parsing, and presets."""

from __future__ import annotations

import unittest

from ascii_converter.config import (
    RAMP_PRESETS,
    STYLE_PRESETS,
    RenderConfig,
    get_preset_config,
    parse_color,
    resolve_ramp_chars,
)


class TestParseColor(unittest.TestCase):
    def test_parses_hex_and_rgb_formats(self) -> None:
        self.assertEqual(parse_color("#0b0c10"), (11, 12, 16))
        self.assertEqual(parse_color("0B0C10"), (11, 12, 16))
        self.assertEqual(parse_color("#f0a"), (255, 0, 170))
        self.assertEqual(parse_color("10, 20, 30"), (10, 20, 30))
        self.assertEqual(parse_color((1, 2, 3)), (1, 2, 3))

    def test_rejects_invalid_colors(self) -> None:
        for bad in ("", "#12345", "#gggggg", "256,0,0", "1,2", (-1, 0, 0), (1, 2)):
            with self.assertRaises(ValueError):
                parse_color(bad)  # type: ignore[arg-type]


class TestRampAndConfig(unittest.TestCase):
    def test_resolve_ramp_presets_and_custom_strings(self) -> None:
        for name in RAMP_PRESETS:
            chars = resolve_ramp_chars(name)
            self.assertGreaterEqual(len(chars), 2)
            self.assertEqual(len(chars), len(set(chars)))
            self.assertIn(" ", chars)

        custom = resolve_ramp_chars("..::##@@")
        self.assertEqual(custom, ".:#@")

        with self.assertRaises(ValueError):
            resolve_ramp_chars("aaaa")

    def test_render_config_validation(self) -> None:
        cfg = RenderConfig(bg_color="#102030")  # type: ignore[arg-type]
        self.assertEqual(cfg.bg_color, (16, 32, 48))

        invalid_kwargs = [
            {"columns": 4},
            {"font_size": 3},
            {"line_spacing": 0.1},
            {"mode": "unknown"},
            {"contrast": 0.0},
            {"saturation": -0.1},
            {"gamma": 0.0},
            {"color_boost": 1.5},
            {"edge_threshold": -0.1},
            {"black_point": 0.8},
            {"glow": -0.2},
            {"scanlines": 1.2},
            {"bg_tint": 0.9},
            {"padding": -1},
        ]
        for kwargs in invalid_kwargs:
            with self.assertRaises(ValueError):
                RenderConfig(**kwargs)  # type: ignore[arg-type]

    def test_style_presets_are_valid(self) -> None:
        for name in STYLE_PRESETS:
            cfg = get_preset_config(name)
            self.assertIsInstance(cfg, RenderConfig)

        with self.assertRaises(ValueError):
            get_preset_config("does-not-exist")


if __name__ == "__main__":
    unittest.main()
