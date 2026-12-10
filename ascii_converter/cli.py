"""Command-line interface for the ASCII-converter package."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from .config import (
    RAMP_PRESETS,
    STYLE_PRESETS,
    VALID_MODES,
    RenderConfig,
    get_preset_config,
    parse_color,
)
from .pipeline import convert_path


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="ascii-converter",
        description=(
            "Convert images or folders of images into high-resolution, vibrant "
            "full-color ASCII art PNGs."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to an input image file or directory of images.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output"),
        help="Output PNG file path (for single image) or output directory.",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(STYLE_PRESETS.keys()),
        default="vibrant",
        help="Base visual preset (individual flags below override preset values).",
    )
    parser.add_argument(
        "-c",
        "--columns",
        type=int,
        default=None,
        help="Number of character columns across the output width.",
    )
    parser.add_argument(
        "-s",
        "--font-size",
        type=int,
        default=None,
        help="Monospace glyph font size in pixels.",
    )
    parser.add_argument(
        "--font",
        dest="font_path",
        type=str,
        default=None,
        help="Path or filename/stem of a monospace TrueType/OpenType font.",
    )
    parser.add_argument(
        "--line-spacing",
        type=float,
        default=None,
        help="Vertical cell height multiplier.",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=VALID_MODES,
        default=None,
        help="Character mapping strategy: 6D shape, Sobel edge, or density.",
    )
    parser.add_argument(
        "-r",
        "--ramp",
        type=str,
        default=None,
        help=(
            "Character ramp preset ("
            + ", ".join(RAMP_PRESETS.keys())
            + ") or custom character string."
        ),
    )
    parser.add_argument(
        "--contrast",
        type=float,
        default=None,
        help="Luminance contrast multiplier (> 0).",
    )
    parser.add_argument(
        "--saturation",
        type=float,
        default=None,
        help="Vibrance-aware saturation multiplier (>= 0).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Luminance gamma curve (< 1 lifts shadows/midtones).",
    )
    parser.add_argument(
        "--brightness",
        type=float,
        default=None,
        help="Overall brightness multiplier (> 0).",
    )
    parser.add_argument(
        "--sharpness",
        type=float,
        default=None,
        help="Pre-mapping unsharp mask strength (>= 0).",
    )
    parser.add_argument(
        "--color-boost",
        type=float,
        default=None,
        help="Foreground HSV value floor/lift (0..1) to prevent shadow crushing.",
    )
    parser.add_argument(
        "--edge-boost",
        type=float,
        default=None,
        help="Sub-cell directional contrast sharpening in shape mode (>= 0).",
    )
    parser.add_argument(
        "--edge-threshold",
        type=float,
        default=None,
        help="Normalized Sobel gradient threshold (0..1) in edge mode.",
    )
    parser.add_argument(
        "--black-point",
        type=float,
        default=None,
        help="Normalized luminance cutoff (0..0.5) rendered as blank space.",
    )
    parser.add_argument(
        "--no-auto-contrast",
        action="store_true",
        help="Disable automatic percentile luminance stretching.",
    )
    parser.add_argument(
        "--glow",
        nargs="?",
        type=float,
        const=0.45,
        default=None,
        metavar="STRENGTH",
        help="Enable CRT/neon phosphor bloom (optionally specify strength).",
    )
    parser.add_argument(
        "--no-glow",
        action="store_true",
        help="Disable CRT/neon phosphor bloom (sets glow=0).",
    )
    parser.add_argument(
        "--scanlines",
        nargs="?",
        type=float,
        const=0.30,
        default=None,
        metavar="STRENGTH",
        help="Enable subtle CRT scanlines (0..1).",
    )
    parser.add_argument(
        "-b",
        "--bg-color",
        type=str,
        default=None,
        help="Background color as #RRGGBB, #RGB, or R,G,B.",
    )
    parser.add_argument(
        "--bg-tint",
        type=float,
        default=None,
        help="Subtle cell background color bleed (0..0.5).",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=None,
        help="Outer border padding in pixels.",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help="Invert luminance mapping (for light backgrounds or negative effect).",
    )
    parser.add_argument(
        "--save-txt",
        action="store_true",
        help="Also save a plain-text .txt file alongside each rendered PNG.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively process subdirectories when input is a folder.",
    )
    parser.add_argument(
        "--adaptive",
        nargs="?",
        type=float,
        const=0.10,
        default=None,
        metavar="THRESHOLD",
        help=(
            "Enable complexity-driven quadtree adaptive resolution "
            "(optional complexity threshold in (0, 1], default 0.10 when passed)."
        ),
    )
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Disable adaptive resolution (overrides --preset adaptive).",
    )
    parser.add_argument(
        "--adaptive-levels",
        type=int,
        choices=(2, 3, 4),
        default=None,
        help="Number of quadtree scale levels when --adaptive is enabled (2, 3, or 4).",
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> RenderConfig:
    base = get_preset_config(args.preset)
    overrides: dict[str, object] = {}

    scalar_fields = (
        "columns",
        "font_size",
        "font_path",
        "line_spacing",
        "mode",
        "ramp",
        "contrast",
        "saturation",
        "gamma",
        "brightness",
        "sharpness",
        "color_boost",
        "edge_boost",
        "edge_threshold",
        "black_point",
        "bg_tint",
        "padding",
    )
    for field in scalar_fields:
        val = getattr(args, field)
        if val is not None:
            overrides[field] = val

    if args.no_auto_contrast:
        overrides["auto_contrast"] = False
    if args.no_glow:
        overrides["glow"] = 0.0
    elif args.glow is not None:
        overrides["glow"] = args.glow
    if args.scanlines is not None:
        overrides["scanlines"] = args.scanlines
    if args.bg_color is not None:
        overrides["bg_color"] = parse_color(args.bg_color)
    if args.invert:
        overrides["invert"] = True
    if args.save_txt:
        overrides["save_txt"] = True
    if args.no_adaptive:
        overrides["adaptive"] = False
    elif args.adaptive is not None:
        overrides["adaptive"] = True
        overrides["adaptive_threshold"] = args.adaptive
    if args.adaptive_levels is not None:
        overrides["adaptive_levels"] = args.adaptive_levels

    return replace(base, **overrides)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = _config_from_args(args)
        results = convert_path(
            input_path=args.input,
            output=args.output,
            config=config,
            recursive=args.recursive,
        )
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    total = len(results)
    total_ms = sum(r.elapsed_ms for r in results)
    for idx, res in enumerate(results, start=1):
        ow, oh = res.original_size
        rw, rh = res.output_size
        cols, rows = res.grid_size
        scale_info = ""
        if res.scale_coverage:
            parts = [
                f"{s}x:{res.scale_coverage[s] * 100:.0f}%"
                for s in sorted(res.scale_coverage, reverse=True)
            ]
            scale_info = " [" + " ".join(parts) + "]"
        print(
            f"[{idx}/{total}] {res.input_path.name} ({ow}x{oh}) -> "
            f"{res.output_path.as_posix()} ({rw}x{rh}, {cols}x{rows} chars{scale_info}) "
            f"in {res.elapsed_ms:.0f}ms"
        )
    print(f"Done: converted {total} image(s) in {total_ms / 1000.0:.2f}s.")
    return 0
