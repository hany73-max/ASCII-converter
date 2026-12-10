"""High-level single-image and batch-folder conversion pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from .adaptive import adaptive_map_to_text, build_adaptive_map
from .config import RenderConfig, resolve_ramp_chars
from .fonts import (
    FontAtlas,
    build_font_atlas,
    build_font_atlas_pyramid,
    compute_grid_dimensions,
)
from .mapping import indices_to_text, map_image_to_ascii
from .preprocessing import load_image_rgb, prepare_image
from .renderer import render_adaptive_png, render_ascii_png

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif", ".gif"}
)


@dataclass(frozen=True, slots=True)
class ConversionResult:
    """Metadata and timing for a single converted image."""

    input_path: Path
    output_path: Path
    txt_path: Path | None
    original_size: tuple[int, int]
    grid_size: tuple[int, int]
    output_size: tuple[int, int]
    elapsed_ms: float
    scale_coverage: dict[int, float] | None = None


def build_atlas_for_config(config: RenderConfig) -> FontAtlas:
    """Construct a calibrated ``FontAtlas`` matching ``config``."""
    chars = resolve_ramp_chars(config.ramp)
    return build_font_atlas(
        chars=chars,
        font_size=config.font_size,
        font_spec=config.font_path,
        line_spacing=config.line_spacing,
        include_edge_chars=(config.mode == "edge"),
    )


def build_atlases_for_config(config: RenderConfig) -> dict[int, FontAtlas]:
    """Construct a calibrated multi-scale ``FontAtlas`` pyramid for ``config``."""
    chars = resolve_ramp_chars(config.ramp)
    return build_font_atlas_pyramid(
        chars=chars,
        font_size=config.font_size,
        levels=config.adaptive_levels,
        font_spec=config.font_path,
        line_spacing=config.line_spacing,
        include_edge_chars=(config.mode == "edge"),
    )


def convert_image_file(
    input_path: Path,
    output_path: Path,
    config: RenderConfig,
    atlas: FontAtlas | None = None,
    atlases: dict[int, FontAtlas] | None = None,
) -> ConversionResult:
    """Convert a single image file into a full-color ASCII PNG (and optional TXT)."""
    t0 = time.perf_counter()
    img = load_image_rgb(input_path, bg_color=config.bg_color)

    scale_coverage: dict[int, float] | None = None
    if config.adaptive:
        active_atlases = (
            atlases if atlases is not None else build_atlases_for_config(config)
        )
        base_atlas = active_atlases[1]
        align_multiple = 1 << (config.adaptive_levels - 1)
        cols, rows = compute_grid_dimensions(
            img.width,
            img.height,
            config.columns,
            base_atlas.cell_w,
            base_atlas.cell_h,
            align_multiple=align_multiple,
        )
        prepared = prepare_image(img, cols, rows, config)
        adaptive_map = build_adaptive_map(prepared, active_atlases, config)
        rendered = render_adaptive_png(adaptive_map, active_atlases, config)
        scale_coverage = adaptive_map.coverage_by_scale
        text_content = (
            adaptive_map_to_text(adaptive_map, active_atlases)
            if config.save_txt
            else None
        )
    else:
        active_atlas = atlas if atlas is not None else build_atlas_for_config(config)
        cols, rows = compute_grid_dimensions(
            img.width, img.height, config.columns, active_atlas.cell_w, active_atlas.cell_h
        )
        prepared = prepare_image(img, cols, rows, config)
        indices = map_image_to_ascii(prepared, active_atlas, config)
        rendered = render_ascii_png(indices, prepared.fg_colors, active_atlas, config)
        text_content = (
            indices_to_text(indices, active_atlas) if config.save_txt else None
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(output_path, format="PNG", compress_level=6)

    txt_path: Path | None = None
    if text_content is not None:
        txt_path = output_path.with_suffix(".txt")
        txt_path.write_text(text_content, encoding="utf-8")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ConversionResult(
        input_path=input_path,
        output_path=output_path,
        txt_path=txt_path,
        original_size=prepared.original_size,
        grid_size=prepared.grid_size,
        output_size=rendered.size,
        elapsed_ms=elapsed_ms,
        scale_coverage=scale_coverage,
    )


def _discover_images(directory: Path, recursive: bool) -> list[Path]:
    iterator = directory.rglob("*") if recursive else directory.iterdir()
    files = [
        p
        for p in iterator
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.relative_to(directory).as_posix().lower())


def convert_path(
    input_path: Path,
    output: Path,
    config: RenderConfig,
    recursive: bool = False,
) -> list[ConversionResult]:
    """Convert a single image file or all supported images in a directory."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    atlases = build_atlases_for_config(config) if config.adaptive else None
    atlas = None if config.adaptive else build_atlas_for_config(config)

    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported image extension {input_path.suffix!r} for {input_path}"
            )
        if output.suffix.lower() == ".png" or (output.exists() and output.is_file()):
            out_file = output
        else:
            out_file = output / f"{input_path.stem}.png"
        return [
            convert_image_file(
                input_path, out_file, config, atlas=atlas, atlases=atlases
            )
        ]

    if input_path.is_dir():
        if output.suffix.lower() == ".png":
            raise ValueError(
                f"Output must be a directory when converting a folder, got {output}"
            )
        images = _discover_images(input_path, recursive=recursive)
        if not images:
            raise FileNotFoundError(
                f"No supported images found in directory: {input_path}"
            )

        results: list[ConversionResult] = []
        used_outputs: set[Path] = set()
        for img_path in images:
            rel = img_path.relative_to(input_path)
            out_file = output / rel.with_suffix(".png")
            if out_file in used_outputs:
                ext_tag = img_path.suffix.lstrip(".").lower()
                out_file = out_file.with_name(f"{img_path.stem}_{ext_tag}.png")
            used_outputs.add(out_file)
            results.append(
                convert_image_file(
                    img_path, out_file, config, atlas=atlas, atlases=atlases
                )
            )
        return results

    raise FileNotFoundError(f"Input path is neither a file nor directory: {input_path}")
