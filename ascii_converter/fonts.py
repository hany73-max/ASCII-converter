"""Monospace font discovery, metric measurement, and glyph atlas generation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SUPPORTED_EDGE_CHARS = "|/-\\"

_DEFAULT_FONT_CANDIDATES = (
    "CascadiaMono.ttf",
    "consola.ttf",
    "CascadiaCode.ttf",
    "cour.ttf",
    "lucon.ttf",
    "SFNSMono.ttf",
    "Menlo.ttc",
    "DejaVuSansMono.ttf",
    "LiberationMono-Regular.ttf",
    "UbuntuMono-R.ttf",
)


def _system_font_dirs() -> list[Path]:
    """Return standard OS font directories that exist on this machine."""
    candidates: list[Path] = []
    win_dir = os.environ.get("WINDIR")
    if win_dir:
        candidates.append(Path(win_dir) / "Fonts")
    else:
        candidates.append(Path(r"C:\Windows\Fonts"))

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / "Microsoft" / "Windows" / "Fonts")

    candidates.extend(
        [
            Path("/System/Library/Fonts"),
            Path("/Library/Fonts"),
            Path.home() / "Library" / "Fonts",
            Path("/usr/share/fonts"),
            Path("/usr/local/share/fonts"),
            Path.home() / ".local" / "share" / "fonts",
        ]
    )
    return [d for d in candidates if d.is_dir()]


def discover_monospace_font(font_spec: str | None = None) -> Path | None:
    """Resolve a font path from an explicit file/name or auto-discover a monospace font.

    Returns ``None`` when ``font_spec`` is ``None`` and no known monospace system
    font is found (signaling callers to use Pillow's built-in fallback font).
    """
    font_dirs = _system_font_dirs()

    if font_spec is not None:
        explicit = Path(font_spec)
        if explicit.is_file():
            return explicit

        spec_lower = font_spec.lower()
        stem_lower = explicit.stem.lower()
        for font_dir in font_dirs:
            direct = font_dir / font_spec
            if direct.is_file():
                return direct
            for candidate in font_dir.rglob("*"):
                if not candidate.is_file():
                    continue
                if candidate.suffix.lower() not in {".ttf", ".otf", ".ttc"}:
                    continue
                if (
                    candidate.name.lower() == spec_lower
                    or candidate.stem.lower() == stem_lower
                ):
                    return candidate

        raise FileNotFoundError(
            f"Could not locate font {font_spec!r} as a file or system font"
        )

    for name in _DEFAULT_FONT_CANDIDATES:
        name_lower = name.lower()
        for font_dir in font_dirs:
            direct = font_dir / name
            if direct.is_file():
                return direct
        for font_dir in font_dirs:
            if font_dir == Path(r"C:\Windows\Fonts"):
                continue
            for candidate in font_dir.rglob("*"):
                if candidate.is_file() and candidate.name.lower() == name_lower:
                    return candidate

    return None


@dataclass(frozen=True, slots=True)
class FontAtlas:
    """Pre-rasterized glyph bitmaps, empirical densities, and 6D shape vectors."""

    font_name: str
    font_size: int
    cell_w: int
    cell_h: int
    chars: tuple[str, ...]
    char_to_index: dict[str, int]
    bitmaps: np.ndarray
    densities: np.ndarray
    ramp_indices: np.ndarray
    ramp_sorted_order: np.ndarray
    ramp_sorted_midpoints: np.ndarray
    shape_vecs: np.ndarray

    @property
    def cell_aspect(self) -> float:
        """Width-to-height aspect ratio of a single character cell."""
        return self.cell_w / self.cell_h


def _load_font(
    font_spec: str | None, font_size: int
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, str]:
    path = discover_monospace_font(font_spec)
    if path is not None:
        return ImageFont.truetype(str(path), font_size), path.name
    return ImageFont.load_default(size=font_size), "pillow-default"


def _rasterize_glyph(
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    char: str,
    cell_w: int,
    cell_h: int,
    y_offset: int,
) -> np.ndarray:
    if char == " ":
        return np.zeros((cell_h, cell_w), dtype=np.uint8)
    img = Image.new("L", (cell_w, cell_h), 0)
    draw = ImageDraw.Draw(img)
    try:
        glyph_w = float(font.getlength(char))
    except Exception:
        bbox = font.getbbox(char)
        glyph_w = float((bbox[2] - bbox[0]) if bbox else cell_w)
    x_offset = (cell_w - glyph_w) / 2.0
    draw.text((x_offset, y_offset), char, fill=255, font=font)
    return np.asarray(img, dtype=np.uint8)


def _measure_font_metrics(
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    probe_chars: list[str],
    fallback_size: int,
) -> tuple[int, int, int]:
    """Measure median advance width, minimum top bearing, and tight cell height."""
    lengths: list[float] = []
    for ch in probe_chars:
        try:
            length = float(font.getlength(ch))
        except Exception:
            bbox = font.getbbox(ch)
            length = float((bbox[2] - bbox[0]) if bbox else fallback_size * 0.6)
        if length > 0:
            lengths.append(length)

    measured_w = max(
        4, int(round(float(np.median(lengths)) if lengths else fallback_size * 0.6))
    )

    try:
        ascent, descent = font.getmetrics()
    except Exception:
        ascent, descent = fallback_size, max(2, fallback_size // 4)

    min_top = 0
    max_bot = ascent + descent
    for ch in probe_chars:
        bbox = font.getbbox(ch)
        if bbox is not None:
            min_top = min(min_top, int(bbox[1]))
            max_bot = max(max_bot, int(bbox[3]))

    base_h = max(ascent + descent, max_bot - min_top)
    return measured_w, min_top, base_h


def build_font_atlas(
    chars: str,
    font_size: int,
    font_spec: str | None = None,
    line_spacing: float = 1.0,
    include_edge_chars: bool = False,
    target_cell_size: tuple[int, int] | None = None,
) -> FontAtlas:
    """Measure true font metrics and build a calibrated ``FontAtlas``."""
    ramp_chars: list[str] = []
    seen: set[str] = set()
    for ch in chars:
        if ch not in seen:
            seen.add(ch)
            ramp_chars.append(ch)

    all_chars = list(ramp_chars)
    if include_edge_chars:
        for ch in (" ", *SUPPORTED_EDGE_CHARS):
            if ch not in seen:
                seen.add(ch)
                all_chars.append(ch)

    probe_chars = [c for c in all_chars if c != " "] or ["M"]
    effective_size = font_size
    font, font_name = _load_font(font_spec, effective_size)
    measured_w, min_top, base_h = _measure_font_metrics(font, probe_chars, effective_size)

    if target_cell_size is not None:
        target_w, target_h = target_cell_size
        if target_w < 4 or target_h < 4:
            raise ValueError(
                f"target_cell_size dimensions must be >= 4, got {target_cell_size}"
            )
        while effective_size > 6 and (measured_w > target_w or base_h > target_h):
            effective_size -= 1
            font, font_name = _load_font(font_spec, effective_size)
            measured_w, min_top, base_h = _measure_font_metrics(
                font, probe_chars, effective_size
            )
        cell_w, cell_h = target_w, target_h
        y_offset = -min_top + (target_h - base_h) // 2
    else:
        cell_w = measured_w
        cell_h = max(4, int(round(base_h * line_spacing)))
        y_offset = -min_top + (cell_h - base_h) // 2

    replacement_bitmap = _rasterize_glyph(font, "\ufffd", cell_w, cell_h, y_offset)

    filtered_chars: list[str] = []
    filtered_bitmaps: list[np.ndarray] = []
    ramp_set = set(ramp_chars)

    for ch in all_chars:
        bmp = _rasterize_glyph(font, ch, cell_w, cell_h, y_offset)
        # Drop unsupported non-ASCII glyphs that fall back to the tofu box.
        if ord(ch) > 127 and ch != "\ufffd" and np.array_equal(bmp, replacement_bitmap):
            continue
        filtered_chars.append(ch)
        filtered_bitmaps.append(bmp)

    survived_ramp = [c for c in filtered_chars if c in ramp_set]
    if len(survived_ramp) < 2:
        fallback = " .:-=+*#%@"
        filtered_chars = list(fallback)
        if include_edge_chars:
            for ch in SUPPORTED_EDGE_CHARS:
                if ch not in filtered_chars:
                    filtered_chars.append(ch)
        ramp_set = set(fallback)
        filtered_bitmaps = [
            _rasterize_glyph(font, ch, cell_w, cell_h, y_offset)
            for ch in filtered_chars
        ]

    char_tuple = tuple(filtered_chars)
    char_to_index = {ch: idx for idx, ch in enumerate(char_tuple)}

    bitmaps = np.stack(filtered_bitmaps, axis=0).astype(np.float32) / 255.0
    raw_densities = bitmaps.mean(axis=(1, 2)).astype(np.float32)

    ramp_indices = np.array(
        [idx for idx, ch in enumerate(char_tuple) if ch in ramp_set], dtype=np.int32
    )
    ramp_max = float(raw_densities[ramp_indices].max())
    denom = max(ramp_max, float(raw_densities.max()), 1e-6)
    densities = np.clip(raw_densities / denom, 0.0, 1.0).astype(np.float32)

    # 3x2 sub-cell shape vectors calibrated to the active ramp's dynamic range.
    raw_shapes = np.empty((len(char_tuple), 6), dtype=np.float32)
    for idx, bmp_u8 in enumerate(filtered_bitmaps):
        if char_tuple[idx] == " ":
            raw_shapes[idx] = 0.0
        else:
            sub = Image.fromarray(bmp_u8, mode="L").resize(
                (2, 3), Image.Resampling.BOX
            )
            raw_shapes[idx] = np.asarray(sub, dtype=np.float32).reshape(6) / 255.0

    shape_max = max(float(raw_shapes[ramp_indices].max()), float(raw_shapes.max()))
    max_mean = max(float(raw_shapes[ramp_indices].mean(axis=1).max()), float(raw_shapes.mean(axis=1).max()))
    shape_denom = max(0.65 * shape_max + 0.35 * max_mean, 1e-6)
    shape_vecs = np.clip(raw_shapes / shape_denom, 0.0, 1.25).astype(np.float32)

    ramp_densities = densities[ramp_indices]
    local_order = np.argsort(ramp_densities, kind="mergesort")
    ramp_sorted_order = ramp_indices[local_order].astype(np.int32)
    sorted_vals = ramp_densities[local_order]
    ramp_sorted_midpoints = (
        0.5 * (sorted_vals[:-1] + sorted_vals[1:])
    ).astype(np.float32)

    return FontAtlas(
        font_name=font_name,
        font_size=font_size,
        cell_w=cell_w,
        cell_h=cell_h,
        chars=char_tuple,
        char_to_index=char_to_index,
        bitmaps=bitmaps,
        densities=densities,
        ramp_indices=ramp_indices,
        ramp_sorted_order=ramp_sorted_order,
        ramp_sorted_midpoints=ramp_sorted_midpoints,
        shape_vecs=shape_vecs,
    )


def build_font_atlas_pyramid(
    chars: str,
    font_size: int,
    levels: int = 3,
    font_spec: str | None = None,
    line_spacing: float = 1.0,
    include_edge_chars: bool = False,
) -> dict[int, FontAtlas]:
    """Build a multi-scale ``{scale: FontAtlas}`` pyramid for quadtree rendering."""
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}")

    base_atlas = build_font_atlas(
        chars=chars,
        font_size=font_size,
        font_spec=font_spec,
        line_spacing=line_spacing,
        include_edge_chars=include_edge_chars,
    )
    pyramid: dict[int, FontAtlas] = {1: base_atlas}
    for level in range(1, levels):
        scale = 1 << level
        pyramid[scale] = build_font_atlas(
            chars=chars,
            font_size=font_size * scale,
            font_spec=font_spec,
            line_spacing=line_spacing,
            include_edge_chars=include_edge_chars,
            target_cell_size=(base_atlas.cell_w * scale, base_atlas.cell_h * scale),
        )
    return pyramid


def compute_grid_dimensions(
    img_w: int,
    img_h: int,
    columns: int,
    cell_w: int,
    cell_h: int,
    align_multiple: int = 1,
) -> tuple[int, int]:
    """Compute ``(cols, rows)`` preserving the image's visual aspect ratio."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Image dimensions must be positive, got {(img_w, img_h)}")
    if columns <= 0 or cell_w <= 0 or cell_h <= 0:
        raise ValueError("columns, cell_w, and cell_h must be positive")
    if align_multiple < 1:
        raise ValueError(f"align_multiple must be >= 1, got {align_multiple}")

    if align_multiple > 1:
        cols = max(
            align_multiple, int(round(columns / align_multiple)) * align_multiple
        )
        ideal_rows = cols * (img_h / img_w) * (cell_w / cell_h)
        rows = max(
            align_multiple, int(round(ideal_rows / align_multiple)) * align_multiple
        )
        return cols, rows

    rows = max(1, int(round(columns * (img_h / img_w) * (cell_w / cell_h))))
    return columns, rows
