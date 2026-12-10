"""High-resolution, vibrant full-color ASCII art PNG generator."""

from .adaptive import AdaptiveMap, adaptive_map_to_text, build_adaptive_map
from .config import (
    RAMP_PRESETS,
    STYLE_PRESETS,
    MappingMode,
    RenderConfig,
    RGBColor,
    get_preset_config,
    parse_color,
    resolve_ramp_chars,
)
from .fonts import (
    FontAtlas,
    build_font_atlas,
    build_font_atlas_pyramid,
    compute_grid_dimensions,
    discover_monospace_font,
)
from .mapping import indices_to_text, map_density, map_edges, map_image_to_ascii, map_shape
from .pipeline import (
    SUPPORTED_EXTENSIONS,
    ConversionResult,
    build_atlas_for_config,
    build_atlases_for_config,
    convert_image_file,
    convert_path,
)
from .preprocessing import PreparedImage, load_image_rgb, prepare_image
from .renderer import render_adaptive_png, render_ascii_png

__all__ = [
    "AdaptiveMap",
    "ConversionResult",
    "FontAtlas",
    "MappingMode",
    "PreparedImage",
    "RAMP_PRESETS",
    "RGBColor",
    "RenderConfig",
    "STYLE_PRESETS",
    "SUPPORTED_EXTENSIONS",
    "adaptive_map_to_text",
    "build_adaptive_map",
    "build_atlas_for_config",
    "build_atlases_for_config",
    "build_font_atlas",
    "build_font_atlas_pyramid",
    "compute_grid_dimensions",
    "convert_image_file",
    "convert_path",
    "discover_monospace_font",
    "get_preset_config",
    "indices_to_text",
    "load_image_rgb",
    "map_density",
    "map_edges",
    "map_image_to_ascii",
    "map_shape",
    "parse_color",
    "prepare_image",
    "render_adaptive_png",
    "render_ascii_png",
    "resolve_ramp_chars",
]
