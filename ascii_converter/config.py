"""Configuration, presets, and validation for ASCII art generation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

RGBColor = tuple[int, int, int]
MappingMode = Literal["shape", "edge", "density"]

RAMP_PRESETS: dict[str, str] = {
    "detailed": " .'`^\",:;-~_=+!*<>()/\\|[]{}&%#@",
    "alphanumeric": "".join(chr(i) for i in range(32, 127)),
    "classic": " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    "standard": " .:-=+*#%@",
    "minimal": " .:+*#@",
    "blocks": " ·.:░▒▓█",
    "matrix": " .,:;+107ITVXZ#&@",
}

VALID_MODES: tuple[MappingMode, ...] = ("shape", "edge", "density")


def parse_color(value: str | RGBColor) -> RGBColor:
    """Parse a color specification into an ``(R, G, B)`` tuple in ``0..255``.

    Supports ``(r, g, b)`` tuples, ``#RRGGBB``, ``#RGB``, ``RRGGBB``,
    or comma-separated ``"R,G,B"``.
    """
    if isinstance(value, tuple):
        if len(value) != 3:
            raise ValueError(f"RGB color tuple must have 3 channels, got {value!r}")
        channels: list[int] = []
        for ch in value:
            if isinstance(ch, bool) or not isinstance(ch, int):
                raise ValueError(f"RGB channel must be an integer, got {ch!r}")
            if not 0 <= ch <= 255:
                raise ValueError(f"RGB channel must be in 0..255, got {ch}")
            channels.append(ch)
        return (channels[0], channels[1], channels[2])

    if not isinstance(value, str):
        raise ValueError(f"Unsupported color value: {value!r}")

    text = value.strip()
    if not text:
        raise ValueError("Color string cannot be empty")

    if "," in text:
        parts = [p.strip() for p in text.split(",")]
        if len(parts) != 3:
            raise ValueError(f"Expected 3 comma-separated channels, got {value!r}")
        try:
            rgb = tuple(int(p, 10) for p in parts)
        except ValueError as exc:
            raise ValueError(f"Invalid RGB channel in {value!r}") from exc
        return parse_color(rgb)  # type: ignore[arg-type]

    hex_str = text[1:] if text.startswith("#") else text
    if len(hex_str) == 3:
        hex_str = "".join(c * 2 for c in hex_str)
    if len(hex_str) != 6:
        raise ValueError(
            f"Invalid color {value!r}; expected #RRGGBB, #RGB, or R,G,B"
        )
    try:
        r = int(hex_str[0:2], 16)
        g = int(hex_str[2:4], 16)
        b = int(hex_str[4:6], 16)
    except ValueError as exc:
        raise ValueError(f"Invalid hex color {value!r}") from exc
    return (r, g, b)


def resolve_ramp_chars(ramp: str) -> str:
    """Resolve a ramp preset name or custom string into deduplicated characters."""
    if not isinstance(ramp, str) or not ramp:
        raise ValueError("Character ramp must be a non-empty string or preset name")

    key = ramp.lower()
    is_preset = key in RAMP_PRESETS
    raw = RAMP_PRESETS[key] if is_preset else ramp

    seen: set[str] = set()
    unique: list[str] = []
    if is_preset and " " not in raw:
        seen.add(" ")
        unique.append(" ")
    for ch in raw:
        if ch not in seen:
            seen.add(ch)
            unique.append(ch)

    if len(unique) < 2:
        raise ValueError(
            f"Character ramp must contain at least 2 unique characters, got {ramp!r}"
        )
    return "".join(unique)


@dataclass(frozen=True, slots=True)
class RenderConfig:
    """Configuration controlling preprocessing, ASCII mapping, and PNG rendering."""

    columns: int = 340
    font_size: int = 10
    font_path: str | None = None
    line_spacing: float = 1.0
    mode: MappingMode = "shape"
    ramp: str = "detailed"
    contrast: float = 1.06
    saturation: float = 1.30
    gamma: float = 0.74
    brightness: float = 1.0
    sharpness: float = 1.0
    auto_contrast: bool = True
    color_boost: float = 0.65
    edge_boost: float = 0.50
    edge_threshold: float = 0.30
    black_point: float = 0.025
    glow: float = 0.25
    scanlines: float = 0.0
    bg_color: RGBColor = (11, 12, 16)
    bg_tint: float = 0.0
    padding: int = 0
    invert: bool = False
    save_txt: bool = False
    adaptive: bool = False
    adaptive_threshold: float = 0.18
    adaptive_levels: int = 2

    def __post_init__(self) -> None:
        if self.columns < 8:
            raise ValueError(f"columns must be >= 8, got {self.columns}")
        if self.font_size < 6:
            raise ValueError(f"font_size must be >= 6, got {self.font_size}")
        if self.line_spacing <= 0.2:
            raise ValueError(f"line_spacing must be > 0.2, got {self.line_spacing}")
        if self.mode not in VALID_MODES:
            raise ValueError(
                f"mode must be one of {VALID_MODES}, got {self.mode!r}"
            )
        resolve_ramp_chars(self.ramp)
        if self.contrast <= 0.0:
            raise ValueError(f"contrast must be > 0.0, got {self.contrast}")
        if self.saturation < 0.0:
            raise ValueError(f"saturation must be >= 0.0, got {self.saturation}")
        if self.gamma <= 0.0:
            raise ValueError(f"gamma must be > 0.0, got {self.gamma}")
        if self.brightness <= 0.0:
            raise ValueError(f"brightness must be > 0.0, got {self.brightness}")
        if self.sharpness < 0.0:
            raise ValueError(f"sharpness must be >= 0.0, got {self.sharpness}")
        if not 0.0 <= self.color_boost <= 1.0:
            raise ValueError(f"color_boost must be in 0..1, got {self.color_boost}")
        if self.edge_boost < 0.0:
            raise ValueError(f"edge_boost must be >= 0.0, got {self.edge_boost}")
        if not 0.0 <= self.edge_threshold <= 1.0:
            raise ValueError(
                f"edge_threshold must be in 0..1, got {self.edge_threshold}"
            )
        if not 0.0 <= self.black_point <= 0.5:
            raise ValueError(f"black_point must be in 0..0.5, got {self.black_point}")
        if self.glow < 0.0:
            raise ValueError(f"glow must be >= 0.0, got {self.glow}")
        if not 0.0 <= self.scanlines <= 1.0:
            raise ValueError(f"scanlines must be in 0..1, got {self.scanlines}")
        normalized_bg = parse_color(self.bg_color)
        object.__setattr__(self, "bg_color", normalized_bg)
        if not 0.0 <= self.bg_tint <= 0.5:
            raise ValueError(f"bg_tint must be in 0..0.5, got {self.bg_tint}")
        if self.padding < 0:
            raise ValueError(f"padding must be >= 0, got {self.padding}")
        if not 0.0 < self.adaptive_threshold <= 1.0:
            raise ValueError(
                f"adaptive_threshold must be in (0, 1], got {self.adaptive_threshold}"
            )
        if self.adaptive_levels not in (1, 2, 3, 4):
            raise ValueError(
                f"adaptive_levels must be 1, 2, 3, or 4, got {self.adaptive_levels}"
            )


STYLE_PRESETS: dict[str, RenderConfig] = {
    "vibrant": RenderConfig(),
    "adaptive": RenderConfig(
        adaptive=True,
        adaptive_threshold=0.18,
        adaptive_levels=2,
    ),
    "crt": RenderConfig(
        glow=0.55,
        scanlines=0.28,
        saturation=1.40,
        contrast=1.20,
        bg_color=(7, 9, 14),
    ),
    "crisp": RenderConfig(
        glow=0.0,
        sharpness=1.30,
        edge_boost=0.80,
        contrast=1.12,
        color_boost=0.60,
    ),
    "sketch": RenderConfig(
        mode="edge",
        ramp="classic",
        edge_threshold=0.26,
        glow=0.15,
        sharpness=1.25,
    ),
    "blocks": RenderConfig(
        mode="density",
        ramp="blocks",
        color_boost=0.35,
        glow=0.20,
    ),
}


def get_preset_config(name: str) -> RenderConfig:
    """Return a copy of a named ``STYLE_PRESETS`` configuration."""
    key = name.lower()
    if key not in STYLE_PRESETS:
        valid = ", ".join(STYLE_PRESETS)
        raise ValueError(f"Unknown preset {name!r}; expected one of: {valid}")
    return replace(STYLE_PRESETS[key])
