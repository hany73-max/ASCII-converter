# ASCII-converter

A modular Python 3.13 package that converts images or entire folders of images into high-resolution, vibrant, full-color ASCII art PNGs—with calibrated monospace font metrics, sub-cell 6D shape & edge-aware character mapping, color-pop tone mapping, and optional CRT phosphor bloom.

---

## Features

- **Crisp, High-Detail Mapping Modes**
  - `shape` *(default)*: 6-dimensional (`3×2` sub-cell) shape-vector matching with directional sub-cell contrast enhancement (`--edge-boost`) so contours, hair strands, and textures align with glyph geometry.
  - `edge`: Empirical density shading combined with physical-aspect Sobel structure-tensor edge detection (`|`, `/`, `-`, `\`) for sharp outlines.
  - `density`: Fast nearest-density mapping calibrated against the actual rendered ink coverage of each glyph in the active font.
- **Vibrant Colors Without Crushed Shadows**
  - Separates the luminance mapping stream from the foreground color stream.
  - Auto-contrast, shadow-lifting gamma, vibrance-aware saturation, and HSV foreground value compensation (`--color-boost`) keep dark chromatic details legible against dark backgrounds.
  - Respects EXIF orientation tags (`ImageOps.exif_transpose`) and composites alpha channels cleanly over the configured background.
- **Zero Stretching (True Monospace Font Metrics)**
  - Auto-discovers system monospace fonts (`CascadiaMono`, `Consolas`, `Courier New`, `DejaVu Sans Mono`, etc.) or loads any custom `.ttf`/`.otf`/`.ttc`.
  - Measures empirical `cell_w` and `cell_h` and computes exact grid dimensions (`columns × rows`) so the exported PNG matches the source image's aspect ratio.
- **Vectorized PNG Renderer & CRT Effects**
  - Renders directly to full-color RGB PNGs via NumPy strip compositing—no terminal screenshots required.
  - Optional two-pass CRT/neon phosphor bloom (`--glow`) and scanline modulation (`--scanlines`), plus optional `.txt` sidecar export (`--save-txt`).

---

## Setup

Managed with [`uv`](https://docs.astral.sh/uv/) on Python 3.13+:

```powershell
# Sync dependencies and install the `ascii-converter` CLI into .venv
uv sync
```

*(If working completely offline with cached wheels, use `uv sync --offline`.)*

---

## Quickstart & Usage

### Convert a Folder of Images

```powershell
uv run ascii-converter images -o output
```

### Convert a Single Image

```powershell
uv run ascii-converter images/image1.jpg -o output/toji.png
```

You can also invoke via `uv run main.py ...` or `uv run python -m ascii_converter ...`.

### Style Presets

Use `--preset` as a starting point and override any flag on top:

| Preset | Description |
| --- | --- |
| `vibrant` *(default)* | High-resolution 6D shape mapping (`340` cols, `10px` font), graphic symbol ramp, boosted colors, subtle bloom (`glow=0.25`) |
| `adaptive` | Uniform-font complexity-adaptive resolution: smooth calm tonal shading in flat regions, crisp shape detail on subjects |
| `crt` | Stronger phosphor bloom (`glow=0.55`), scanlines (`0.28`), deeper dark canvas |
| `crisp` | Zero glow, extra sharpening (`sharpness=1.30`, `edge_boost=0.80`) |
| `sketch` | Sobel directional `edge` mode with the `classic` ramp |
| `blocks` | Unicode block shading (` ·.:░▒▓█`) in `density` mode |

### Adaptive Resolution (Complexity-Driven)

When flat backgrounds or smooth gradients look too noisy at uniform character detail, enable `--preset adaptive` or `--adaptive`:

```powershell
# Default adaptive mode (uniform 10px font, smooth calm shading in flat areas, sharp detail on subjects)
uv run ascii-converter images -o output/adaptive --preset adaptive

# Stronger smoothing in flat regions with higher complexity threshold
uv run ascii-converter images/image1.jpg -o output/toji_calm.png --adaptive 0.24 --adaptive-levels 3
```

Low-complexity regions (low luminance variance, flat color, weak Sobel edges) are smoothly filtered and mapped to calm tonal characters (` .:-=+*#%@`), while high-detail areas (architecture, hair, faces, text, outlines) keep full `1×` shape resolution—with uniform typography across the entire image.

### Examples

```powershell
# Retro CRT monitor look with stronger neon bloom and scanlines
uv run ascii-converter images/image6.jpg -o output/eren_crt.png --preset crt --columns 220

# Ultra-crisp edge-aware sketch with a plain-text sidecar
uv run ascii-converter images/image5.jpg -o output/sketch.png --preset sketch --save-txt

# Custom dark navy background, higher resolution, no glow
uv run ascii-converter images/image1.jpg -o output/toji_hi.png -c 300 -s 16 --no-glow -b "#070b14"

# Recursively convert a nested folder using Consola font and block glyphs
uv run ascii-converter path/to/photos -o output/batch --recursive --font consola --preset blocks
```

---

## CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `input` | *(required)* | Input image file or directory of images |
| `-o, --output` | `output` | Output `.png` path (single image) or output directory |
| `--preset` | `vibrant` | Base preset: `vibrant`, `adaptive`, `crt`, `crisp`, `sketch`, `blocks` |
| `-c, --columns` | `340` | Character columns across output width |
| `-s, --font-size` | `10` | Monospace glyph font size in pixels |
| `--font` | auto | Path, filename, or stem of a `.ttf`/`.otf`/`.ttc` font |
| `--line-spacing` | `1.0` | Vertical cell height multiplier |
| `-m, --mode` | `shape` | Mapping mode: `shape`, `edge`, or `density` |
| `-r, --ramp` | `detailed` | Ramp preset (`detailed`, `alphanumeric`, `classic`, `standard`, `minimal`, `blocks`, `matrix`) or custom string |
| `--contrast` | `1.06` | Luminance contrast multiplier |
| `--saturation` | `1.30` | Vibrance-aware saturation multiplier |
| `--gamma` | `0.74` | Luminance gamma (`< 1` lifts shadows/midtones) |
| `--brightness` | `1.0` | Overall brightness multiplier |
| `--sharpness` | `1.0` | Pre-mapping unsharp mask strength |
| `--color-boost` | `0.65` | Foreground HSV value lift (`0..1`) to prevent shadow crushing |
| `--edge-boost` | `0.50` | Sub-cell directional contrast sharpening in `shape` mode |
| `--edge-threshold` | `0.30` | Normalized Sobel gradient threshold (`0..1`) in `edge` mode |
| `--black-point` | `0.025` | Luminance cutoff (`0..0.5`) rendered as blank space |
| `--no-auto-contrast` | off | Disable percentile luminance stretching |
| `--glow [STRENGTH]` | `0.25` | CRT/neon phosphor bloom (`--glow` alone sets `0.45`) |
| `--no-glow` | off | Disable phosphor bloom (`glow=0.0`) |
| `--scanlines [STRENGTH]` | `0.0` | CRT scanline intensity (`0..1`; `--scanlines` alone sets `0.30`) |
| `-b, --bg-color` | `#0b0c10` | Background color (`#RRGGBB`, `#RGB`, or `R,G,B`) |
| `--bg-tint` | `0.0` | Subtle cell background color bleed (`0..0.5`) |
| `--padding` | `0` | Outer canvas border padding in pixels |
| `--invert` | off | Invert luminance mapping |
| `--save-txt` | off | Save a `.txt` file alongside each PNG |
| `--recursive` | off | Recurse into subdirectories for folder inputs |
| `--adaptive [THRESHOLD]` | off (`0.18`) | Enable uniform-font complexity-adaptive smoothing (`0 < THRESHOLD <= 1`) |
| `--no-adaptive` | off | Disable adaptive resolution (overrides `--preset adaptive`) |
| `--adaptive-levels` | `2` | Calm-region spatial smoothing strength when adaptive is enabled (`1`–`4`) |

---

## Python API

```python
from pathlib import Path
from ascii_converter import RenderConfig, convert_image_file

config = RenderConfig(
    columns=340,
    font_size=10,
    mode="shape",
    saturation=1.35,
    glow=0.35,
)
result = convert_image_file(
    Path("images/image1.jpg"),
    Path("output/image1.png"),
    config,
)
print(result.output_path, result.output_size, f"{result.elapsed_ms:.0f}ms")
```

---

## Project Structure

```text
ASCII-converter/
├── ascii_converter/
│   ├── __init__.py       # Public package exports
│   ├── __main__.py       # `python -m ascii_converter` entry point
│   ├── config.py         # RenderConfig, color/ramp parsing, style presets
│   ├── fonts.py          # Monospace font discovery, metrics & glyph atlas
│   ├── preprocessing.py  # EXIF handling, tone-mapping, HSV color-pop
│   ├── mapping.py        # Density, Sobel edge, and 6D shape-matching mappers
│   ├── adaptive.py       # Uniform-font complexity-adaptive spatial smoothing & mapping
│   ├── renderer.py       # Vectorized PNG compositor, CRT bloom, scanlines
│   ├── pipeline.py       # Single-file & batch folder conversion orchestration
│   └── cli.py            # Argument parser and CLI runner
├── tests/                # Unit tests (stdlib unittest)
├── images/               # Sample input images
├── output/               # Generated full-color ASCII PNGs
├── main.py               # Convenience script entry point
└── pyproject.toml        # Project metadata and uv configuration
```

---

## Running Tests

```powershell
uv run python -m unittest discover -s tests -v
```
