<img src="assets/icons/candela.svg" alt="Candela logo" width="128" />

# Candela

Minimalist GPU-accelerated multi-format HDR/SDR and animation viewer

[![Candela CI](https://github.com/constantinemagnus/candela/actions/workflows/ci.yml/badge.svg?branch=candela)](https://github.com/constantinemagnus/candela/actions/workflows/ci.yml)

## Features

- **HDR output:** present images through BT.2100 PQ on HDR displays or sRGB on SDR displays.
  HDR images are tone-mapped when they exceed the display's available brightness range.
- **Accurate color:** preserve HDR and color profile information through the image-processing pipeline
- **Responsive large-image viewing:** open panoramas and other large images without blocking the UI, with smooth panning
- **Sharp scaling:** high-quality resampling for a detailed view
- **Image cache and preloading:** keep recent images in memory and preload adjacent files for faster browsing
- **Info sidebar:** inspect image, output, and EXIF details beside the image, and adjust exposure and background
- **Histogram:** see how an image's brightness spreads from shadows to HDR highlights.
  Dashed lines mark SDR white (203 nits) and each stop above it, a solid line the peak declared in its metadata.
- **Exposure adjustment:** brighten or darken an image to inspect highlights and shadows
- **Selectable backgrounds:** assess contrast, edges, and transparency on different backgrounds
- **Display diagnostics:** show a test pattern and runtime/display information

## Building from source

Use the Rust toolchain in [rust-toolchain.toml](rust-toolchain.toml).
Install pkg-config and dav1d 1.3.0 or newer with development files.
On macOS, run `brew install pkgconf dav1d`. On Windows use an x64 static
MSVC build of dav1d with the static C runtime.

```console
git clone --branch candela https://github.com/constantinemagnus/candela.git
cd candela
cargo build --release --locked
./target/release/candela path/to/image.avif
```

The default build includes AVIF. To add HEIC/HEIF, install libheif 1.23 or
newer with an HEVC decoder and run `cargo build --release --locked --features heic`.

On Linux, run `./packaging/linux/install-local.sh` for desktop integration
with the default build. The [Arch package](packaging/arch/PKGBUILD) enables
HEIC/HEIF. See [FORK.md](FORK.md#building--installing) for prerequisites.

## Requirements

- **A compatible graphics backend:** Candela uses Vulkan on Linux, Vulkan or
  DirectX 12 on Windows, and Metal on macOS.
- **A native Wayland session on Linux:** there is no X11 fallback. HDR output
  additionally requires compositor HDR and Wayland color-management support.
- **HDR support:** an HDR-capable display and compatible display environment
  are required for the full experience. SDR displays still work, but HDR images
  are tone-mapped down to SDR.

## Usage

```text
Usage: candela [OPTIONS] [IMAGE]

Arguments:
  [IMAGE]  Image to open

Options:
      --diagnostics              Show a test pattern and print runtime/display diagnostics
      --output <OUTPUT>          Select the display output encoding [default: auto] [possible values: auto, pq, sdr]
      --background <BACKGROUND>  Select the background used outside and behind transparent image pixels [default: black] [possible values: black, middle-gray, white, checkerboard]
      --toolbar <TOOLBAR>        Select whether the toolbar hides when idle, stays pinned or stays hidden [default: auto] [possible values: auto, pinned, hidden]
      --cache <MIB>              Decoded-image cache budget in MiB [default: 25% of system RAM, at least 2048, a value of 0 disables the cache]
      --gpu-memory <MIB>         Maximum GPU image memory in MiB [default: 1024]
  -h, --help                     Print help
  -V, --version                  Print version
```

Open an image by passing it on the command line, dropping an image onto
the window, or pressing `O` / `Ctrl+O` to use the file picker. With no image
argument, the viewer shows a welcome screen. Use `--diagnostics` to display
the color-bar test pattern instead.

By default, the viewer uses HDR output when the display supports it and sRGB
otherwise. Use `--output pq` or `--output sdr` to require a mode,
`--background` to change what shows behind transparent pixels, `--toolbar` to
pin or hide the toolbar, and `--cache` / `--gpu-memory` to tune memory use.

## Controls

### Keyboard

| Key | Action |
| --- | --- |
| `O` / `Ctrl+O` | Open an image |
| `Space` | Play or pause animation |
| `,` / `.` | Step back or forward one frame |
| `F` | Fit image to window |
| `1` / Numpad `1` | 1:1 (one image pixel per logical pixel) |
| `+` / `=` / Numpad `+` | Zoom in |
| `-` / Numpad `-` | Zoom out |
| `W` `A` `S` `D` | Pan up / left / down / right |
| `←` / `→` | Previous / next image in folder |
| `[` / `]` | Decrease / increase exposure |
| `R` | Reset view and exposure |
| `B` | Cycle background (black, middle gray, white, checkerboard) |
| `I` | Toggle the info sidebar |
| `T` | Cycle toolbar (auto-hide, pinned, hidden) |
| `F11` / `Enter` | Toggle fullscreen |
| `Esc` | Leave fullscreen |
| `Q` / `Ctrl+Q` | Quit |

### Mouse and touchpad

| Input | Action |
| --- | --- |
| Left-drag | Pan |
| Scroll wheel | Zoom in / out |
| Two-finger scroll | Pan |
| Pinch | Zoom in / out |
| Primary double-click | Toggle fullscreen |

## Supported image formats

Candela plays animated GIF, APNG, WebP, JPEG XL and AVIF sequences. It also
opens JPEG, PNG, TIFF, QOI, OpenEXR, Radiance HDR, JPEG XR, BMP, ICO, SVG,
Netpbm and PFM. See the [format table](FORK.md#supported-formats) for HDR,
gain map and optional HEIC/HEIF support.

Supported source encodings include SDR, PQ, HLG, gain maps, and linear RGB (including scRGB).
All can be displayed in either HDR or SDR mode.

## Troubleshooting

- **No HDR or washed-out colors:** make sure HDR is enabled in your display
  environment and that your display actually supports it.
- **Check the display details:** press `I` to inspect the selected output and
  image information, or run `candela --diagnostics` for a detailed report.
- **Wrong output selected:** use `--output pq` or `--output sdr` to override
  automatic selection. If PQ output is unavailable, Candela reports why.
- **It won't start:** on Linux, confirm you are using a native Wayland session.
  Also confirm that a working Vulkan driver is installed.
- **More detail:** set `RUST_LOG=candela=debug,xl_view=debug` for debug logging to stderr.

## Architecture

Candela works like this (simplified):

1. **Decode:** An image is read on a background worker so the window stays
   responsive, even for very large images.
2. **Store:** Each image is converted once into a single high-precision
   (16-bit-per-channel) buffer that the rest of the app draws from.
3. **Cache:** Recently viewed images are cached, and adjacent images are
   preloaded when the cache budget allows, reducing delays when browsing.
4. **Draw:** The GPU displays the image while a higher-quality CPU resize
   produces a sharp result once you stop panning.
5. **Display:** The image is prepared for the active display and shown in HDR
   or SDR as appropriate.

## Reporting issues

Use [Candela issues](https://github.com/constantinemagnus/candela/issues).
Include the operating system, display environment, GPU driver and relevant
`--diagnostics` output.

## Upstream attribution

Candela is a fork of [XL-View](https://github.com/andrinbr/xl-view) by Andrin
Brunner and contributors. XL-View provides the JPEG XL decoder integration,
HDR rendering pipeline, tiled rendering, resampling, Wayland color management
and user interface. [FORK.md](FORK.md) describes Candela’s changes.

## License

Copyright information is available in [COPYRIGHT](COPYRIGHT). Candela is
licensed under GPL-3.0-only, see [LICENSE](LICENSE). License information for
Rust dependencies and the bundled third-party assets is available in
[THIRD-PARTY-LICENSES.html](docs/legal/THIRD-PARTY-LICENSES.html).
