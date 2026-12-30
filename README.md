<div align="center">
  <img src="assets/icons/candela.svg" alt="Candela logo" width="128" />

  <h1>Candela</h1>

  <p><strong>Minimalist GPU-accelerated multi-format HDR/SDR image and animation viewer</strong></p>

  <p>
    <a href="https://github.com/constantinemagnus/candela/actions/workflows/ci.yml">
      <img src="https://img.shields.io/github/actions/workflow/status/constantinemagnus/candela/ci.yml?branch=main&label=CI&logo=github" alt="CI" />
    </a>
    <a href="LICENSE">
      <img src="https://img.shields.io/badge/license-GPL--3.0-orange" alt="GPL-3.0 License" />
    </a>
  </p>

  <p>
    <a href="assets/screenshot.avif?raw=true">
      <img src="assets/screenshot.avif" alt="Candela viewer screenshot" width="800" />
    </a>
  </p>
</div>

## Features

- **Broad format and animation support:** open modern HDR stills, standard raster/vector formats, and animated GIF, APNG, WebP, JPEG XL, and AVIF sequences with play/pause and frame stepping.
- **True HDR output:** present images via BT.2100 PQ on HDR displays, or tone-map cleanly to sRGB on SDR screens.
- **Color-accurate pipeline:** preserve embedded color profiles, HDR transfer functions, gain maps, and wide-gamut data end-to-end.
- **Smooth large-image handling:** decode off the UI thread and pan across huge panoramas without stutters, followed by high-quality resampling when motion settles.
- **Instant folder browsing:** keep recently viewed images in a bounded memory cache and preload neighbors in the background, or pick an image from the folder's thumbnail strip.
- **Inspector and HDR histogram:** view image, output, and EXIF metadata in the sidebar alongside a live histogram marking SDR white (203 nits), each stop above it, and the declared peak luminance.
- **Quick visual checks:** adjust exposure in real time, switch transparency backdrops (black, middle gray, white, checkerboard), or inspect runtime display capabilities with `--diagnostics`.

## Supported formats

- **Still and animated:** JPEG XL, AVIF (including `.avis`), PNG / APNG, WebP, GIF
- **Still:** JPEG, TIFF, QOI, OpenEXR, Radiance HDR, JPEG XR, BMP, ICO, SVG / SVGZ, Netpbm, PFM
- **Optional (still):** HEIC / HEIF (enabled with `--features heic`)

Supported source encodings include SDR, PQ, HLG, CMYK, gain maps, and linear RGB (including scRGB), all playable and viewable on either HDR or SDR displays. See [FORK.md](FORK.md#supported-formats) for the full capability matrix.

## Requirements

- **Graphics backend:** Vulkan on Linux, DirectX 12 on Windows, or Metal on macOS.
- **Linux display server:** native Wayland session (no X11 fallback). HDR output requires compositor HDR and Wayland color-management support.
- **Display:** an HDR display is recommended for full dynamic range, though SDR displays work out of the box via tone mapping.

## Platform status and prebuilt releases

Linux and Windows packages are published on [GitHub Releases](https://github.com/constantinemagnus/candela/releases).

- **Linux (`x86_64` AppImage):** requires glibc 2.36+, a native Wayland session, and a Vulkan driver.
- **Windows (`x86_64` portable ZIP and NSIS installer):** binaries are currently unsigned, so Windows SmartScreen may show a warning — choose **More info** -> **Run anyway**.
- **macOS (Metal):** Manual and version-tag CI runs build an Apple silicon DMG as the `candela-macos-dmg` workflow artifact. The DMG has not been tested on macOS hardware. Users need to verify HDR and presentation on their own displays. Gatekeeper may block the unsigned, unnotarized DMG, so if you trust the download, choose [System Settings → Privacy & Security → Open Anyway](https://support.apple.com/en-us/102445).

Default prebuilt Linux and Windows packages exclude HEIC/HEIF support; build locally with `--features heic` (or use the Arch `PKGBUILD`) to enable it.

## Building from source

Install the Rust toolchain specified in [rust-toolchain.toml](rust-toolchain.toml), plus `pkg-config` and `dav1d` 1.3.0+ development files (AVIF is enabled by default):

- **Linux:** install `pkgconf` / `pkg-config` and `dav1d` development packages from your distro.
- **macOS:** `brew install pkgconf dav1d`
- **Windows:** provide an x64 static MSVC build of `dav1d` linked against the static C runtime.

```console
git clone --branch candela https://github.com/constantinemagnus/candela.git
cd candela
cargo build --release --locked
./target/release/candela path/to/image.avif
```

- **HEIC/HEIF support:** install `libheif` 1.23+ with an HEVC decoder and build with `cargo build --release --locked --features heic`.
- **Linux desktop integration:** run `./packaging/linux/install-local.sh` for the default build, or use the [Arch PKGBUILD](packaging/arch/PKGBUILD) (which enables HEIC/HEIF). See [FORK.md](FORK.md#building--installing) for detailed build prerequisites.

## Usage

```text
Usage: candela [OPTIONS] [IMAGE]...

Arguments:
  [IMAGE]...  Images to open. Several from one folder are browsed on their own

Options:
      --diagnostics              Show a test pattern and print runtime/display diagnostics
      --output <OUTPUT>          Select the display output encoding [default: auto] [possible values: auto, pq, sdr]
      --background <BACKGROUND>  Select the background used outside and behind transparent image pixels [default: black] [possible values: black, middle-gray, white, checkerboard]
      --toolbar <TOOLBAR>        Select whether the toolbar hides when idle, stays pinned or stays hidden [default: auto] [possible values: auto, pinned, hidden]
      --cache <MIB>              Decoded-image cache budget in MiB, shared by all windows [default: 25% of system RAM, at least 2048, a value of 0 disables the cache]
      --gpu-memory <MIB>         Maximum GPU image memory per window in MiB [default: 1024]
  -h, --help                     Print help
  -V, --version                  Print version
```

Pass one or more file paths on the command line, drag and drop an image onto the window, or press `O` / `Ctrl+O` to open the file picker. With one path, you can browse the other images in its folder. With several paths from one folder, `←` / `→`, `Home` / `End` and the thumbnail strip go through only those images, in the order given, until you open something else. If they are in different folders, the first image opens with its folder. Every window browses on its own, so press `N` to compare images side by side. Launching without arguments opens the welcome screen; `--diagnostics` renders a color-bar test pattern and prints display details instead.

Output defaults to HDR when supported by the display environment and falls back to sRGB otherwise. Override with `--output pq` or `--output sdr`, or tune memory limits with `--cache` and `--gpu-memory`.

## Controls

### Keyboard

| Key | Action |
| --- | --- |
| `O` / `Ctrl+O` | Open an image |
| `Shift+O` | Show the file in the file manager |
| `Ctrl+C` (macOS: `Cmd`) | Copy the image |
| `Ctrl+Shift+C` (macOS: `Cmd`) | Copy the file path |
| `Ctrl+V` (macOS: `Cmd`) | Paste an image or file |
| `Space` | Play or pause animation |
| `,` / `.` | Step back or forward one frame |
| `F` | Fit image to window |
| `1` / Numpad `1` | Show 1:1 (one image pixel per physical display pixel, including on HiDPI displays) |
| `+` / `=` / Numpad `+` | Zoom in |
| `-` / Numpad `-` | Zoom out |
| `W` `A` `S` `D` | Pan up / left / down / right |
| `←` / `→` | Previous / next image in folder |
| `Ctrl+←` / `Ctrl+→` (macOS: `Cmd`) | Rotate the view 90° counterclockwise / clockwise. The file stays unchanged |
| `Home` / `End` | First / last image in folder |
| `F5` | Reload the image from its file |
| `Delete` (macOS: also `Cmd+Backspace`) | Move the image to the system trash |
| `[` / `]` | Decrease / increase exposure |
| `R` | Reset view, rotation and exposure |
| `B` | Cycle background (black, middle gray, white, checkerboard) |
| `G` | Toggle thumbnail strip (hides with the toolbar) |
| `I` | Toggle info sidebar |
| `T` | Cycle toolbar (auto-hide, pinned, hidden) |
| `F11` / `Enter` | Toggle fullscreen |
| `Esc` | Leave fullscreen |
| `N` / `Ctrl+N` (macOS: `Cmd`) | Open a new, empty window |
| `Q` / `Ctrl+W` (macOS: `Cmd`) | Close the window. The last one quits Candela |

### Mouse and touchpad

| Input | Action |
| --- | --- |
| Left-drag | Pan |
| Scroll wheel | Zoom in / out, or scroll the thumbnail strip when over it |
| Two-finger scroll | Pan |
| Pinch | Zoom in / out |
| Primary double-click | Toggle fullscreen |
| Right-click | Open a menu with the most common actions, on the image or the welcome screen |

## Troubleshooting

- **No HDR or washed-out colors:** confirm HDR is enabled in your OS/compositor settings and supported by your display.
- **Inspecting output state:** press `I` for live image and output details, or run `candela --diagnostics` for a full runtime report.
- **Forcing an output mode:** pass `--output pq` or `--output sdr`. If PQ is unavailable, Candela reports why.
- **Startup failure on Linux:** verify you are in a native Wayland session with a working Vulkan driver.
- **Verbose logs:** run with `RUST_LOG=candela=debug,xl_view=debug` to log debug output to stderr.

## Architecture

1. **Decode:** images decode on a background worker so the window stays responsive on large files.
2. **Normalize:** decoded pixels are converted once into a unified 16-bit-per-channel working buffer.
3. **Cache:** recently viewed images stay in RAM and adjacent files preload within the configured budget.
4. **Render:** the GPU draws interactively while a higher-quality CPU resampler sharpens the view once panning stops.
5. **Present:** final frames are color-managed and output as HDR (PQ) or tone-mapped SDR for the active display.

## Reporting issues

Open an issue on [GitHub](https://github.com/constantinemagnus/candela/issues) and include your OS, display environment, GPU driver, and the output of `candela --diagnostics`.

## Upstream attribution

Candela is a fork of [XL-View](https://github.com/andrinbr/xl-view) by Andrin Brunner and contributors, which provides the JPEG XL decoder integration, HDR rendering pipeline, tiled rendering, resampling, Wayland color management, and UI. See [FORK.md](FORK.md) for a full breakdown of Candela's additions and changes.

## Privacy Policy

Candela works offline and doesn't send telemetry or personal data to its
developers or third parties.

Candela reads images and their metadata locally. It doesn't modify your images,
and moves an image to the system trash only when you ask it to. You can view
image metadata in the info sidebar.
Candela relies on your operating system's security and access controls to
protect local data.

To speed up browsing, Candela caches images in memory and may preload other
supported images in the same folder. [Disabling the cache](#usage) also
turns off automatic preloading.

Candela doesn't create its own log files. Its log and diagnostic output may
contain file paths and system information. Depending on how Candela is started,
your system may record that output. Review the output before sharing it and
remove any private information.

Your operating system and the app store you use may collect data, such as
installation statistics and crash reports, under their own privacy policies and
settings.

## Disclaimer

Candela is free of charge and, to the extent permitted by applicable law,
provided "as is", without any warranty. There's no guarantee that it works
correctly, suits your purpose, or doesn't infringe anyone's rights. Use it at
your own risk. To the extent permitted by applicable law, the authors and
contributors are not liable for any damage or loss caused by using it or being
unable to use it, including lost data, damage to hardware or software, and
financial loss. Nothing in this notice limits any liability that cannot be
limited by law, such as liability for intent or gross negligence.

- **Accuracy:** what you see depends on your display, operating system,
  graphics drivers, and settings. Don't rely on Candela alone for
  color-critical or professional work.
- **Brightness:** HDR images and the test pattern can be very bright on HDR
  displays. Lower the exposure or display brightness if this is uncomfortable.
- **Resources:** very large images can use a lot of memory and graphics
  resources and may slow down your computer.
- **Untrusted files:** opening files from unknown sources carries some risk.
  Only open images you trust. Candela may automatically preload other
  supported images in the same folder.

**Trademarks:** Linux is a registered trademark of Linus Torvalds. Windows and
DirectX are trademarks of the Microsoft group of companies. macOS and Metal are
trademarks of Apple Inc. Vulkan is a registered trademark of The Khronos Group
Inc. Candela is an independent project and is not affiliated with or endorsed
by these trademark owners.

## License

Licensed under **GPL-3.0-only** — see [LICENSE](LICENSE) and [COPYRIGHT](COPYRIGHT). Third-party Rust crate and bundled asset notices are listed in [THIRD-PARTY-LICENSES.html](docs/legal/THIRD-PARTY-LICENSES.html).
