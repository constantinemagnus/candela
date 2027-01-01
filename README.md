<div align="center">
  <img src="assets/icons/candela.svg" alt="Candela logo" width="128" />

  <h1>Candela</h1>

  <p><strong>A fast, minimal HDR and SDR image and animation viewer</strong></p>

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

## What it does

- **Opens almost everything:** everyday photos, vector graphics, HDR stills, and animated GIF, APNG, WebP, JPEG XL, and AVIF files with play/pause and frame stepping.
- **True HDR when you have it:** displays HDR images natively in BT.2100 PQ on HDR monitors, and tone-maps them cleanly to sRGB on SDR screens.
- **Respects your colors:** keeps embedded color profiles, HDR transfer functions, gain maps, and wide-gamut colors intact from file to screen.
- **Stays smooth on huge images:** decodes in the background so panning big panoramas feels instant, then sharpens the image once you stop moving.
- **Quick folder browsing:** keeps recent images cached in memory and preloads neighbors ahead of time. Use the arrow keys or the thumbnail strip to jump around.
- **Multiple windows:** press `N` to open another window and compare images side by side. Each one browses, zooms, and rotates on its own.
- **Sidebar and HDR histogram:** see image details, output info, and EXIF metadata alongside a live histogram marking SDR white (203 nits), each stop above it, and the declared peak brightness.
- **Simple inspection tools:** tweak exposure on the fly, swap transparency backgrounds (black, middle gray, white, or checkerboard), or run `--diagnostics` to check what your display supports.

## Supported formats

- **Still and animated:** JPEG XL, AVIF (including `.avis`), PNG / APNG, WebP, GIF
- **Still:** JPEG, TIFF, QOI, OpenEXR, Radiance HDR, JPEG XR, BMP, ICO, SVG / SVGZ, Netpbm, PFM
- **Optional (still):** HEIC / HEIF (build with `--features heic`)

Works with SDR, PQ, HLG, CMYK, gain maps, and linear RGB (including scRGB) images on both HDR and SDR displays. See [FORK.md](FORK.md#supported-formats) for the full format matrix.

## Requirements

- **Graphics:** Vulkan on Linux, DirectX 12 on Windows, or Metal on macOS.
- **Linux display server:** a native Wayland session (no X11 fallback). HDR requires compositor HDR and Wayland color-management support.
- **Display:** an HDR screen lets you see the full dynamic range, though SDR displays work right away via tone mapping.

## Downloads

Prebuilt Linux and Windows packages are on [GitHub Releases](https://github.com/constantinemagnus/candela/releases).

- **Linux (`x86_64` AppImage):** needs glibc 2.36+, a native Wayland session, and a Vulkan driver.
- **Windows (`x86_64` portable ZIP and NSIS installer):** install via WinGet or download from Releases. Builds aren't code-signed yet, so SmartScreen may show a warning. Click **More info** → **Run anyway** to open it.

  ```console
  winget install ConstantineMagnus.Candela
  ```
- **macOS (Metal):** manual and version-tag CI runs produce an Apple silicon DMG as the `candela-macos-dmg` workflow artifact. It hasn't been tested on macOS hardware yet, so please verify HDR and display output on your own screen. The app is only ad-hoc signed and not notarized, so Gatekeeper may block it — if you trust the download, open it via [System Settings → Privacy & Security → Open Anyway](https://support.apple.com/en-us/102445).

All prebuilt packages leave out HEIC/HEIF support. Build from source with `--features heic` (or use the Arch `PKGBUILD`) if you want it.

## Building from source

Install the Rust toolchain listed in [rust-toolchain.toml](rust-toolchain.toml), plus `pkg-config` and `dav1d` 1.3.0+ development files (AVIF is enabled by default):

- **Linux:** install `pkgconf` / `pkg-config` and your distro's `dav1d` dev package.
- **macOS:** `brew install pkgconf dav1d`
- **Windows:** use an x64 static MSVC build of `dav1d` linked against the static C runtime, such as vcpkg's `dav1d:x64-windows-static`. Point `PKG_CONFIG_PATH` at its `lib\pkgconfig` directory and set `SYSTEM_DEPS_DAV1D_LINK=static`.

```console
git clone https://github.com/constantinemagnus/candela.git
cd candela
cargo build --release --locked
./target/release/candela path/to/image.avif
```

- **HEIC/HEIF support:** install `libheif` 1.23+ with an HEVC decoder and run `cargo build --release --locked --features heic`.
- **Linux desktop integration:** run `./packaging/linux/install-local.sh` after the default build, or use the [Arch PKGBUILD](packaging/arch/PKGBUILD) (which turns on HEIC/HEIF). See [FORK.md](FORK.md#building--installing) for more build details.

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

Pass one or more image paths on the command line, drag a file onto the window, or press `O` / `Ctrl+O` to open the file picker.

- **One image:** browse the rest of its folder as usual.
- **Several images from the same folder:** `←` / `→`, `Home` / `End`, and the thumbnail strip step through just those images, in the order you gave them, until you open something else.
- **Images from different folders:** Candela opens the first image along with its folder.

Every window browses independently, so press `N` to compare images side by side. Launching without any arguments opens the welcome screen; `--diagnostics` shows a color-bar test pattern and prints display details.

Candela uses HDR automatically when your display supports it and falls back to sRGB otherwise. Override that with `--output pq` or `--output sdr`, and tweak memory limits with `--cache` and `--gpu-memory`.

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
| `1` / Numpad `1` | Zoom to 1:1 (one image pixel per physical display pixel, including on HiDPI screens) |
| `+` / `=` / Numpad `+` | Zoom in |
| `-` / Numpad `-` | Zoom out |
| `W` `A` `S` `D` | Pan up / left / down / right |
| `←` / `→` | Previous / next image |
| `Ctrl+←` / `Ctrl+→` (macOS: `Cmd`) | Rotate the view 90° counterclockwise / clockwise (doesn't touch the file) |
| `Home` / `End` | First / last image |
| `F5` | Reload the image from disk |
| `Delete` (macOS: also `Cmd+Backspace`) | Move the image to the trash |
| `[` / `]` | Decrease / increase exposure |
| `R` | Reset view, rotation, and exposure |
| `B` | Cycle background (black, middle gray, white, checkerboard) |
| `G` | Toggle thumbnail strip (hides with the toolbar) |
| `I` | Toggle info sidebar |
| `T` | Cycle toolbar (auto-hide, pinned, hidden) |
| `F11` / `Enter` | Toggle fullscreen |
| `Esc` | Leave fullscreen |
| `N` / `Ctrl+N` (macOS: `Cmd`) | Open a new, empty window |
| `Q` / `Ctrl+W` (macOS: `Cmd`) | Close the window (closing the last one quits Candela) |

### Mouse and touchpad

| Input | Action |
| --- | --- |
| Left-drag | Pan |
| Scroll wheel | Zoom in / out (or scroll the thumbnail strip when hovering over it) |
| Two-finger scroll | Pan |
| Pinch | Zoom in / out |
| Primary double-click | Toggle fullscreen |
| Right-click | Open the context menu on the image or welcome screen: copy and paste, **View** and **Navigate** submenus, reload, show in the file manager, move to trash, **New Window** (`N`), and **Close Window** (`Q`) |

## Troubleshooting

- **No HDR or washed-out colors:** make sure HDR is turned on in your OS or compositor settings and supported by your monitor.
- **Check what Candela sees:** press `I` for live image and output details, or run `candela --diagnostics` for a full report.
- **Force an output mode:** try `--output pq` or `--output sdr`. If PQ isn't available, Candela tells you why.
- **Won't start on Linux:** check that you're running in a native Wayland session with a working Vulkan driver.
- **Need verbose logs:** run with `RUST_LOG=candela=debug,xl_view=debug` to print debug logs to stderr.

## How it works

1. **Decode:** images decode on a background thread so the window stays responsive on large files.
2. **Normalize:** pixels are converted once into a shared 16-bit-per-channel working format.
3. **Cache:** recently viewed images stay in RAM and neighbors preload in the background within your memory budget.
4. **Render:** the GPU handles fast interactive panning and zooming, while a sharper CPU resampler fills in once you stop moving.
5. **Present:** frames are color-managed and sent out as HDR (PQ) or tone-mapped SDR for your active display.

## Reporting issues

Open an issue on [GitHub](https://github.com/constantinemagnus/candela/issues) with your OS, display setup, GPU driver, and the output of `candela --diagnostics`.

## Credits

Candela is a fork of [XL-View](https://github.com/andrinbr/xl-view) by Andrin Brunner and contributors, who built the JPEG XL decoder integration, HDR rendering pipeline, tiled rendering, resampling, Wayland color management, and UI. See [FORK.md](FORK.md) for what Candela adds and changes.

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

Licensed under **GPL-3.0-only** — see [LICENSE](LICENSE) and [COPYRIGHT](COPYRIGHT). Third-party Rust crate and bundled asset notices are in [THIRD-PARTY-LICENSES.html](docs/legal/THIRD-PARTY-LICENSES.html).
