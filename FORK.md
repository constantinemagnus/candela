# Candela (Fork of XL-View)

**Candela** (`io.github.constantinemagnus.candela`) is a fork of [XL-View](https://github.com/andrinbr/xl-view) by Andrin Brunner and contributors.

All credit for the core HDR presentation pipeline, tiled large-image rendering, resampling, Wayland color management, and user interface goes to the upstream **XL-View** project. Candela remains licensed under **GPL-3.0-only** (see [LICENSE](LICENSE) and [COPYRIGHT](COPYRIGHT)) and builds on top of XL-View with multi-format decoding, HDR gain maps across formats, bounded-memory animation playback, and Linux, Windows, and macOS packaging.

## Supported Formats

Decoding dispatches by file magic bytes first (with extension fallback), so misnamed or extensionless files still open cleanly. All formats finalize into XL-View's canonical premultiplied linear-light BT.2020 RGBA16F pipeline.

| Format | Extensions | Color / HDR / Gain Maps | Animation | Backend / System Deps |
| --- | --- | --- | --- | --- |
| **JPEG XL** | `.jxl` | SDR, PQ, HLG, linear/scRGB, ICC, JXL gain maps | Animated JXL | `jxl` (upstream, pure Rust) |
| **AVIF / AVIS** | `.avif`, `.avis` | 8/10/12-bit SDR, PQ, HLG, ICC, `clli`/`mdcv`, ISO 21496-1 `tmap` gain maps | Streaming `.avis` (`msf1`) | `dav1d` (requires **`libdav1d`**) |
| **HEIC / HEIF** | `.heic`, `.heif` | 8/10/12-bit SDR, PQ, HLG, ICC, ISO and Apple HDR gain maps | Still | `libheif-rs` (**optional `--features heic`**, requires **`libheif`**) |
| **JPEG** | `.jpg`, `.jpeg` | SDR, ICC, EXIF/XMP, Ultra HDR gain maps (ISO 21496-1 & legacy `hdrgm`) | Still | `zune-jpeg` (pure Rust) |
| **PNG / APNG** | `.png` | 8/16-bit SDR, `cICP`/`mDCv`/`cLLi` HDR, ICC, sRGB, `gAMA`/`cHRM` | APNG streaming | `png` (pure Rust) |
| **WebP** | `.webp` | SDR, alpha, ICC, EXIF/XMP | Animated WebP | `image-webp` (pure Rust) |
| **GIF** | `.gif` | SDR, transparency | Animated GIF | `gif` (pure Rust) |
| **JPEG XR** | `.jxr`, `.wdp` | 8/16-bit SDR (ICC) and float/fixed scRGB HDR | Still | `jxr` (pure Rust) |
| **OpenEXR** | `.exr` | Linear HDR float16/float32, chromaticities | Still | `exr` (pure Rust) |
| **Radiance HDR** | `.hdr` | Linear RGBE HDR | Still | Built-in pure Rust RGBE/XYZE parser |
| **TIFF / BigTIFF** | `.tif`, `.tiff` | Integer & float (linear HDR), Gray/RGB/CMYK, ICC, EXIF/XMP (first IFD) | Still | `tiff` (pure Rust) |
| **QOI** | `.qoi` | SDR sRGB / linear | Still | `qoi` (pure Rust) |
| **BMP** | `.bmp` | SDR (DIB headers, bitfields, RLE, ICC) | Still | Built-in (pure Rust) |
| **ICO** | `.ico` | SDR (selects highest-resolution/depth entry, PNG & BMP payloads) | Still | Built-in (pure Rust) |
| **SVG / SVGZ** | `.svg`, `.svgz` | Vector rasterization to SDR sRGB with dynamic viewport re-rasterization | Still | `resvg` (pure Rust) |
| **Netpbm / PFM** | `.ppm`, `.pgm`, `.pbm`, `.pam`, `.pfm` | SDR (`P1`–`P7`) & linear float HDR (`PF`/`Pf`) | Still | Built-in (pure Rust) |

> **System library notes:**
> - **`libdav1d`** (≥ 1.3.0) is required at build time and runtime for AVIF and animated AVIS decoding.
> - **`libheif`** (≥ 1.23, with an HEVC decoder plugin such as `libde265`) is only required when enabling optional HEIC/HEIF support via `--features heic`.

## Animation Controls

Animated GIF, APNG, WebP, JPEG XL, and AVIF (`.avis`) files stream sequentially through a bounded-memory frame buffer without decoding every frame into RAM upfront. All standard viewer shortcuts from [README.md](README.md#controls) remain unchanged, plus:

| Key | Action |
| --- | --- |
| `Space` | Play / pause animation |
| `,` | Step backward one frame (pauses playback) |
| `.` | Step forward one frame (pauses playback) |

## Thumbnail Strip

`G` or the film-strip button toggles a strip of the current folder's images above the toolbar's buttons. It is off at launch and hides together with the toolbar. Click a thumbnail to open its image. Thumbnails are decoded in the background while no image is being opened or preloaded, with a 512 MiB limit per file, and always show the SDR image of gain map files.

## Building & Installing

### Prerequisites (Linux)

- Rust toolchain matching [rust-toolchain.toml](rust-toolchain.toml)
- Native Wayland session and Vulkan driver (same requirements as upstream XL-View)
- `dav1d` (`libdav1d` + `pkg-config` headers)
- Optional for HEIC/HEIF: `libheif` (≥ 1.23) and `clang` (for bindgen if needed)

On Arch Linux:

```console
sudo pacman -S --needed dav1d libheif wayland vulkan-icd-loader pkgconf
```

### Build from Source

```console
git clone https://github.com/constantinemagnus/candela.git
cd candela

# Default build (includes AVIF via libdav1d; excludes HEIC)
cargo build --release --locked

# Full build with HEIC/HEIF support (requires libheif)
cargo build --release --locked --features heic

# Run
./target/release/candela path/to/image.avif
```

### Local Desktop Integration (Linux)

Install `candela`, the `io.github.constantinemagnus.candela` desktop entry, AppStream metainfo, and hicolor icons into `~/.local`:

```console
./packaging/linux/install-local.sh
```

### Arch Linux (`PKGBUILD`)

Build and install `candela-git` (built with `--features heic`, providing `candela`):

```console
cd packaging/arch
makepkg -si
```

## Upstream Rebase Strategy

Candela is structured to keep rebases onto upstream `andrinbr/xl-view` mechanical and low-conflict:

- **Library vs. binary split:** `[lib] name = "xl_view"` in [Cargo.toml](Cargo.toml) stays untouched so every `use xl_view::` import remains identical to upstream, while `[[bin]] name = "candela"` builds the `candela` executable with Wayland `app_id = "io.github.constantinemagnus.candela"`.
- **Self-contained fork modules:** Multi-format decoders live under `src/decode/decoders/`, animation playback lives in `src/app/animation.rs` and `src/gpu/animation.rs`, EXIF is read by `src/metadata/exif_block.rs`, the thumbnail strip lives in `src/app/thumbnails.rs` and `src/ui/strip.rs`, and the context menu lives in `src/app/context_menu.rs` and `src/ui/context_menu.rs`, wired into upstream code via minimal hooks. Upstream's own decoders for the same formats (`src/decode/jpeg.rs`, `png.rs`, `tiff.rs` and `exr.rs`) and the generators, READMEs and most fixtures of their tests are left out, so a merge deletes them again.
- **Sibling packaging files:** Linux desktop/AppStream files (`packaging/linux/io.github.constantinemagnus.candela.*`) and `packaging/arch/PKGBUILD` sit alongside upstream's `packaging/linux/io.github.andrinbr.xl-view.*`, keeping upstream packaging files at zero diff against `main`. `packaging/linux/appimage/AppImage-RUNTIME-LICENSE.candela.txt` keeps the notice of AppImageKit's `AppRun`, which Candela's AppImage still contains and upstream's no longer does.
- **Upstream's release workflow is left out:** `.github/workflows/release.yml` would build and publish XL-View for Candela's version tags. Candela's packages come from `.github/workflows/ci.yml`, which therefore keeps running for tags.
- **Frozen upstream core files:** The following upstream files are kept strictly untouched so upstream GPU/UI/JXL improvements rebase cleanly:
  - `src/gpu/presentation.rs` (except the view rotation, the exact view center and the number of blur panels, see below)
  - `src/gpu/shaders/presentation.wgsl` (except the view rotation, the exact view center and the number of blur panels, see below)
  - `src/gpu/tiles.rs`
  - `src/gpu/mip.rs`
  - `src/gpu/upload.rs`
  - `src/ui/*` (except the fork's own `src/ui/strip.rs` and `src/ui/context_menu.rs` with their `tests.rs`, and their hooks, listed below)
  - `src/decode/cmyk.rs`
  - `src/decode/coordinator.rs`
  - `src/decode/gain_map.rs`
  - `src/decode/jxl.rs`
  - `src/decode/jxl/gain_map.rs`
  - `src/decode/rows.rs`
  - `deny.toml`
  - (`src/decode/pipeline.rs` carries only the single-line `svg: None` field initializer in `DecodedImage`.)
  - (`src/decode/input.rs` carries only what counts its blocks: `KEPT_BLOCKS` is 2 instead of 8, `kept_bytes` and `block_bytes` depend on the memory ceiling that `Input::new` gets, `counted_bytes`, room is made before a block is allocated and with `try_reserve_exact`, and `Clone` exists only in tests. In Candela, only JPEG XL files are read through it.)
  - (`src/gpu/presentation.rs` and `src/gpu/shaders/presentation.wgsl` carry only three changes from Candela. The view rotation: the uniform `quarter_turns`, and in the shader `window_to_image`, `resampled_texel` and their one use each in `distance_from_center_pixel` and `canonical_input`. The exact view center: `view_center_pixel_x` and `_y` (`u32`) instead of upstream's `view_center_x` and `_y`, the last six uniforms, `view_center_fraction_x` and `_y` and the four of `covered_window`, and in the shader `distance_from_center_pixel`, which `image_position_at` now uses, `image_pixel_at`, and in `canonical_input` the bounds test and the tile lookup. The blur panels: `MAX_BLUR_PANELS` is 5 instead of 3, for the context menu and its submenu, with two more unrolled reads in `frost_coverage`. `src/gpu/presentation/tests.rs` checks the uniforms and the panels, `src/gpu/surface/tests.rs` and `src/gpu/view.rs` the rotation and the view center.)
- **Candela-modified upstream files:**
  - GPU & rendering: `src/gpu/display_target/wayland.rs` (only `wake`, its `Drop` and the `wl_callback` that ends the event thread of a closed window, which a poisoned connection cannot panic, and `State::monitor` with `forget_luminances`, which catches a panic in that thread and forgets the brightness after a panic or an error), `src/gpu.rs`, `src/gpu/resampling.rs`, `src/gpu/resampling/convolution.rs`, `src/gpu/surface.rs`, `src/gpu/surface/tests.rs`, `src/gpu/view.rs`
  - Thumbnail strip hooks: `src/ui.rs` (module), `src/ui/theme.rs` (two icons), `src/ui/runtime.rs` (texture upload, visible range), `src/ui/view.rs` (toolbar button, strip and its wider panel, toast offset above the strip, in `ToastPlace` for notices and progress alike). The strip shares the toolbar's panel, so it needs no blur panel of its own.
  - Sidebar and toolbar layout: `src/ui/view.rs` (`show`, `holds_strip`, `sidebar` with `sidebar_max_height`, `height_of` and `redo_pass_if_changed`, the line in `sidebar_footer`, `toolbar_span`, `strip_span` and `bottom_span` without the sidebar, the place of the toast in `draw_toast`, the widths in `toolbar_contents`, and the upstream tests that expected a sidebar of full height under the toolbar or a toolbar that moves for it). The sidebar is as tall as its content and ends above the toolbar where the two would overlap, the toolbar and the strip stay centered in the window, and the toolbar's buttons fit into narrow windows. Tested in `src/ui/strip/tests.rs`.
  - Context menu hooks: `src/ui.rs` (module), `src/ui/view.rs` (`Screen::WithMenu` with its arm in `show`, `Action::Menu`, and `redo_pass_if_resized` visible to the module). `src/ui/runtime.rs` and `src/ui/theme.rs` need none.
  - App & decode integration: `src/app.rs` (all of Candela's state is in upstream's `Viewer`, one per window. `Application` adds `ClosedWindowDeletions` with `closed_window_failures`, `CopyOrder`, `recipient`, `viewer_for_files`, `open_in_windows`, `probe_finder_files` with `probed_files`, and `gpu_instance`, which all windows share), `src/app/decoded_cache.rs`, `src/app/files.rs`, `src/app/folder.rs`, `src/app/info.rs`, `src/app/input.rs`, `src/app/session.rs`, `src/app/session/tests.rs`, `src/app/tests.rs` (with the fork's own `src/app/tests/headless.rs` and `src/app/tests/headless/`), `src/decode.rs`, `src/metadata.rs`
  - Branding, build, legal & CI: `src/lib.rs` (only `#![forbid(unsafe_code)]`), `src/main.rs`, `src/cli.rs`, `src/app_icon.rs`, `src/diagnostics.rs`, `src/error.rs`, `tests/cli.rs`, `Cargo.toml`, `about.toml`, `build.rs`, `README.md`, `COPYRIGHT`, `docs/legal/*`, `.github/workflows/ci.yml`

## Modification notice

In December 2026, Candela contributors modified XL-View to add multi-format
decoding, HDR gain maps, animation playback, Candela artwork and packaging.
These modifications are licensed under GPL-3.0-only.
