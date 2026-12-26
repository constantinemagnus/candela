# Candela Invariants

What must stay true across changes, and what checks it. The upstream boundary is in [FORK.md](../FORK.md). Details belong next to the code, as `INVARIANT:` comments backed by a test.

## Untrusted media

- Every file is hostile. Malformed input gives a `DecodeError`, never a panic, a hang or an unbounded allocation.
- `DecodeLimits` bounds file reads, decoded storage and scratch. Sizes from a file use checked arithmetic and `try_reserve`. ISOBMFF tables are also charged to one `MetaBudget` per container.
- What several threads allocate at the same time counts once per thread. A decoder that has no such bound reads the file with one thread (`strips_with_uncounted_allocations_are_read_as_a_whole`). Buffers kept for the next job count as well (`kept_row_batches_stay_within_their_limit`).
- The limits bound what Candela allocates, not a codec's own memory or the whole process.
- Magic bytes choose the decoder. The extension is only a fallback.
- SVGs load nothing from outside: no file, URL or `data:` image.
- The `xl-view` package forbids `unsafe`. Only the two crates in `crates/` may opt in, one site at a time.

## Color and GPU

- Every decoder ends in the same `DecodedImage`: linear BT.2020, premultiplied RGBA16F (RGB16F when opaque), plus a premultiplied coarse preview. Working `1.0` is `HDR_REFERENCE_WHITE_NITS` (203).
- `decoders/pipeline.rs` converts still images in batches, with the same bits as its scalar functions (`bands_match_the_scalar_functions_bit_for_bit`). Sums of the coarse preview add pixels in output order, because float sums depend on it. A CMS gets them in output order. How they are sliced makes no difference (`cms_results_do_not_depend_on_the_slices`), so previews may slice them differently. Its lookup tables hold results of the scalar functions, and fit into the scratch memory that the checks before decoding count (`conversion_buffers_fit_the_memory_estimate`). 8-bit images with an ICC matrix profile add up three tables instead of calling the CMS, but only where it does not fuse multiplications and additions, as it does on ARM, only when every curve starts at 0, and only when a sample of colors gives its exact bits (`channel_tables_match_the_cms_bit_for_bit`).
- `OutputTransform` in `src/color.rs` is the CPU reference for the WGSL shaders. Change both together. The offscreen GPU tests compare them.
- A gain map file shows its SDR rendition until the surface is HDR. A surface change swaps the rendition in place and keeps the view. Thumbnails always use `Rendition::Sdr`.
- `MAX_BLUR_PANELS = 3`, in Rust and WGSL: sidebar, toolbar and toast. The shader drops any more, so new UI shares a panel, as the strip shares the toolbar's.

## Decoding, caches and thumbnails

- One coordinator thread decodes images, and demand goes before prefetch. Selection and prefetch generations reject stale results, so a canceled open never replaces the shown image.
- Codec calls on the decode coordinator, thumbnail worker, and animation worker run inside `catch_unwind` so a panicking codec fails only its own image or animation (`a_panicking_decode_fails_only_its_own_image`, `a_panicking_decode_fails_only_its_own_thumbnail`, `a_panicking_codec_fails_only_its_own_animation`).
- `ImageKey` and `ImageFile` include size and modification time. An overwritten file is a new image.
- Opening an image from the shown folder, also with a click in the strip, passes a `FolderDirection`. Without one, `commit_install` treats it as a new folder and clears `decoded_cache`.
- All frames an animation keeps in memory share one 64 MiB budget (`RING_MAX_BYTES`). A larger frame stops playback instead of exceeding it.
- The thumbnail worker pauses while an image is opened or preloaded, but still converts images that are already decoded. `set_requests` replaces its queue with every missing thumbnail in view, so scrolling, resizing and pausing strand none.
- Thumbnails are limited to 512 MiB per decode, 128 textures, and 3 decoded images waiting for conversion.
- `decode_file_preview` gives exactly the coarse preview and peak of a full SDR decode, without the canonical image. Only previews of JPEGs and SVGs may have fewer pixels, but at least 4 per thumbnail pixel in each direction if the full decode has them. The memory check of a JPEG still counts the full size, and a pattern that would vanish keeps an SVG at its full size. A preview is always allowed where the whole image is. Beyond that, a decoder that takes a `DecodeTarget` must charge every buffer its codec holds, because no canonical storage in the check covers them.
- Shutdown never waits for a running decode or thumbnail.

## UI and the fork boundary

- Files listed as frozen in `FORK.md` change only at their listed hooks. Fork UI goes in `src/ui/strip.rs`, and its tests in `src/ui/strip/tests.rs`.
- The strip and the toolbar are one panel. They fade together after `CHROME_IDLE` (2 s) in `ToolbarMode::Auto` and stay when pinned.
- Panels never overlap in windows at least 800 points wide. In narrower ones, the toolbar and the toast lie in front of the open sidebar.
- The button row is centered in its panel. The active tile stays in view when the window is resized.
- `G` always leads to a visible strip when the toolbar is hidden. Clicking the shown tile cancels a pending open.
- `Application::show_ui` is the UI pass without a window or GPU. `src/app/tests/headless.rs` drives it with winit events.

## Formats and MIME types

A format change updates all of these in one commit:

- `SUPPORTED_EXTENSIONS` (both `heic` variants), `ImageFormat`, `probe_magic` and `detect_extension` in `src/decode/decoders/mod.rs`
- `.desktop` and `.metainfo.xml` of `io.github.constantinemagnus.candela`, including the format count
- `packaging/linux/install-default-metadata.sh`, which removes HEIC for default builds, and `tests/packaging_metadata.rs`
- `Packager.candela.toml` for Linux, macOS and Windows, verified by `tests/packaging.rs`
- The format table in `FORK.md`

## Releases and licenses

- The Windows executable links `dav1d` and the C runtime statically. `packaging/windows/check-candela-imports.ps1` rejects a `dav1d`, `vcruntime` or `msvcp` DLL import, in CI and in the package build.
- Every dependency passes `cargo deny --locked check licenses sources`.
- A dependency, feature or license change regenerates `docs/legal/THIRD-PARTY-LICENSES.html` with `cargo about` in the same commit. CI fails when it differs. The command is in [docs/legal/README.md](legal/README.md).

## Verification baseline

```console
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --all-targets --locked
```

Add `--all-features` with `libheif` 1.23 or newer. For changes in `src/gpu/`, also run the tests with `-- --include-ignored --test-threads=1` on a machine with a GPU.
