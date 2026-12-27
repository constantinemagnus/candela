# Candela Invariants

What must stay true across changes, and what checks it. The upstream boundary is in [FORK.md](../FORK.md). Details belong next to the code, as `INVARIANT:` comments backed by a test.

## Untrusted media

- Every file is hostile. Malformed input gives a `DecodeError`, never a panic, a hang or an unbounded allocation.
- `DecodeLimits` bounds file reads, decoded storage and scratch. Sizes from a file use checked arithmetic and `try_reserve`. ISOBMFF tables are also charged to one `MetaBudget` per container.
- What several threads allocate at the same time counts once per thread. A single thread counts as well, because its buffers can be larger than a small frame (`frame_workers_fit_the_remaining_memory`, `a_turned_apng_counts_the_pixels_gathered_beside_its_transfer_table`). A decoder that has no such bound reads the file with one thread (`strips_with_uncounted_allocations_are_read_as_a_whole`). Buffers kept for the next job count as well (`kept_row_batches_stay_within_their_limit`).
- The limits bound what Candela allocates, not a codec's own memory or the whole process. `tests/memory_budget.rs` measures the heap of each format under the smallest ceiling that it accepts, and compares it with that ceiling and with the buffers it names, up to less than one byte per pixel. A decoder that needs another buffer names it there. Files of unusual shape are measured under larger ceilings as well, because the number of threads depends on the ceiling (`assert_ceilings_hold`).
- Magic bytes choose the decoder. The extension is only a fallback.
- SVGs load nothing from outside: no file, URL or `data:` image.
- `src/lib.rs` and `src/main.rs` forbid `unsafe`, so no code that ships from the `xl-view` package has any. The package itself only denies it, because `tests/memory_budget.rs` needs it for its counting allocator and nothing else. Apart from that, only the two crates in `crates/` may opt in, one site at a time.

## Color and GPU

- Every decoder ends in the same `DecodedImage`: linear BT.2020, premultiplied RGBA16F (RGB16F when opaque), plus a premultiplied coarse preview. Working `1.0` is `HDR_REFERENCE_WHITE_NITS` (203).
- `decoders/pipeline.rs` converts still images in batches, with the same bits as its scalar functions (`bands_match_the_scalar_functions_bit_for_bit`). Sums of the coarse preview add pixels in output order, because float sums depend on it. A CMS gets them in output order. How they are sliced makes no difference (`cms_results_do_not_depend_on_the_slices`), so previews may slice them differently. Its lookup tables hold results of the scalar functions, and fit into the scratch memory that the checks before decoding count (`conversion_buffers_fit_the_memory_estimate`). 8-bit images with an ICC matrix profile add up three tables instead of calling the CMS, but only where it does not fuse multiplications and additions, as it does on ARM, only when every curve starts at 0, and only when a sample of colors gives its exact bits (`channel_tables_match_the_cms_bit_for_bit`).
- Outside JPEG XL, an ICC profile whose `cicp` tag declares PQ or HLG decodes exactly like that CICP tuple, with the light levels of the file. `ColorSpec::from_icc` replaces it before anything looks at the range, the gain map or the profile's LUTs, which tone map to SDR (`hdr_icc_pngs_match_their_cicp_twins`, `gain_maps_apply_to_hdr_icc_bases`). A PQ or HLG tag that is unusable, also because of its range flag, is an error, not a fallback to the LUTs. So is any `cicp` tag that is there twice, cut short, of another type, or outside of the profile's declared size, because nothing tells whether it is an SDR one. An SDR profile with a readable tag is left to the CMS whatever the tag's other values are, and one without the tag whatever size it declares (`unusable_hdr_icc_profiles_are_errors`). For the alternate image of a gain map, it only skips the gain map (`gain_maps_apply_in_the_primaries_of_an_hdr_icc_alternate`). In AVIF and HEIC, the range comes from the coded picture and not from the tag.
- A profile that is not such an HDR one and describes another number of color channels than the image has (1 for gray, 3 for RGB, 4 for CMYK) is ignored, as in upstream's `src/decode/pipeline.rs`. The image then counts as one without a profile, which each format defines: the other chunks of a PNG, the CICP values of AVIF and HEIC, linear light for float TIFFs, and sRGB otherwise (`icc_profiles_for_other_channels_are_ignored`, `files_with_an_icc_profile_for_other_channels_open_like_without_it`).
- Finite colors beyond the range of f16 are clamped to it, in the pixels and in the coarse preview. Infinity and NaN are `DecodeError::NonFiniteOutput`, unless a format of linear floats replaces them first (`colors_beyond_f16_are_clamped_in_pixels_and_preview`).
- `OutputTransform` in `src/color.rs` is the CPU reference for the WGSL shaders. Change both together. The offscreen GPU tests compare them.
- A gain map file shows its SDR rendition until the surface is HDR. A surface change swaps the rendition in place and keeps the view. Thumbnails always use `Rendition::Sdr`.
- Rotation is part of the view only: `ViewTransform` holds one of four quarter turns, and neither the file nor decoded pixels, tiles or resampled viewports are turned. Image positions, the resampled texture and its memory reservation keep the image's own orientation. `Rotation::window_to_image` in `src/gpu/view.rs` and its copy in `presentation.wgsl` convert from the window. Change both together (`rotated_images_show_every_pixel_in_its_place`, `rotated_images_are_filtered_like_upright_ones`, `a_rotated_viewport_fits_its_own_reservation`).
- Which image pixel is shown never depends on an `f32` position in the image, because an `f32` holds no pixel center above 2^23. `split_center` in `src/gpu/surface.rs` splits the center of the view into the whole pixel (`u32`) and the rest, and `presentation.wgsl` finds the pixel and its tile with integers, exactly for sides of up to `u32::MAX - 8` pixels, where the tile reader ends (`one_to_one_is_exact_in_images_longer_than_f32_can_count`, `long_images_are_magnified_like_short_ones`). Only the coarse preview and the blur use the `f32` position. Only 1:1 is exact: at other zoom levels, a position is rounded, and one on the border of two tiles may use either of them.
- `ViewTransform::covered_window` decides in `f64` which window pixels show tiles or the coarse preview, so that no rounding in the shader adds or drops a row or a column. A pixel centered exactly on the left or the top edge of the image is inside, one on the right or the bottom edge is not, also after a rotation (`only_window_pixels_inside_the_image_are_covered`, `a_rounded_distance_never_adds_a_row_or_a_column`). Inside, the shader limits its pixel to the image (`rounding_at_the_edges_keeps_the_edge_pixels`). The allowance for rounding is below 10^-10 window pixels in ordinary windows. An edge that close to the center of a pixel may count as on it. A resampled viewport decides about its own edge, without that allowance, so exactly there it can differ by one row or column.
- The rotation stays while the same file is shown, also after a reload, a rendition swap or an animation frame of another size (`only_the_shown_file_keeps_its_rotation`, `a_replacement_takes_over_what_is_kept_of_the_view`, `animation_frames_keep_the_rotation`). `R`, any other image, a pasted image and the welcome screen end it.
- `MAX_BLUR_PANELS = 5`, in Rust and WGSL: sidebar, toolbar, toast, context menu and its submenu (`the_menu_and_a_submenu_are_frosted_beside_all_other_panels`). The shader reads each with an index of its own and drops any more (`the_shader_reads_every_blur_panel`), so new UI shares a panel, as the strip shares the toolbar's. Where panels overlap, the larger coverage counts (`five_panels_are_blurred_at_once_and_overlaps_count_once`).

## Decoding, caches and thumbnails

- One coordinator thread decodes images, and demand goes before prefetch. Selection and prefetch generations reject stale results, so a canceled open never replaces the shown image.
- Codec calls on the decode coordinator, thumbnail worker, and animation worker run inside `catch_unwind` so a panicking codec fails only its own image or animation (`a_panicking_decode_fails_only_its_own_image`, `a_panicking_decode_fails_only_its_own_thumbnail`, `a_panicking_codec_fails_only_its_own_animation`).
- The successor of a deleted image is looked up again if it was gone when it was opened. If the folder still lists it, the search ends and the image closes (`a_listed_successor_that_is_never_there_closes_the_deleted_image`).
- `ImageKey` and `ImageFile` include size and modification time. An overwritten file is a new image.
- Two paths can name the same file, such as `C:\a.png` and `\\?\C:\a.png`, or one through a symbolic link. An open whose decode was outdated by a reload or a deletion is decoded again with the current selection generation, so that it always ends (`a_file_deleted_by_another_path_while_it_opens_is_not_decoded_forever`).
- Opening an image from the shown folder, also with a click in the strip, passes a `FolderDirection`. Without one, `commit_install` treats it as a new folder and clears `decoded_cache`.
- Navigation, preloading, the strip and the position in the toolbar go through the same `FolderScope` of the session: the whole folder by name, or two or more images that were passed on the command line from one folder, in their order and without duplicates. Images from different folders are never mixed. The first one then opens with its folder (`several_arguments_from_one_folder_are_browsed_on_their_own`, `arguments_from_different_folders_open_the_first_image_with_its_folder`).
- A selection lasts until another image, or the same one again, is opened from outside of it and shown, or an image is pasted. A reload and a deletion stay in it, also when nothing else is left of it (`a_selection_ends_only_when_another_image_is_shown`, `reloading_keeps_the_selection_and_updates_its_files`, `deleting_stays_in_the_selection_until_it_is_empty`).
- All frames an animation keeps in memory share one 64 MiB budget (`RING_MAX_BYTES`). A larger frame stops playback instead of exceeding it. Only a copy to the clipboard may hold one of them longer.
- The thumbnail worker pauses while an image is opened or preloaded, but still converts images that are already decoded. `set_requests` replaces its queue with every missing thumbnail in view, so scrolling, resizing and pausing strand none.
- Thumbnails are limited to 512 MiB per decode, 128 textures, and 3 decoded images waiting for conversion.
- `decode_file_preview` gives exactly the coarse preview and peak of a full SDR decode, without the canonical image. Only previews of JPEGs and SVGs may have fewer pixels, but at least 4 per thumbnail pixel in each direction if the full decode has them. The memory check of a JPEG still counts the full size, and a pattern that would vanish keeps an SVG at its full size. A preview is always allowed where the whole image is. Beyond that, a decoder that takes a `DecodeTarget` must charge every buffer its codec holds, because no canonical storage in the check covers them.
- Shutdown never waits for a running decode or thumbnail.

## Clipboard and pasted images

- Files are read, PNGs encoded and pasted images decoded off the UI thread, by a `BackgroundTask` for copying and one for pasting. Each runs one job at a time and keeps only the latest one waiting (`only_the_latest_work_runs_and_delivers`). A result that comes too late is dropped (`a_copy_that_is_ready_too_late_is_dropped`, `whatever_the_user_opens_later_replaces_a_paste`).
- A paste tries the files on the clipboard one after the other and then the image there. The reason why the files failed shows only if the image fails too (`a_picture_is_pasted_if_the_files_fail_to_open`). All of these steps, also the search for an image among the files, belong to the paste and are canceled with it, as is a file that is being opened (`a_search_among_pasted_files_ends_with_its_paste`, `a_pasted_file_that_opens_too_late_is_not_shown`).
- A copied or pasted image has at most 256 MiB encoded (`pasted_data_is_read_only_up_to_its_limit`). Of a list of files, only the first 1 MiB and 1,024 entries are read (`an_endless_list_of_files_is_read_only_up_to_its_limit`, `a_long_list_of_files_is_cut_after_a_whole_entry`).
- These limits do not cover what winit 0.31.0-beta.5 holds itself. On Wayland, it collects everything the other program sends before it reports the data. On Windows, it reads every format it knows, and on Windows and macOS it makes the whole list of files. Its `try_read` copies the data once on all systems. In the other direction, `SendData` takes an owned `Vec<u8>`, so each program that reads a copied PNG gets a copy of its own, which on Wayland lives until that program has read it (`each_request_for_a_copied_png_makes_one_exact_copy`).
- Encoding holds one band and three rows besides the PNG, all of bounded size (`an_image_that_is_too_large_is_not_copied`).
- A copy shows what an SDR display shows, without exposure. The file itself is copied only if it is a still sRGB PNG without a color profile, HDR signaling, EXIF or a wrong checksum, and unchanged since it was decoded. Its `sRGB` chunk counts only if `png` accepts it (`only_plain_srgb_files_are_copied_as_they_are`, `a_file_is_encoded_again_if_the_decoder_ignored_its_srgb_chunk`).
- While the HDR image of a gain map file is shown, a copy decodes the file again for its SDR image, within the application's `DecodeLimits` and only if the file is still the one that is shown. If that fails, for example because the file is gone, the HDR pixels in memory are tone mapped instead (`a_gain_map_file_is_copied_as_its_sdr_image`, `a_gain_map_image_shown_in_hdr_is_copied_in_sdr`).
- On Wayland, an image is requested by the type that was offered, because a hint also matches types without a name (`a_png_is_requested_by_its_own_type`).
- A pasted image has no path and no key, so whatever needs its file or folder does nothing (`a_pasted_image_has_no_file_and_no_folder`). It keeps the rendition it was decoded for, because its encoded bytes are not kept. A copy of one that is shown in HDR is therefore tone mapped, not its SDR image.
- `has_incoming_files` includes a paste until its image is shown, so nothing is deleted meanwhile (`nothing_is_deleted_while_an_image_is_being_pasted`).

## UI and the fork boundary

- Files listed as frozen in `FORK.md` change only at their listed hooks. Fork UI goes in `src/ui/strip.rs` and `src/ui/context_menu.rs`, each with its tests in a `tests.rs` of its own.
- The strip and the toolbar are one panel. They fade together after `CHROME_IDLE` (2 s) in `ToolbarMode::Auto` and stay when pinned.
- The sidebar, the toolbar and the toast never overlap in windows at least 800 points wide. In narrower ones, the toolbar and the toast lie in front of the open sidebar. The context menu lies in front of everything. Where it covers another panel it is opaque, because the shader blurs only the image. While that panel fades, the menu fades between frosted and opaque with it. On the welcome screen it is always opaque (`the_menu_is_opaque_over_other_ui`).
- The button row is centered in its panel. The active tile stays in view when the window is resized.
- `G` always leads to a visible strip when the toolbar is hidden. Clicking the shown tile cancels a pending open.
- The application opens and closes the context menu, because presses on the canvas never reach egui. A press outside only closes it, except that the secondary button opens it again elsewhere on the canvas (`a_dismissing_click_does_nothing_else`). Escape closes it before it leaves fullscreen (`escape_closes_the_menu_before_it_leaves_fullscreen`). It also closes when the window loses focus or changes size, when the view scrolls or zooms, with any shortcut, and when another image is shown (`whatever_changes_the_view_or_the_window_closes_the_menu`).
- An item of the context menu runs the `KeyboardAction` of its shortcut, with the same guards (`every_item_does_what_its_shortcut_says`). It runs only if the button went down and up on that item, however many events arrive before a UI pass (`a_click_counts_only_for_the_row_under_it`). A submenu that covers a part of the menu hides it from clicks and from the pointer, also where it has no item (`a_submenu_lets_no_click_through_to_the_menu_behind_it`, `a_submenu_lets_no_hover_through_to_the_menu_behind_it`). It is queued for the event loop, which the clipboard needs, and wakes it (`a_clicked_item_wakes_the_event_loop`). It acts on the image that was shown when it was clicked, or not at all (`a_clicked_item_never_acts_on_another_image`).
- A closed context menu costs nothing, and an open one asks for passes only while the pointer moves towards its submenu (`an_open_menu_repaints_only_after_input`).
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
