//! Candela as a Zenith component (`wasm32-wasip3`, world `desktop-with-workers`).
//!
//! A thin shell over [`xl_view::zenith_viewer`]: the UI instance owns the
//! egui HUD and the GPU [`ImageRenderer`](xl_view::zenith_viewer::ImageRenderer);
//! decoding runs in Zenith worker instances ([`worker::CandelaWorker`]).
//!
//! # Option-A, zero-UI-copy pipeline (`--restrict-host-fs` safe)
//!
//! ```text
//! file-opened / file-picked / open-child(parent-dir, sibling)
//!   -> read-descriptor-to-blob            (host reads the file into a blob)
//!   -> worker::spawn("decode:<dim>:<budget>", file_blob)   (handle moves, bytes stay host-side)
//!   -> worker: read-range 64 KiB chunks -> decode_bytes_to_stream -> blob-writer
//!   -> worker-done(blob)
//!   -> UI reads only the 8-byte trailer + metadata footer
//!   -> write-texture-from-blob            (host copies pixels into the GPU texture)
//! ```
//!
//! Neither the compressed file bytes nor the decoded pixels ever enter the UI
//! instance's linear memory. Every host request returns an id immediately and
//! completes as an `InputEvent` in a later `update`; no export ever blocks on
//! an async WIT call. Files are reached only through descriptors the host
//! handed us (`opened-file`, `list-dir`, `open-child`), never host paths.
//!
//! # Neighbour prefetch and GPU cache
//!
//! Once the selection is on screen and nothing is in flight, the same
//! pipeline prefetches `index + 1`, then `index - 1` (one read, one worker at
//! a time) into standalone textures (`ImageRenderer::prepare_image_with`)
//! held by a bounded `cache::NeighbourCache`: at most 3 GPU textures
//! (prev, current, next) within a VRAM budget. Stepping onto a cached
//! neighbour swaps it in (`install_prepared`) without decoding; foreground
//! work always preempts or promotes prefetch work. Background fills never
//! redraw.
//!
//! Guest args (after `--` on the zenith-host command line):
//!   --bench-frames N          animate pan/zoom for N draws, print a `BENCH frames` line
//!   --bench-scrub N           step Next/Prev N times (one per frame) through the opened
//!                             file's folder, print a `BENCH scrub` line
//!   --bench-prefetch-scrub N  step Next N times (ping-pong at the ends), each once
//!                             neighbour prefetch settled; print a `BENCH prefetch-scrub`
//!                             line with cache hits and perceived latency
//!   --no-prefetch             disable neighbour prefetch (A/B baseline)
//!   --auto-wait               settle to `wait` once the initial open / bench is done

#![forbid(unsafe_code)]
#![warn(clippy::unwrap_used, clippy::expect_used)]

#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
compile_error!(
    "candela-zenith must be built with +simd128 (cd into crates/candela-zenith before running cargo build)"
);

mod app;
mod bench;
mod cache;
mod folder;
mod hud;
mod keys;
mod worker;

zenith_sdk::export_app_with_workers!(app::CandelaApp, worker::CandelaWorker);

/// Log prefix of every line this component prints.
pub(crate) const LOG_PREFIX: &str = "[candela-zenith]";

pub(crate) fn log(kind: &str, name: &str, detail: &str) {
    println!("{LOG_PREFIX} {kind} {name}: {detail}");
}

pub(crate) fn ms(d: std::time::Duration) -> f32 {
    d.as_secs_f32() * 1e3
}

/// This instance's linear memory, in MiB (UI and worker instances each have their own).
pub(crate) fn guest_mem_mib() -> f64 {
    #[cfg(target_arch = "wasm32")]
    let bytes = core::arch::wasm32::memory_size(0) as f64 * 65536.0;
    #[cfg(not(target_arch = "wasm32"))]
    let bytes = 0.0;
    bytes / (1024.0 * 1024.0)
}
