# candela-zenith

The [Zenith](https://github.com/constantinemagnus/zenith) (`wasm32-wasip3` + WebGPU) port of Candela. It reuses the pure-Rust decoders from the parent `xl-view` crate inside sandboxed Zenith worker threads with scoped host-filesystem access and a zero-UI-copy blob upload pipeline.

**Current limits:** SDR output only, single-threaded decode per worker, no AVIF/HEIC, and no animation playback.

## Prerequisites

- Rust toolchain with the `wasm32-wasip3` target:
  ```bash
  rustup target add wasm32-wasip3
  ```
- The `zenith` repository cloned as a sibling directory next to `candela` (so `../zenith` sits alongside `candela`, matching the `../../../zenith/guest/...` paths in `Cargo.toml`), with its release binaries already built:
  ```bash
  cd ../zenith
  ./scripts/build-release.sh
  ```

## Build and Run

Run all commands below from `crates/candela-zenith/`:

```bash
# 1. Build the Wasm guest component (SIMD128 is required)
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-wasip3

# 2. AOT-compile to a native .cwasm image
../../../zenith/target/release/zenith-compile \
  target/wasm32-wasip3/release/candela_zenith.wasm \
  -o target/candela.cwasm

# 3. Launch in zenith-host (pass one or more image paths after `--`)
../../../zenith/target/release/zenith-host \
  target/candela.cwasm \
  --worker-hard-cap-mib 384 \
  -- /path/to/image.jxl
```

## Packing & Installing as a `.zenith` Bundle

To package and install Candela as a `.zenith` bundle instead of running the `.cwasm` directly, use `zenith pack` (with a `zenith.toml` manifest and `--wasm target/wasm32-wasip3/release/candela_zenith.wasm`) followed by `zenith install <bundle.zenith>` (pass `--unsigned` for local unsigned builds, or sign with `zenith keygen`).
