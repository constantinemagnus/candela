# candela-zenith

The [Zenith](https://github.com/constantinemagnus/zenith) (`wasm32-wasip3` + WebGPU) port of Candela. It reuses the pure-Rust decoders from the parent `xl-view` crate inside sandboxed Zenith worker threads with scoped host-filesystem access and a zero-UI-copy blob upload pipeline.

**Status:** this is a frozen port of Candela `0.2.0` targeting Zenith `v0.1.0-alpha`. The Zenith guest crates are fetched from that git tag.

**Current limits:** SDR output only, single-threaded decode per worker, no AVIF/HEIC, and no animation playback.

## Prerequisites

- Rust toolchain with the `wasm32-wasip3` target:
  ```bash
  rustup target add wasm32-wasip3
  ```
- Zenith `v0.1.0-alpha` binaries on your `PATH`, needed only to pack, install or run the component (not to build it).

## Build and Run

Run all commands below from `crates/candela-zenith/`:

```bash
# 1. Build the Wasm guest component (SIMD128 is required)
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-wasip3

# 2. AOT-compile to a native .cwasm image
zenith-compile \
  target/wasm32-wasip3/release/candela_zenith.wasm \
  -o target/candela.cwasm

# 3. Launch in zenith-host (pass one or more image paths after `--`)
zenith-host \
  target/candela.cwasm \
  --worker-hard-cap-mib 384 \
  -- /path/to/image.jxl
```

## Packing & Installing as a `.zenith` Bundle

To install Candela as a `.zenith` bundle instead of running the `.cwasm` directly, pack it with [`manifest.toml`](manifest.toml). Keep the secret key (`publisher.zkey`) outside this repository:

```bash
# 1. Create a signing key pair (once)
mkdir -p -m 700 ~/.config/zenith/keys
zenith keygen \
  --secret ~/.config/zenith/keys/publisher.zkey \
  --pub ~/.config/zenith/keys/publisher.zpub

# 2. Pack and sign (the signature is stored in the bundle as `app.zsig`)
zenith pack . \
  --wasm target/wasm32-wasip3/release/candela_zenith.wasm \
  -o target/candela.zenith \
  --sign-key ~/.config/zenith/keys/publisher.zkey \
  --pub-key ~/.config/zenith/keys/publisher.zpub

# 3. Install and run
zenith install target/candela.zenith \
  --pubkey ~/.config/zenith/keys/publisher.zpub
zenith run io.github.constantinemagnus.candela.zenith -- /path/to/image.jxl
# or, with ~/.local/bin on your PATH:
candela-zenith /path/to/image.jxl
```

For a local unsigned build, leave out the key flags and install with `--unsigned`. Keep `version` in `manifest.toml` in step with `Cargo.toml`.
