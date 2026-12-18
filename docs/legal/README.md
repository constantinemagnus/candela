# Checking licenses and generating notices

Run these commands from the repository root.

## Install the tools

```console
cargo install --locked cargo-deny
cargo install --locked cargo-about@0.9.3 --features="cli"
```

Use the cargo-about version pinned in `.github/workflows/ci.yml`. Other
versions can produce different notices, which fails the CI check.

## Check dependency licenses

```console
cargo deny --locked check licenses sources
```

This checks the locked dependency graph against `deny.toml`. A successful run
ends with:

```text
licenses ok, sources ok
```

If the check rejects a dependency, inspect that exact package version and its
license before changing the policy. Keep `deny.toml` and `about.toml` aligned,
and prefer a package-specific exception over allowing an unusual license for
every dependency.

## Generate the notices

```console
cargo about generate --workspace --all-features --locked --fail \
  --output-file docs/legal/THIRD-PARTY-LICENSES.html docs/legal/about.hbs
perl -pi -e 's/\r$//' docs/legal/THIRD-PARTY-LICENSES.html
```

Some crates supply CRLF license text. The second command normalizes line
endings to LF, matching the CI comparison.

Review and commit the updated `docs/legal/THIRD-PARTY-LICENSES.html`. Run this
command after changing `Cargo.toml` or `Cargo.lock`. The CI checks that the
committed file is current.

Generate the notices with all features so the optional HEIC bindings appear
even on hosts that only build the default viewer. Check the generated entries
for dav1d, dav1d-sys, the JXR crates and libheif-sys.

Cargo tools inspect Rust packages. Keep the native dav1d and x86inc notices,
the system libheif attribution, and the bundled font and icon licenses in
`about.hbs`. Review them when upgrading those components.
