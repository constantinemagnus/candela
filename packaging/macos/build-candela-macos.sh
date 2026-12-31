#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
config="$root/packaging/macos/Packager.candela.toml"
target=aarch64-apple-darwin
work=$(mktemp -d)
mount="$work/mount"
mounted=false
cleanup() {
    if [[ "$mounted" == true ]]; then
        hdiutil detach "$mount" >/dev/null || return
    fi
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

fail() {
    echo "$*" >&2
    exit 1
}

[[ $(uname -m) == arm64 ]] || fail "Run on Apple silicon"
mkdir "$work/package" "$mount"

# Keep Homebrew's dylib out of the linker search path. The shared builder
# verifies the dav1d 1.6.0 commit and installs only the static library.
prefix="$work/dav1d"
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig"
export PKG_CONFIG_LIBDIR="$PKG_CONFIG_PATH"
export SYSTEM_DEPS_DAV1D_LINK=static
export MACOSX_DEPLOYMENT_TARGET=11.0
packaging/linux/appimage/build-dav1d.sh "$prefix"
pkg-config --exact-version=1.6.0 dav1d
[[ $(pkg-config --variable=libdir dav1d) -ef "$prefix/lib" && -s "$prefix/lib/libdav1d.a" ]] \
    || fail "Expected isolated static dav1d"
if compgen -G "$prefix/lib/libdav1d*.dylib" >/dev/null; then
    fail "Found shared dav1d in static prefix"
fi

export CARGO_TARGET_DIR="$root/target"
cargo build --locked --release --target "$target" --bin candela
binary="$CARGO_TARGET_DIR/$target/release/candela"
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' "$config")
[[ -n "$version" && $("$binary" --version) == "candela $version" ]] || fail "Version mismatch"
install -m 0755 "$binary" "$work/package/candela"
# The signing hook in Packager.candela.toml reads APP_BUNDLE.
CI=true APP_BUNDLE="$work/package/Candela.app" cargo packager --config "$config" --out-dir "$work/package" --target "$target"

set -- "$work/package"/*.dmg
[[ $# == 1 && -s "$1" ]] || fail "Expected one DMG"
dmg=$1
hdiutil verify "$dmg" >/dev/null
hdiutil attach -readonly -nobrowse -mountpoint "$mount" "$dmg" >/dev/null
mounted=true
app_bundle="$mount/Candela.app"
contents="$app_bundle/Contents"
plist="$contents/Info.plist"
resources="$contents/Resources"
binary="$contents/MacOS/candela"

# An invalid signature would make macOS report the downloaded app as damaged.
codesign --verify --strict "$app_bundle"

check_key() {
    [[ $(plutil -extract "$1" raw "$plist") == "$2" ]] || fail "Unexpected $1 in Info.plist"
}
check_key CFBundleIdentifier io.github.constantinemagnus.candela
check_key CFBundleExecutable candela
check_key CFBundleShortVersionString "$version"
check_key CFBundlePackageType APPL
plutil -convert xml1 -o "$work/info.xml" "$plist"
if grep -Eiq 'heic|heif' "$work/info.xml"; then
    fail "Unexpected HEIC/HEIF association"
fi
plutil -extract CFBundleDocumentTypes xml1 -o "$work/types.xml" "$plist"
for extension in jxl jpg jpeg png webp gif avif avis tif tiff qoi exr hdr jxr wdp bmp ico svg svgz ppm pgm pbm pam pfm; do
    grep -Fq "<string>$extension</string>" "$work/types.xml" || fail "Missing .$extension association"
done
icon=$(plutil -extract CFBundleIconFile raw "$plist")
cmp assets/icons/candela.icns "$resources/$icon"
for source in LICENSE COPYRIGHT docs/legal/THIRD-PARTY-LICENSES.html; do
    cmp "$source" "$resources/licenses/${source##*/}"
done

[[ $(lipo -archs "$binary") == arm64 ]] || fail "Expected arm64 binary"
otool -L "$binary" > "$work/imports"
cat "$work/imports"
awk '
    NR == 1 { next }
    /libdav1d/ || $1 !~ /^\/(System\/Library|usr\/lib)\// { bad = 1 }
    END { exit (NR < 2 || bad) }
' "$work/imports" || fail "Found a non-system dependency or dynamic dav1d"
[[ $("$binary" --version) == "candela $version" ]] || fail "Packaged version mismatch"
hdiutil detach "$mount" >/dev/null
mounted=false

mkdir -p target/macos
artifact="target/macos/candela-v${version}-macos-aarch64.dmg"
install -m 0644 "$dmg" "$artifact"
printf 'Built and audited %s\n' "$artifact"
