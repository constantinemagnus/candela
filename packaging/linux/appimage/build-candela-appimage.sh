#!/bin/sh
set -eu

# Use the fixed paths provided by the builder image.
APPLICATION_ID=io.github.constantinemagnus.candela
OUTPUT_DIR=/work/target/appimage
UPDATE_INFORMATION='gh-releases-zsync|constantinemagnus|candela|latest|candela-*-linux-x86_64.AppImage.zsync'
release_dir=${CARGO_TARGET_DIR:?CARGO_TARGET_DIR must be set by the builder image}/release

# Create an isolated workspace for packaging and inspection.
# Keep the staged config two levels below the repository root for its
# relative icon and license paths. Never edit the source metadata.
cd /work
mkdir -p target
staging_root=$(mktemp -d /work/target/candela.XXXXXXXX)
trap 'rm -rf "$staging_root"' EXIT HUP INT TERM
package_dir="$staging_root/package"
audit_dir="$staging_root/audit"
mkdir -p "$package_dir" "$audit_dir" "$staging_root/appimage"
PACKAGER_CONFIG="$staging_root/Packager.candela.toml"
cp packaging/linux/Packager.candela.toml "$PACKAGER_CONFIG"
# Unlike upstream's, this AppImage has the AppRun of AppImageKit, whose license must be in it.
cp packaging/linux/appimage/AppImage-RUNTIME-LICENSE.candela.txt \
    "$staging_root/appimage/AppImage-RUNTIME-LICENSE.txt"
packaging/linux/install-default-metadata.sh "$staging_root" "$staging_root"

# Compile the release binary into the mounted target directory.
pkg-config --atleast-version=1.3.0 dav1d
cargo build --release --locked --bin candela

# Stage the binary and desktop-ID alias where cargo-packager expects them.
install -m 0755 \
    "$release_dir/candela" \
    "$package_dir/candela"
ln -f \
    "$package_dir/candela" \
    "$package_dir/$APPLICATION_ID.bin"

# Package the binaries and metadata as an AppImage.
APPIMAGE_EXTRACT_AND_RUN=1 LDAI_UPDATE_INFORMATION="$UPDATE_INFORMATION" cargo packager \
    --config "$PACKAGER_CONFIG" \
    --out-dir "$package_dir"

# Select the single AppImage produced by cargo-packager.
set -- "$package_dir"/*.AppImage
if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
    echo "cargo-packager did not produce exactly one AppImage" >&2
    exit 1
fi
appimage=$1

# Extract the finished package and validate its important integration points.
(
    cd "$audit_dir"
    "$appimage" --appimage-extract >/dev/null
)

# Locate the packaged files used by the audit.
appdir="$audit_dir/squashfs-root"
binary="$appdir/usr/bin/candela"
desktop="$appdir/usr/share/applications/$APPLICATION_ID.desktop"
metainfo="$appdir/usr/share/metainfo/$APPLICATION_ID.metainfo.xml"
license_dir="$appdir/usr/share/licenses/candela"

# AppRun must also be executable by non-owners, such as in Firejail mounts.
test "$(stat -c '%a' "$appdir/AppRun")" = 755 \
    || { echo "AppRun must have mode 0755 so non-owners can execute it" >&2; exit 1; }

# Updaters find new releases through the embedded update information.
test "$("$appimage" --appimage-updateinformation)" = "$UPDATE_INFORMATION" \
    || { echo "AppImage update information is missing or wrong" >&2; exit 1; }

# Check AppImage integration files and license payloads.
test -e "$appdir/$APPLICATION_ID.desktop"
test -f "$appdir/.DirIcon"
test -f "$appdir/usr/share/icons/hicolor/512x512/apps/$APPLICATION_ID.png"
test -f "$appdir/usr/share/icons/hicolor/scalable/apps/$APPLICATION_ID.svg"
test -s "$license_dir/COPYRIGHT"
test -s "$license_dir/LICENSE"
test -s "$license_dir/THIRD-PARTY-LICENSES.html"
test -s "$license_dir/AppImage-RUNTIME-LICENSE.txt"

# Validate desktop and AppStream metadata.
desktop-file-validate "$desktop"
appstreamcli validate --no-net "$metainfo"
grep -Fqx "Exec=candela %f" "$desktop"
if grep -Eq 'image/hei[cf]' "$desktop" "$metainfo"; then
    echo "Default AppImage must not register HEIC/HEIF" >&2
    exit 1
fi
grep -Fqx "Icon=$APPLICATION_ID" "$desktop"
grep -Fq "<launchable type=\"desktop-id\">$APPLICATION_ID.desktop</launchable>" "$metainfo"

# Display and GPU libraries must come from the host.
dynamic_info="$audit_dir/dynamic.txt"
readelf -d "$binary" > "$dynamic_info"
if grep -qE 'NEEDED.*libdav1d' "$dynamic_info"; then
    echo "AppImage requires static dav1d" >&2
    exit 1
fi
if grep -qE 'NEEDED.*(libX11|libGL|libEGL|libGLES|libvulkan|libwayland)' "$dynamic_info"; then
    echo "binary has a forbidden direct display/GPU dependency" >&2
    exit 1
fi

library_paths="$audit_dir/libraries.txt"
find "$appdir" -name '*.so*' > "$library_paths"
if grep -qE '/(libX11|libGL|libEGL|libGLES|libvulkan|libwayland|libdrm|libgbm)[^/]*\.so' "$library_paths"; then
    echo "AppImage bundles a forbidden host display/GPU library" >&2
    exit 1
fi

if grep -aqE 'VK_(ICD_FILENAMES|LAYER_PATH)' "$appdir/AppRun"; then
    echo "AppRun overrides the host Vulkan loader configuration" >&2
    exit 1
fi

# The binary's --version reflects Cargo.toml. The Packager config and the
# AppStream release entry must agree with it.
version=$(APPIMAGE_EXTRACT_AND_RUN=1 "$appimage" --version)
version=${version#candela }
grep -Fqx "version = \"$version\"" "$PACKAGER_CONFIG" \
    || { echo "$PACKAGER_CONFIG version does not match candela $version" >&2; exit 1; }
grep -Fq "<release version=\"$version\"" "$metainfo" \
    || { echo "$metainfo has no <release version=\"$version\"> entry" >&2; exit 1; }

# Publish only the audited AppImage to the mounted source tree.
OUTPUT="$OUTPUT_DIR/candela-v${version}-linux-x86_64.AppImage"
mkdir -p "$OUTPUT_DIR"
install -m 0755 "$appimage" "$OUTPUT"

# The .zsync records the published file name, so create it after renaming.
zsyncmake -o "$OUTPUT.zsync" \
    -u "https://github.com/constantinemagnus/candela/releases/download/v$version/${OUTPUT##*/}" \
    "$OUTPUT"
printf '%s\n' "AppImage built and audited: $OUTPUT"
