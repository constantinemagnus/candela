#!/usr/bin/env bash
set -euo pipefail

# Installs the Candela release binary, desktop entry, icons, and AppStream
# metadata into the current user's XDG local directories and refreshes the
# desktop MIME database.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

APP_ID="io.github.constantinemagnus.candela"
BIN_SRC="${1:-$REPO_ROOT/target/release/candela}"
BIN_DIR="${XDG_BIN_HOME:-$HOME/.local/bin}"
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}"
APP_DIR="$DATA_DIR/applications"
ICON_SCALABLE_DIR="$DATA_DIR/icons/hicolor/scalable/apps"
ICON_512_DIR="$DATA_DIR/icons/hicolor/512x512/apps"
METAINFO_DIR="$DATA_DIR/metainfo"

if [[ ! -x "$BIN_SRC" ]]; then
    echo "Release binary not found at: $BIN_SRC" >&2
    echo "Build it first with: cargo build --release (or add --features heic)" >&2
    exit 1
fi

install -Dm755 "$BIN_SRC" "$BIN_DIR/candela"
install -Dm644 \
    "$SCRIPT_DIR/$APP_ID.desktop" \
    "$APP_DIR/$APP_ID.desktop"
install -Dm644 \
    "$SCRIPT_DIR/$APP_ID.metainfo.xml" \
    "$METAINFO_DIR/$APP_ID.metainfo.xml"

SVG_ICON_SRC="$REPO_ROOT/assets/icons/io.github.andrinbr.xl-view.svg"
if [[ -f "$SVG_ICON_SRC" ]]; then
    install -Dm644 "$SVG_ICON_SRC" "$ICON_SCALABLE_DIR/$APP_ID.svg"
fi

PNG_ICON_SRC="$REPO_ROOT/assets/icons/io.github.andrinbr.xl-view.png"
if [[ -f "$PNG_ICON_SRC" ]]; then
    install -Dm644 "$PNG_ICON_SRC" "$ICON_512_DIR/$APP_ID.png"
fi

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APP_DIR"
fi

if command -v gtk-update-icon-cache >/dev/null 2>&1 && [[ -d "$DATA_DIR/icons/hicolor" ]]; then
    gtk-update-icon-cache -f -t "$DATA_DIR/icons/hicolor" >/dev/null 2>&1 || true
fi

echo "Installed candela to $BIN_DIR/candela and desktop entry to $APP_DIR/$APP_ID.desktop"
