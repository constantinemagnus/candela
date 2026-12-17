#!/usr/bin/env bash
set -euo pipefail

# Installs the release binary, desktop entry, icon, and AppStream metadata
# into the current user's XDG local directories and refreshes the desktop MIME
# database.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

BIN_SRC="${1:-$REPO_ROOT/target/release/xl-view}"
BIN_DIR="${XDG_BIN_HOME:-$HOME/.local/bin}"
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}"
APP_DIR="$DATA_DIR/applications"
ICON_DIR="$DATA_DIR/icons/hicolor/scalable/apps"
METAINFO_DIR="$DATA_DIR/metainfo"

if [[ ! -x "$BIN_SRC" ]]; then
    echo "Release binary not found at: $BIN_SRC" >&2
    echo "Build it first with: cargo build --release (or add --features heic)" >&2
    exit 1
fi

install -Dm755 "$BIN_SRC" "$BIN_DIR/xl-view"
install -Dm644 \
    "$SCRIPT_DIR/io.github.andrinbr.xl-view.desktop" \
    "$APP_DIR/io.github.andrinbr.xl-view.desktop"
install -Dm644 \
    "$SCRIPT_DIR/io.github.andrinbr.xl-view.metainfo.xml" \
    "$METAINFO_DIR/io.github.andrinbr.xl-view.metainfo.xml"

ICON_SRC="$REPO_ROOT/assets/icons/io.github.andrinbr.xl-view.svg"
if [[ -f "$ICON_SRC" ]]; then
    install -Dm644 "$ICON_SRC" "$ICON_DIR/io.github.andrinbr.xl-view.svg"
fi

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APP_DIR"
fi

if command -v gtk-update-icon-cache >/dev/null 2>&1 && [[ -d "$DATA_DIR/icons/hicolor" ]]; then
    gtk-update-icon-cache -f -t "$DATA_DIR/icons/hicolor" >/dev/null 2>&1 || true
fi

echo "Installed xl-view to $BIN_DIR/xl-view and desktop entry to $APP_DIR/io.github.andrinbr.xl-view.desktop"
