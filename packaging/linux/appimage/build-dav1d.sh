#!/bin/sh
set -eu

prefix=${1:?absolute install prefix required}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT HUP INT TERM
git clone --quiet --depth 1 --branch 1.5.4 https://github.com/videolan/dav1d.git "$work/src"
test "$(git -C "$work/src" rev-parse HEAD)" = 54706fc6bc0cdecab7e9593974a4039cc038fca7
meson setup "$work/build" "$work/src" --prefix="$prefix" --libdir=lib \
    --buildtype=release --default-library=static -Denable_tests=false -Denable_tools=false
meson install -C "$work/build"
PKG_CONFIG_PATH="$prefix/lib/pkgconfig" pkg-config --atleast-version=1.3.0 dav1d
