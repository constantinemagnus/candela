# Set up native AVIF for the Windows quality and packaging runners.
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true

choco install pkgconfiglite --yes --no-progress
# Match .cargo/config.toml's +crt-static in both the library and its CRT.
$triplet = "x64-windows-static"
vcpkg install "dav1d:$triplet"
$prefix = Join-Path $env:VCPKG_INSTALLATION_ROOT "installed\$triplet"
$env:PKG_CONFIG_PATH = Join-Path $prefix "lib\pkgconfig"
pkg-config --modversion dav1d
pkg-config --atleast-version=1.3.0 dav1d
pkg-config --libs --cflags dav1d
pkg-config --static --libs dav1d

@(
    "PKG_CONFIG_PATH=$env:PKG_CONFIG_PATH"
    "DAV1D_STATIC=1"
    "SYSTEM_DEPS_DAV1D_LINK=static"
) | Add-Content -LiteralPath $env:GITHUB_ENV
