# Set up native AVIF for the Windows quality and packaging runners.
# -CacheInfo installs nothing. It only outputs the `path` and `key` for actions/cache.
param([switch] $CacheInfo)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true

# Match .cargo/config.toml's +crt-static in both the library and its CRT.
$triplet = "x64-windows-static"
$vcpkg = $env:VCPKG_INSTALLATION_ROOT
$prefix = Join-Path $vcpkg "installed\$triplet"

if ($CacheInfo) {
    # The port sets the version of dav1d and comes with the runner image, so a new
    # version, port revision, triplet or script gives a new key.
    $port = Get-ChildItem -LiteralPath (Join-Path $vcpkg "ports\dav1d") -File -Recurse | Sort-Object FullName
    $files = @($PSCommandPath) + $port.FullName + (Join-Path $vcpkg "triplets\$triplet.cmake")
    $hashes = (Get-FileHash -LiteralPath $files -Algorithm SHA256).Hash -join "`n"
    $stream = [System.IO.MemoryStream]::new([System.Text.Encoding]::UTF8.GetBytes($hashes))
    $digest = (Get-FileHash -InputStream $stream -Algorithm SHA256).Hash.Substring(0, 16).ToLowerInvariant()
    @(
        "path=$prefix"
        "key=dav1d-$triplet-$env:ImageOS-$digest"
    ) | Add-Content -LiteralPath $env:GITHUB_OUTPUT
    return
}

choco install pkgconfiglite --yes --no-progress
$env:PKG_CONFIG_PATH = Join-Path $prefix "lib\pkgconfig"
# A restored cache has only the prefix, which vcpkg does not know as installed. If a
# part of dav1d is missing there, vcpkg builds it again and overwrites the rest.
$required = @(
    Join-Path $env:PKG_CONFIG_PATH "dav1d.pc"
    Join-Path $prefix "lib\dav1d.lib"
)
if ((Test-Path -LiteralPath $required -PathType Leaf) -notcontains $false) {
    Write-Output "Using the cached dav1d in $prefix"
}
else {
    vcpkg install "dav1d:$triplet"
}
pkg-config --modversion dav1d
pkg-config --atleast-version=1.3.0 dav1d
pkg-config --libs --cflags dav1d
pkg-config --static --libs dav1d

@(
    "PKG_CONFIG_PATH=$env:PKG_CONFIG_PATH"
    "SYSTEM_DEPS_DAV1D_LINK=static"
) | Add-Content -LiteralPath $env:GITHUB_ENV
