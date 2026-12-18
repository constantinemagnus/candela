#Requires -Version 7.6
param([Parameter(Mandatory)][string] $Executable)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true

# The toolchain includes llvm-tools, so no Visual Studio shell is needed.
$rustHost = rustc --print host-tuple
$objdump = Join-Path (rustc --print sysroot) "lib\rustlib\$rustHost\bin\llvm-objdump.exe"
$imports = & $objdump -p $Executable | Select-String 'DLL Name:'
if (-not $imports) {
    throw "No PE imports found in $Executable."
}
$forbidden = $imports | Select-String '(?i)DLL Name:\s*(?:lib)?(?:dav1d|vcruntime|msvcp)[\w.-]*\.dll'
if ($forbidden) {
    throw "Unexpected dynamic dependency in $Executable ($forbidden)"
}
