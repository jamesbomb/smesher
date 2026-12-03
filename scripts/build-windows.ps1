param(
    [switch]$WithoutCuda,
    [switch]$WithoutKazhdan
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
# Default features: cuda + kazhdan. Kazhdan needs MSVC C++17 (Desktop development with C++).
# PoissonRecon's templates only parse in MSVC conformance mode.
if (-not $env:CXXFLAGS_x86_64_pc_windows_msvc) {
    $env:CXXFLAGS_x86_64_pc_windows_msvc = '/permissive- /EHsc /bigobj -DNOMINMAX'
}
$featureArgs = @()
if ($WithoutCuda -or $WithoutKazhdan) {
    $enabled = @()
    if (-not $WithoutCuda) { $enabled += 'cuda' }
    if (-not $WithoutKazhdan) { $enabled += 'kazhdan' }
    $featureArgs = @('--no-default-features')
    if ($enabled.Count -gt 0) {
        $featureArgs += @('--features', ($enabled -join ','))
    }
}
cargo test --locked --all-targets @featureArgs
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
cargo build --locked --release @featureArgs
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
$destination = 'dist/Smesher-Windows'
New-Item -ItemType Directory -Force $destination | Out-Null
Copy-Item 'target/release/smesher.exe' $destination
if (Test-Path 'assets/smesher-icon.png') { Copy-Item 'assets/smesher-icon.png' $destination }
Copy-Item 'README.md', 'LICENSE' $destination
Copy-Item 'docs/WINDOWS.md' "$destination/START-HERE.md"
Compress-Archive -Path "$destination/*" -DestinationPath 'dist/Smesher-Windows.zip' -Force
Write-Host 'Ready: dist/Smesher-Windows.zip'
