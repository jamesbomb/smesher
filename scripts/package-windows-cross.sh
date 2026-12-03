#!/bin/sh
# Cross-package an unsigned Windows x64 EXE from macOS using llvm-mingw.
# Expects llvm-mingw on PATH (x86_64-w64-mingw32-clang) or LLVM_MINGW set to its root.
set -eu
cd "$(dirname "$0")/.."

if [ -n "${LLVM_MINGW:-}" ]; then
  PATH="$LLVM_MINGW/bin:$PATH"
  export PATH
fi
if ! command -v x86_64-w64-mingw32-clang >/dev/null 2>&1; then
  echo "x86_64-w64-mingw32-clang not found. Install llvm-mingw and put it on PATH, or set LLVM_MINGW." >&2
  exit 1
fi

export CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=x86_64-w64-mingw32-clang
# Prefer static CRT when the toolchain honors it. Remaining api-ms-win-crt-* imports
# are Universal CRT API sets shipped with Windows 10/11 — not side-by-side DLLs.
export RUSTFLAGS="${RUSTFLAGS:--C target-feature=+crt-static}"

# Cross-builds often lack a working C++17 + OpenMP stack for poissonrecon (Kazhdan).
# Prefer a native MSVC build for full default features. Override with MESHFIXER_FEATURES.
FEATURES="${MESHFIXER_FEATURES:---no-default-features --features cuda}"
# shellcheck disable=SC2086
cargo build --locked --release --target x86_64-pc-windows-gnullvm $FEATURES

dest=dist/Smesher-Windows
mkdir -p "$dest"
cp target/x86_64-pc-windows-gnullvm/release/smesher.exe "$dest/"
if [ -f assets/smesher-icon.png ]; then cp assets/smesher-icon.png "$dest/"; fi
cp README.md LICENSE "$dest/"
cp docs/WINDOWS.md "$dest/START-HERE.md"
rm -f dist/Smesher-Windows.zip
(
  cd "$dest"
  zip -9 ../Smesher-Windows.zip smesher.exe README.md LICENSE START-HERE.md
  [ -f smesher-icon.png ] && zip -9 ../Smesher-Windows.zip smesher-icon.png
)
printf '%s\n' "Ready: dist/Smesher-Windows.zip (unsigned Windows x64 cross-build)"
