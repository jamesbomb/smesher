#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
# Kazhdan (poissonrecon) bindgen needs the macOS SDK for <iostream>.
if command -v xcrun >/dev/null 2>&1; then
  SDKROOT="${SDKROOT:-$(xcrun --sdk macosx --show-sdk-path)}"
  export SDKROOT
  export BINDGEN_EXTRA_CLANG_ARGS="${BINDGEN_EXTRA_CLANG_ARGS:--isysroot ${SDKROOT} -I${SDKROOT}/usr/include/c++/v1}"
fi
cargo test --locked --all-targets
cargo build --locked --release
VERSION="$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)"
rm -rf dist/Smesher.app dist/Smesher-macOS.zip
mkdir -p dist/Smesher.app/Contents/MacOS dist/Smesher.app/Contents/Resources
cp target/release/smesher dist/Smesher.app/Contents/MacOS/Smesher
if [ -f assets/Smesher.icns ]; then
  cp assets/Smesher.icns dist/Smesher.app/Contents/Resources/Smesher.icns
fi
# Document UTIs matter on macOS: the system maps ".obj" to Objective-C source by default,
# which hides Wavefront OBJ meshes in the open panel unless this app declares its own type.
cat > dist/Smesher.app/Contents/Info.plist <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>Smesher</string>
<key>CFBundleDisplayName</key><string>Smesher</string>
<key>CFBundleExecutable</key><string>Smesher</string>
<key>CFBundleIdentifier</key><string>local.smesher.app</string>
<key>CFBundleIconFile</key><string>Smesher</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleShortVersionString</key><string>${VERSION}</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>NSHighResolutionCapable</key><true/>
<key>CFBundleDocumentTypes</key>
<array>
  <dict>
    <key>CFBundleTypeName</key><string>Wavefront OBJ</string>
    <key>CFBundleTypeRole</key><string>Viewer</string>
    <key>LSHandlerRank</key><string>Owner</string>
    <key>CFBundleTypeExtensions</key>
    <array><string>obj</string><string>OBJ</string></array>
    <key>LSItemContentTypes</key>
    <array><string>local.smesher.wavefront-obj</string></array>
  </dict>
  <dict>
    <key>CFBundleTypeName</key><string>STL mesh</string>
    <key>CFBundleTypeRole</key><string>Viewer</string>
    <key>LSHandlerRank</key><string>Alternate</string>
    <key>CFBundleTypeExtensions</key>
    <array><string>stl</string><string>STL</string></array>
    <key>LSItemContentTypes</key>
    <array><string>local.smesher.stl</string><string>public.standard-tesselated-geometry-format</string></array>
  </dict>
  <dict>
    <key>CFBundleTypeName</key><string>3MF package</string>
    <key>CFBundleTypeRole</key><string>Viewer</string>
    <key>LSHandlerRank</key><string>Alternate</string>
    <key>CFBundleTypeExtensions</key>
    <array><string>3mf</string><string>3MF</string></array>
    <key>LSItemContentTypes</key>
    <array><string>local.smesher.3mf</string></array>
  </dict>
  <dict>
    <key>CFBundleTypeName</key><string>LAS / LAZ point cloud</string>
    <key>CFBundleTypeRole</key><string>Viewer</string>
    <key>LSHandlerRank</key><string>Alternate</string>
    <key>CFBundleTypeExtensions</key>
    <array><string>las</string><string>laz</string><string>LAS</string><string>LAZ</string></array>
    <key>LSItemContentTypes</key>
    <array><string>local.smesher.las</string><string>local.smesher.laz</string></array>
  </dict>
</array>
<key>UTExportedTypeDeclarations</key>
<array>
  <dict>
    <key>UTTypeIdentifier</key><string>local.smesher.wavefront-obj</string>
    <key>UTTypeDescription</key><string>Wavefront OBJ mesh</string>
    <key>UTTypeConformsTo</key>
    <array><string>public.data</string><string>public.3d-content</string></array>
    <key>UTTypeTagSpecification</key>
    <dict>
      <key>public.filename-extension</key>
      <array><string>obj</string></array>
    </dict>
  </dict>
  <dict>
    <key>UTTypeIdentifier</key><string>local.smesher.stl</string>
    <key>UTTypeDescription</key><string>STL mesh</string>
    <key>UTTypeConformsTo</key>
    <array><string>public.data</string><string>public.3d-content</string></array>
    <key>UTTypeTagSpecification</key>
    <dict>
      <key>public.filename-extension</key>
      <array><string>stl</string></array>
    </dict>
  </dict>
  <dict>
    <key>UTTypeIdentifier</key><string>local.smesher.3mf</string>
    <key>UTTypeDescription</key><string>3MF package</string>
    <key>UTTypeConformsTo</key>
    <array><string>public.data</string><string>public.3d-content</string><string>public.archive</string></array>
    <key>UTTypeTagSpecification</key>
    <dict>
      <key>public.filename-extension</key>
      <array><string>3mf</string></array>
    </dict>
  </dict>
  <dict>
    <key>UTTypeIdentifier</key><string>local.smesher.las</string>
    <key>UTTypeDescription</key><string>LAS point cloud</string>
    <key>UTTypeConformsTo</key>
    <array><string>public.data</string></array>
    <key>UTTypeTagSpecification</key>
    <dict>
      <key>public.filename-extension</key>
      <array><string>las</string></array>
    </dict>
  </dict>
  <dict>
    <key>UTTypeIdentifier</key><string>local.smesher.laz</string>
    <key>UTTypeDescription</key><string>LAZ point cloud</string>
    <key>UTTypeConformsTo</key>
    <array><string>public.data</string></array>
    <key>UTTypeTagSpecification</key>
    <dict>
      <key>public.filename-extension</key>
      <array><string>laz</string></array>
    </dict>
  </dict>
</array>
</dict></plist>
PLIST
# ditto keeps the executable bit and bundle metadata that a plain artifact upload would drop.
ditto -c -k --keepParent dist/Smesher.app dist/Smesher-macOS.zip
printf '%s\n' 'Ready: dist/Smesher.app and dist/Smesher-macOS.zip (local, unsigned build)'
