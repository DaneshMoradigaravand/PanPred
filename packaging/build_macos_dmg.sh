#!/usr/bin/env bash
#
# Build PanPred.app and wrap it in a drag-to-Applications .dmg.
#
#   ./packaging/build_macos_dmg.sh            # unsigned, for local use
#   PANPRED_CODESIGN_IDENTITY="Developer ID Application: ..." \
#   PANPRED_NOTARY_PROFILE=panpred \
#       ./packaging/build_macos_dmg.sh        # signed and notarised
#
# Needs macOS, Python 3.11+ and nothing else: create-dmg is used when present,
# and hdiutil (which ships with macOS) otherwise.
#
# Models: anything placed in packaging/payload/ is copied into the app, so
#
#   mkdir -p packaging/payload/models
#   cp models/*.panpred packaging/payload/models/
#   cp pan_genome_reference.fa packaging/payload/
#
# before building gives users an app that predicts out of the box.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Read __version__ by executing the file, not by matching the first quoted
# string in it: the module has a docstring, so the pattern that was here picked
# that up and named the disk image after it.
VERSION="$(python3 -c 'import runpy; print(runpy.run_path("panpred/_version.py")["__version__"])')"
if [[ ! "$VERSION" =~ ^[0-9]+(\.[0-9]+)*([ab.rc0-9-]*)$ ]]; then
  echo "error: '$VERSION' does not look like a version; check panpred/_version.py." >&2
  exit 1
fi
export PANPRED_VERSION="$VERSION"
APP="dist/PanPred.app"
DMG="dist/PanPred-${VERSION}.dmg"
VOLUME="PanPred ${VERSION}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "error: a .dmg can only be built on macOS. On Linux and Windows install with pip:" >&2
  echo "       pip install 'panpred[desktop]'" >&2
  exit 1
fi

echo "==> Building PanPred ${VERSION}"
rm -rf build dist

python3 -m pip install --upgrade pip wheel >/dev/null
python3 -m pip install '.[desktop]' pyinstaller >/dev/null

echo "==> Freezing the application"
python3 -m PyInstaller packaging/panpred.spec --noconfirm --clean

if [[ ! -d "$APP" ]]; then
  echo "error: $APP was not produced; see the PyInstaller output above." >&2
  exit 1
fi

# --- is everything actually in there? ----------------------------------------
# A missing data file does not break the build, it breaks the first person to
# click the feature that needed it: 1.0 shipped without examples/ and 1.3.0
# without the typing databases, and both times the .app built cleanly. So check
# the built bundle rather than trusting the spec.
echo "==> Checking the bundle carries its data"
RESOURCES="$APP/Contents/Resources"
MISSING=0
for required in \
  "panpred/server/static/index.html" \
  "panpred/resources/amr_catalogue.tsv" \
  "panpred/pretrained/pan_genome_reference.fa.gz" \
  "panpred/typingdb/clermont_primers.fasta" \
  "panpred/typingdb/card.fa.gz" \
  "panpred/typingdb/virulence.fa.gz" \
  "panpred/typingdb/mlst/profiles.tsv.gz" \
  "examples"
do
  if [[ ! -e "$RESOURCES/$required" ]]; then
    echo "error: $required is missing from the application bundle" >&2
    MISSING=1
  fi
done
models=$(find "$RESOURCES/panpred/pretrained" -name '*.panpred' 2>/dev/null | wc -l | tr -d ' ')
if [[ "$models" -lt 44 ]]; then
  echo "error: only $models models in the bundle; expected 44" >&2
  MISSING=1
fi
loci=$(find "$RESOURCES/panpred/typingdb/mlst" -name '*.tfa.gz' 2>/dev/null | wc -l | tr -d ' ')
if [[ "$loci" -ne 7 ]]; then
  echo "error: $loci MLST loci in the bundle; expected 7" >&2
  MISSING=1
fi
if [[ "$MISSING" -ne 0 ]]; then
  echo "The application would install and then fail at the feature that needs the" >&2
  echo "missing file. Fix PACKAGE_DATA in packaging/panpred.spec and rebuild." >&2
  exit 1
fi
echo "    $models models, $loci MLST loci, panel and databases all present"

# --- signing -----------------------------------------------------------------
if [[ -n "${PANPRED_CODESIGN_IDENTITY:-}" ]]; then
  echo "==> Signing with ${PANPRED_CODESIGN_IDENTITY}"
  codesign --force --deep --options runtime --timestamp \
    --entitlements packaging/entitlements.plist \
    --sign "$PANPRED_CODESIGN_IDENTITY" "$APP"
  codesign --verify --deep --strict --verbose=2 "$APP"
else
  echo "==> No PANPRED_CODESIGN_IDENTITY set; building an unsigned app."
  echo "    Users will need to clear the quarantine flag macOS puts on the download:"
  echo "      xattr -cr ~/Downloads/$(basename "$DMG")"
  echo "    or, once installed: xattr -dr com.apple.quarantine /Applications/PanPred.app"
fi

# --- disk image --------------------------------------------------------------
echo "==> Building $DMG"
rm -f "$DMG"

if command -v create-dmg >/dev/null 2>&1; then
  create-dmg \
    --volname "$VOLUME" \
    --volicon "panpred/resources/icon.icns" \
    --window-pos 200 120 \
    --window-size 640 400 \
    --icon-size 110 \
    --icon "PanPred.app" 160 180 \
    --hide-extension "PanPred.app" \
    --app-drop-link 470 180 \
    --no-internet-enable \
    "$DMG" "$APP"
else
  echo "    create-dmg not found (brew install create-dmg for a prettier window);"
  echo "    falling back to hdiutil."
  STAGING="$(mktemp -d)"
  cp -R "$APP" "$STAGING/"
  ln -s /Applications "$STAGING/Applications"
  hdiutil create -volname "$VOLUME" -srcfolder "$STAGING" -ov -format UDZO "$DMG"
  rm -rf "$STAGING"
fi

# --- notarisation ------------------------------------------------------------
if [[ -n "${PANPRED_NOTARY_PROFILE:-}" ]]; then
  echo "==> Notarising"
  xcrun notarytool submit "$DMG" --keychain-profile "$PANPRED_NOTARY_PROFILE" --wait
  xcrun stapler staple "$DMG"
  xcrun stapler validate "$DMG"
fi

echo
echo "Built $DMG"
shasum -a 256 "$DMG"
