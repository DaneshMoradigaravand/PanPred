# PyInstaller build definition for the PanPred desktop application.
#
#   pip install '.[desktop]' pyinstaller
#   pyinstaller packaging/panpred.spec --noconfirm
#
# Produces dist/PanPred.app on macOS and dist/PanPred/ elsewhere. The macOS .dmg
# is then assembled by packaging/build_macos_dmg.sh.
#
# Anything in packaging/payload/ is copied into the bundle, which is how trained
# models and a reference panel are shipped with the app: drop
# ``models/*.panpred`` and ``pan_genome_reference.fa`` in there before building
# and the app finds them without the user configuring anything.

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(os.getcwd())
PACKAGE = ROOT / "panpred"
PAYLOAD = ROOT / "packaging" / "payload"

# Every directory of package data the application needs at runtime. A frozen
# build carries only what is listed here: anything left out is simply absent
# from the .app, and the first person to click the feature that needs it finds
# out. That has happened twice -- examples/ in 1.0, the typing databases in
# 1.3 -- so the list is data, and tests/test_packaging.py asserts that it
# covers every data directory in the package.
PACKAGE_DATA = (
    "server/static",   # the interface itself
    "resources",       # icons and the AMR catalogue
    "pretrained",      # the models and the reference panel
    "typingdb",        # MLST, Clermont primers, CARD, virulence
)

datas = []
for relative in PACKAGE_DATA:
    source = PACKAGE / relative
    if not source.is_dir():
        raise SystemExit(
            f"panpred/{relative} is missing from the source tree; the build would "
            "produce an application with that feature silently broken."
        )
    datas.append((str(source), f"panpred/{relative}"))

# The interface offers a bundled example, so the example has to be bundled:
# without this the app ships with that option greyed out.
EXAMPLES = ROOT / "examples"
if EXAMPLES.is_dir():
    datas.append((str(EXAMPLES), "examples"))

if PAYLOAD.is_dir():
    for child in sorted(PAYLOAD.iterdir()):
        if child.is_dir():
            datas.append((str(child), child.name))
        else:
            datas.append((str(child), "."))

hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    *collect_submodules("sklearn.utils"),
    *collect_submodules("sklearn.tree"),
    *collect_submodules("sklearn.ensemble"),
    *collect_submodules("sklearn.neighbors"),
]

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    # Matplotlib, notebook and test machinery add well over 100 MB to the
    # bundle and PanPred uses none of them.
    excludes=[
        "matplotlib",
        "tkinter",
        "IPython",
        "notebook",
        "pytest",
        "PyQt5",
        "PySide2",
        "tensorflow",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PanPred",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=os.environ.get("PANPRED_CODESIGN_IDENTITY") or None,
    entitlements_file=str(ROOT / "packaging" / "entitlements.plist"),
    icon=str(PACKAGE / "resources" / "icon.icns"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="PanPred",
)

app = BUNDLE(
    coll,
    name="PanPred.app",
    icon=str(PACKAGE / "resources" / "icon.icns"),
    bundle_identifier="sa.edu.kaust.ide.panpred",
    version=os.environ.get("PANPRED_VERSION", "1.0.0"),
    info_plist={
        "CFBundleName": "PanPred",
        "CFBundleDisplayName": "PanPred",
        "CFBundleShortVersionString": os.environ.get("PANPRED_VERSION", "1.0.0"),
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "11.0",
        "NSHumanReadableCopyright": "Moradigaravand lab, KAUST.",
        # The app reads genome assemblies the user chooses; it opens no network
        # connection other than its own loopback server.
        "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        "CFBundleDocumentTypes": [
            {
                "CFBundleTypeName": "Nucleotide FASTA",
                "CFBundleTypeRole": "Viewer",
                "LSItemContentTypes": ["public.plain-text"],
                "CFBundleTypeExtensions": ["fa", "fas", "fasta", "fna", "gz"],
            }
        ],
    },
)
