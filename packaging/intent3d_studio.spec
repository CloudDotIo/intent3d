# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building standalone single-file Intent3D-Studio-Windows.exe."""

from __future__ import annotations

import site
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
ENTRY = ROOT / "src" / "intent3d" / "launcher.py"
VIEWER_HTML = ROOT / "src" / "intent3d" / "preview" / "static" / "viewer.html"
STARTER_DIR = ROOT / "packaging" / "starter_exports"
ICON_PATH = ROOT / "packaging" / "intent3d.ico"

datas: list[tuple[str, str]] = [
    (str(VIEWER_HTML), "intent3d/preview/static"),
]
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "anyio._backends._asyncio",
    "PIL.PngImagePlugin",
    "PIL.JpegImagePlugin",
]

if STARTER_DIR.is_dir():
    for f in STARTER_DIR.iterdir():
        if f.is_file():
            datas.append((str(f), "starter_exports"))

# Collect full packages that carry native C++/OCCT DLLs or dynamic plugin modules
for pkg in (
    "intent3d",
    "build123d",
    "nanocct",
    "OCP",
    "cadquery_ocp_proxy",
    "ocp_gordon",
    "ocpsvg",
    "lib3mf",
    "ezdxf",
    "fontTools",
    "manifold3d",
    "trimesh",
    "bd_materials",
    "threejs_materials",
):
    try:
        pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
        datas += pkg_datas
        binaries += pkg_bins
        hiddenimports += pkg_hidden
    except Exception:
        pass

for subpkg in ("uvicorn", "websockets", "scipy.spatial", "pydantic", "fastapi", "starlette"):
    try:
        hiddenimports += collect_submodules(subpkg)
    except Exception:
        pass

# Ensure any wheel *.libs native DLL folders (e.g. cadquery_ocp_novtk.libs, scipy.libs) are included
for sp_str in site.getsitepackages():
    sp = Path(sp_str)
    if not sp.is_dir():
        continue
    for libs_dir in sp.glob("*.libs"):
        if libs_dir.is_dir():
            for dll in libs_dir.glob("*.dll"):
                binaries.append((str(dll), "."))
            for so in libs_dir.glob("*.so*"):
                binaries.append((str(so), "."))

a = Analysis(
    [str(ENTRY)],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "pytest", "mypy", "ruff"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="Intent3D-Studio-Windows",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
)
