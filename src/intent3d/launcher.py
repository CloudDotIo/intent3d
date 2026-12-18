"""Standalone desktop launcher for Intent3D Studio (dev and frozen PyInstaller builds)."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import runpy
import shutil
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn


def _bundle_root() -> Path:
    """Return the PyInstaller extraction root when frozen, or the repo/package root otherwise."""
    meipass = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, str) and meipass:
        return Path(meipass)
    return Path(__file__).resolve().parents[2]


def _starter_exports_dir() -> Path:
    """Locate bundled starter projects directory when running from a packaged executable."""
    meipass = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, str) and meipass:
        cand = Path(meipass) / "starter_exports"
        if cand.is_dir():
            return cand
    return _bundle_root() / "packaging" / "starter_exports"


def resolve_default_export_dir() -> Path:
    """Choose a user-writable projects folder (Documents/Intent3D when frozen, ./exports in dev)."""
    env_dir = os.environ.get("INTENT3D_EXPORT_DIR")
    if env_dir:
        return Path(env_dir)
    if getattr(sys, "frozen", False):
        docs = Path.home() / "Documents"
        base = docs if docs.is_dir() else Path.home()
        return base / "Intent3D"
    return Path("exports")


def seed_starter_projects(export_dir: Path) -> int:
    """Copy bundled starter projects into export_dir on first launch if no .glb files exist yet."""
    export_dir.mkdir(parents=True, exist_ok=True)
    if any(export_dir.glob("*.glb")):
        return 0
    starter_dir = _starter_exports_dir()
    if not starter_dir.is_dir():
        return 0
    copied = 0
    for src in starter_dir.iterdir():
        if src.is_file():
            dst = export_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
                copied += 1
    return copied


def find_free_port(host: str = "127.0.0.1", preferred: int = 8765) -> int:
    """Return preferred port if available, else pick the next free local TCP port."""
    for port in range(preferred, preferred + 35):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _open_browser_when_ready(host: str, port: int, timeout_s: float = 12.0) -> None:
    """Wait until the local HTTP server accepts connections, then open the Studio in browser."""
    deadline = time.monotonic() + timeout_s
    url = f"http://{host}:{port}"
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.3):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.15)


def run_compile_script(script_path: Path, out_dir: Path, default_name: str) -> int:
    """Compile an Intent3D Python scene script into out_dir (used by Studio .py import & agent)."""
    from intent3d.dsl import Scene

    out_dir.mkdir(parents=True, exist_ok=True)
    latest_p = out_dir / "latest.json"
    before_ts = latest_p.stat().st_mtime_ns if latest_p.exists() else 0

    def _discover_scene(ns: dict[str, object]) -> Scene | None:
        scenes = [v for v in ns.values() if isinstance(v, Scene)]
        if scenes:
            return scenes[-1]
        for key, val in ns.items():
            if callable(val) and (key == "build_scene" or key.startswith("build_")):
                cand = val()
                if isinstance(cand, Scene):
                    return cand
        return None

    prev_cwd = Path.cwd()
    try:
        os.chdir(str(out_dir.resolve().parent))
        ns = runpy.run_path(str(script_path), run_name="intent3d_script")
        target = _discover_scene(ns)
        if target is None:
            ns_main = runpy.run_path(str(script_path), run_name="__main__")
            after_ts = latest_p.stat().st_mtime_ns if latest_p.exists() else 0
            if after_ts > before_ts:
                return 0
            target = _discover_scene(ns_main)
    finally:
        os.chdir(str(prev_cwd))

    after_ts = latest_p.stat().st_mtime_ns if latest_p.exists() else 0
    if after_ts <= before_ts:
        if target is None:
            print(
                "Error: No Intent3D Scene instance or build_*() factory found in script.",
                file=sys.stderr,
            )
            return 1
        if not target.name or target.name == "model":
            target.name = default_name
        target.compile(output_dir=out_dir, notify_preview=False)
    return 0


def run_self_test() -> int:
    """Verify frozen/installed B-Rep kernel, exporter, importer, and Studio server end-to-end."""
    from intent3d import Scene, Shape
    from intent3d.preview.importer import import_asset_bytes
    from intent3d.preview.server import _resolve_viewer_html, create_app

    print("[self-test] Checking bundled viewer.html...")
    viewer_path = _resolve_viewer_html()
    assert viewer_path.is_file(), f"viewer.html missing at {viewer_path}"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        work_dir = tmp_path / "exports"
        seeded = seed_starter_projects(work_dir)
        print(f"[self-test] Seeded {seeded} starter file(s) from {_starter_exports_dir()}")

        print("[self-test] Compiling B-Rep + Auto-Fillet + PBR GLB/STL/STEP...")
        src_dir = tmp_path / "compiled"
        scene = Scene("selftest_part", auto_fillet=True, shadow_gap=0.001)
        base = scene.add("base", Shape.box(0.16, 0.16, 0.04), material="brushed_steel")
        cup = scene.add(
            "cup",
            Shape.cylinder(0.035, 0.07).shell(0.004, open_face="top"),
            material="ceramic_white",
        )
        scene.ground(base)
        scene.dock(cup.socket("bottom"), base.socket("top"))
        res = scene.compile(output_dir=src_dir, notify_preview=False)
        assert res.report.is_stable is True
        assert res.report.floating_parts == []
        assert res.glb_path and res.glb_path.stat().st_size > 1000
        assert res.stl_path and res.stl_path.stat().st_size > 1000
        assert res.step_path and res.step_path.stat().st_size > 1000

        print("[self-test] Testing .glb, .stl, .step, and .py import pipeline...")
        imp_dir = tmp_path / "imports"
        import_asset_bytes(imp_dir, "test_a.glb", res.glb_path.read_bytes())
        import_asset_bytes(imp_dir, "test_b.stl", res.stl_path.read_bytes())
        import_asset_bytes(imp_dir, "test_c.step", res.step_path.read_bytes())
        py_bytes = (
            b"from intent3d import Scene, Shape\n"
            b"s = Scene('selftest_py', auto_fillet=False, shadow_gap=0.0)\n"
            b"s.ground(s.add('p', Shape.box(0.1, 0.1, 0.1), material='brass'))\n"
        )
        import_asset_bytes(imp_dir, "selftest_py.py", py_bytes)
        assert (imp_dir / "selftest_py.glb").is_file()

        print("[self-test] Verifying FastAPI app & Antigravity agent bridge...")
        from intent3d.preview.agent_bridge import build_intent3d_system_prompt

        app = create_app(export_dir=imp_dir)
        assert app.title == "Intent3D Studio Preview"
        status_snapshot = app.state.agent_bridge.check_status()
        assert "installed" in status_snapshot and "install_command" in status_snapshot
        assert "ZERO WORLD COORDINATES" in build_intent3d_system_prompt()

    print("[self-test] ALL CHECKS PASSED!")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Launch the Intent3D Studio desktop preview or execute internal helper commands."""
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(
        prog="Intent3D-Studio",
        description=(
            "Intent3D Studio — Standalone 3D Preview, Project Gallery, and Antigravity Chat."
        ),
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Preferred port (default 8765)")
    parser.add_argument("--dir", default=None, help="Projects/exports directory")
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not open browser automatically"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in geometry/export/import verification and exit.",
    )
    parser.add_argument(
        "--compile-script",
        nargs=3,
        metavar=("SCRIPT", "OUT_DIR", "SLUG"),
        help=argparse.SUPPRESS,
    )

    args = parser.parse_args(argv)

    if args.compile_script:
        script_s, out_s, slug_s = args.compile_script
        return run_compile_script(Path(script_s), Path(out_s), slug_s)

    if args.self_test:
        return run_self_test()

    from intent3d.preview.server import create_app

    export_dir = Path(args.dir) if args.dir else resolve_default_export_dir()
    seeded = seed_starter_projects(export_dir)
    port = find_free_port(args.host, args.port)
    url = f"http://{args.host}:{port}"

    print("=" * 62)
    print("  Intent3D Studio")
    print("=" * 62)
    print(f"  Studio URL      : {url}")
    print(f"  Projekte-Ordner : {export_dir.resolve()}")
    if seeded > 0:
        print(f"  Starter-Modelle : {seeded} Dateien eingerichtet")
    print("  Antigravity Chat: Oben rechts im Browser (Free Google-Konto)")
    print("  Import          : .glb, .stl, .step/.stp, .py per Drag & Drop")
    print("  Beenden         : Dieses Fenster schliessen (oder Strg+C)")
    print("=" * 62)

    if not args.no_browser:
        opener = threading.Thread(
            target=_open_browser_when_ready,
            args=(args.host, port),
            daemon=True,
        )
        opener.start()

    studio_app = create_app(export_dir=export_dir)
    uvicorn.run(studio_app, host=args.host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
