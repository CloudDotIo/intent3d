"""Command-line interface for AI agents and developers operating Intent3D."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path
from typing import Any

import uvicorn

from intent3d.constants import C
from intent3d.materials import MATERIAL_PRESETS


def _cmd_catalog(args: argparse.Namespace) -> int:
    show_all = not args.materials and not args.constants
    if show_all or args.materials:
        print(f"=== PBR Material Presets ({len(MATERIAL_PRESETS)}) ===")
        for name, preset in sorted(MATERIAL_PRESETS.items()):
            print(
                f"  {name:<20} cat={preset.category:<8} "
                f"metallic={preset.metallic:.2f} roughness={preset.roughness:.2f} "
                f"pattern={preset.pattern}"
            )
    if show_all or args.constants:
        cat = C.catalog()
        print(f"\n=== Real-World Constants in Meters ({len(cat)}) ===")
        for name, val in sorted(cat.items()):
            print(f"  C.{name:<28} = {val:.4f} m ({val * 100:.2f} cm)")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    report_path = Path(args.report)
    if not report_path.is_file():
        print(f"Error: report file not found: {report_path}", file=sys.stderr)
        return 1
    data: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    bb = data.get("overall_bbox_m", {})
    com = data.get("center_of_mass", [0.0, 0.0, 0.0])
    print(f"Scene: {data.get('scene_name', 'unknown')}")
    print(
        f"  Dimensions : {bb.get('width', 0) * 100:.1f} x "
        f"{bb.get('depth', 0) * 100:.1f} x {bb.get('height', 0) * 100:.1f} cm"
    )
    print(
        f"  Mass / COM : {data.get('total_mass_kg', 0):.2f} kg | "
        f"COM=({com[0]:.3f}, {com[1]:.3f}, {com[2]:.3f}) m"
    )
    print(
        f"  Stability  : {'STABLE' if data.get('is_stable') else 'UNSTABLE'} "
        f"(margin={data.get('stability_margin_m', 0) * 1000:.1f} mm)"
    )
    print(f"  Floating   : {data.get('floating_parts', [])}")
    print(f"  Collisions : {len(data.get('unintended_collisions', []))}")
    print(f"  Fillets    : {len(data.get('fillet_warnings', []))} warning(s)")
    parts = data.get("part_summaries", {})
    if parts:
        print(f"  Parts ({len(parts)}):")
        for pname, pinfo in parts.items():
            pbb = pinfo.get("bbox_m", {})
            print(
                f"    - {pname:<24} [{pinfo.get('material', '')}] "
                f"{pbb.get('width', 0) * 100:.1f}x{pbb.get('depth', 0) * 100:.1f}"
                f"x{pbb.get('height', 0) * 100:.1f}cm "
                f"({pinfo.get('triangle_count', 0)} tris)"
            )
    suggestions = data.get("suggestions", [])
    if suggestions:
        print("  Suggestions:")
        for tip in suggestions:
            print(f"    * {tip}")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    script_path = Path(args.script)
    if not script_path.is_file():
        print(f"Error: script not found: {script_path}", file=sys.stderr)
        return 1
    runpy.run_path(str(script_path), run_name="__main__")
    return 0


def _cmd_preview(args: argparse.Namespace) -> int:
    from intent3d.preview.server import create_app

    studio_app = create_app(export_dir=Path(args.dir))
    uvicorn.run(studio_app, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the `intent3d` CLI."""
    parser = argparse.ArgumentParser(
        prog="intent3d",
        description="Intent3D — AI-native headless 3D compiler CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cat = sub.add_parser("catalog", help="List available PBR materials and real-world constants.")
    p_cat.add_argument("--materials", action="store_true", help="Show only material presets.")
    p_cat.add_argument("--constants", action="store_true", help="Show only ergonomic constants.")
    p_cat.set_defaults(func=_cmd_catalog)

    p_ins = sub.add_parser("inspect", help="Print a concise physics/spatial diagnostic summary.")
    p_ins.add_argument("report", help="Path to <name>_report.json")
    p_ins.set_defaults(func=_cmd_inspect)

    p_bld = sub.add_parser("build", help="Execute a Python Intent3D scene script.")
    p_bld.add_argument("script", help="Path to scene Python script")
    p_bld.set_defaults(func=_cmd_build)

    p_prv = sub.add_parser("preview", help="Launch the Zero-UI Studio Preview server.")
    p_prv.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    p_prv.add_argument("--port", type=int, default=8765, help="Bind port (default 8765)")
    p_prv.add_argument("--dir", default="exports", help="Export directory (default exports)")
    p_prv.set_defaults(func=_cmd_preview)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
