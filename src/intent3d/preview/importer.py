"""Import pipeline allowing human users to drop .glb, .stl, .step, or .py files into Studio."""

from __future__ import annotations

import io
import json
import logging
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import build123d as b3d
import numpy as np
import trimesh

from intent3d.exporter import _CAD_TO_GLTF_MATRIX
from intent3d.finisher import _analyze_stability
from intent3d.geometry_kernel import BoundingBox, Shape
from intent3d.materials import bake_part_mesh

logger = logging.getLogger(__name__)

MAX_IMPORT_BYTES = 50 * 1024 * 1024  # 50 MB upload cap
SUPPORTED_EXTENSIONS = {".glb", ".stl", ".step", ".stp", ".py"}

# Inverse of _CAD_TO_GLTF_MATRIX: glTF Y-up -> CAD Z-up
_GLTF_TO_CAD_ROT = _CAD_TO_GLTF_MATRIX[:3, :3].T


class ImportAssetError(ValueError):
    """Raised when an uploaded file cannot be validated or imported."""


def _sanitize_slug(filename: str) -> str:
    stem = Path(filename).stem.strip().lower()
    cleaned = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in stem)
    cleaned = cleaned.strip("_-")
    return cleaned or "imported_model"


def _write_manifest(
    export_dir: Path,
    *,
    slug: str,
    scene_name: str,
    glb: str | None,
    stl: str | None,
    step: str | None,
    report: str | None,
    source: str,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "scene_name": scene_name,
        "slug": slug,
        "timestamp": datetime.now(UTC).isoformat(),
        "glb": glb,
        "stl": stl,
        "step": step,
        "report": report,
        "source": source,
    }
    (export_dir / "latest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _build_imported_report(
    *,
    scene_name: str,
    meshes_z_up: dict[str, trimesh.Trimesh],
    materials: dict[str, str],
    source: str,
) -> dict[str, Any]:
    """Compute a standard Intent3D CompileReport JSON dict for imported 3D geometry."""
    bboxes = {name: BoundingBox.from_trimesh(m) for name, m in meshes_z_up.items()}
    overall_bb = BoundingBox.merge(list(bboxes.values()))
    com, total_mass, is_stable, margin, support_area = _analyze_stability(meshes_z_up, materials)

    part_summaries: dict[str, Any] = {}
    for name, m in meshes_z_up.items():
        bb = bboxes[name]
        vol = abs(float(m.volume)) if m.is_volume else 0.0
        part_summaries[name] = {
            "name": name,
            "material": materials[name],
            "bbox_m": bb.as_dict(),
            "center_m": [round(c, 5) for c in bb.center],
            "volume_cm3": round(vol * 1e6, 3),
            "mass_kg": round(vol * 1150.0, 4),
            "triangle_count": int(len(m.faces)),
            "is_watertight": bool(m.is_watertight),
            "is_grounded": bool(bb.min_z <= 0.002),
        }

    return {
        "scene_name": scene_name,
        "overall_bbox_m": overall_bb.as_dict(),
        "floating_parts": [],
        "unintended_collisions": [],
        "center_of_mass": list(com),
        "is_stable": bool(is_stable),
        "fillet_warnings": [],
        "total_mass_kg": total_mass,
        "stability_margin_m": margin,
        "support_polygon_area_m2": support_area,
        "shadow_gaps_applied": 0,
        "part_summaries": part_summaries,
        "suggestions": [],
        "source": source,
    }


def _export_baked_glb_from_z_up(
    meshes_z_up: dict[str, trimesh.Trimesh],
    materials: dict[str, str],
    out_glb: Path,
    scene_name: str,
) -> None:
    """Bake Zero-UV PBR materials onto Z-up meshes and save as Y-up glTF 2.0 .glb."""
    gltf_scene = trimesh.Scene()
    gltf_scene.metadata["generator"] = "Intent3D-Importer"
    gltf_scene.metadata["scene_name"] = scene_name
    rot = _CAD_TO_GLTF_MATRIX[:3, :3]

    for name, mesh in meshes_z_up.items():
        baked = bake_part_mesh(mesh, materials[name])
        verts = np.asarray(baked.vertices, dtype=np.float64)
        if len(verts) > 0:
            saved_normals = (
                np.asarray(baked._cache.cache["vertex_normals"], dtype=np.float64)
                if "vertex_normals" in baked._cache.cache
                else None
            )
            visual = baked.visual
            saved_color = (
                visual.vertex_attributes.get("color")
                if isinstance(visual, trimesh.visual.TextureVisuals)
                else None
            )
            baked.vertices = verts @ rot.T
            if saved_normals is not None:
                baked._cache.cache["vertex_normals"] = saved_normals @ rot.T
            if saved_color is not None and isinstance(visual, trimesh.visual.TextureVisuals):
                visual.vertex_attributes["color"] = saved_color
        gltf_scene.add_geometry(baked, node_name=name, geom_name=name)

    raw_glb = gltf_scene.export(file_type="glb", include_normals=True)
    if not isinstance(raw_glb, (bytes, bytearray)) or len(raw_glb) == 0:
        raise ImportAssetError("Failed to generate preview GLB from imported geometry.")
    out_glb.write_bytes(bytes(raw_glb))


def _import_glb(export_dir: Path, slug: str, data: bytes) -> dict[str, Any]:
    if len(data) < 20 or data[:4] != b"glTF":
        raise ImportAssetError("Invalid GLB file: missing glTF binary header.")
    try:
        loaded = trimesh.load(io.BytesIO(data), file_type="glb")
    except Exception as exc:
        raise ImportAssetError(f"Could not parse GLB file: {exc}") from exc

    meshes_z_up: dict[str, trimesh.Trimesh] = {}
    if isinstance(loaded, trimesh.Scene):
        for idx, (gname, geom) in enumerate(loaded.geometry.items()):
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                m = geom.copy()
                m.vertices = np.asarray(m.vertices, dtype=np.float64) @ _GLTF_TO_CAD_ROT.T
                meshes_z_up[str(gname or f"part_{idx}")] = m
    elif isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
        m = loaded.copy()
        m.vertices = np.asarray(m.vertices, dtype=np.float64) @ _GLTF_TO_CAD_ROT.T
        meshes_z_up[slug] = m

    if not meshes_z_up:
        raise ImportAssetError("GLB file contains no triangle mesh geometry.")

    # Ground meshes in Z-up for stability report calculation
    min_z = min(float(m.bounds[0][2]) for m in meshes_z_up.values())
    if abs(min_z) > 1e-6:
        for m in meshes_z_up.values():
            m.apply_translation([0.0, 0.0, -min_z])

    glb_path = export_dir / f"{slug}.glb"
    glb_path.write_bytes(data)

    # Also synthesize STL export so user can export imported GLB as STL
    merged = (
        next(iter(meshes_z_up.values()))
        if len(meshes_z_up) == 1
        else trimesh.util.concatenate(list(meshes_z_up.values()))
    )
    assert isinstance(merged, trimesh.Trimesh)
    stl_path = export_dir / f"{slug}.stl"
    raw_stl = merged.export(file_type="stl")
    if isinstance(raw_stl, str):
        stl_path.write_text(raw_stl, encoding="utf-8")
    else:
        stl_path.write_bytes(bytes(raw_stl))

    materials = {name: "matte_plastic" for name in meshes_z_up}
    report = _build_imported_report(
        scene_name=slug,
        meshes_z_up=meshes_z_up,
        materials=materials,
        source="imported_glb",
    )
    report_path = export_dir / f"{slug}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return _write_manifest(
        export_dir,
        slug=slug,
        scene_name=slug,
        glb=glb_path.name,
        stl=stl_path.name,
        step=None,
        report=report_path.name,
        source="imported_glb",
    )


def _import_stl(export_dir: Path, slug: str, data: bytes) -> dict[str, Any]:
    try:
        loaded = trimesh.load(io.BytesIO(data), file_type="stl")
    except Exception as exc:
        raise ImportAssetError(f"Could not parse STL file: {exc}") from exc

    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ImportAssetError("STL file contains no mesh geometry.")
        mesh = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
        assert isinstance(mesh, trimesh.Trimesh)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ImportAssetError("Unsupported STL structure.")

    if len(mesh.faces) == 0:
        raise ImportAssetError("STL file has zero triangles.")

    # Auto-normalize millimeter-scale STLs (> 10m extent) into meters.
    extents = mesh.bounds[1] - mesh.bounds[0]
    if float(np.max(extents)) > 10.0:
        mesh.apply_scale(0.001)

    # Center XY and rest cleanly on z = 0
    cx = 0.5 * (mesh.bounds[0][0] + mesh.bounds[1][0])
    cy = 0.5 * (mesh.bounds[0][1] + mesh.bounds[1][1])
    min_z = float(mesh.bounds[0][2])
    mesh.apply_translation([-cx, -cy, -min_z])

    stl_path = export_dir / f"{slug}.stl"
    stl_path.write_bytes(data)

    meshes_z_up = {slug: mesh}
    materials = {slug: "anodized_aluminum"}
    glb_path = export_dir / f"{slug}.glb"
    _export_baked_glb_from_z_up(meshes_z_up, materials, glb_path, slug)

    report = _build_imported_report(
        scene_name=slug,
        meshes_z_up=meshes_z_up,
        materials=materials,
        source="imported_stl",
    )
    report_path = export_dir / f"{slug}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return _write_manifest(
        export_dir,
        slug=slug,
        scene_name=slug,
        glb=glb_path.name,
        stl=stl_path.name,
        step=None,
        report=report_path.name,
        source="imported_stl",
    )


def _import_step(export_dir: Path, slug: str, data: bytes) -> dict[str, Any]:
    step_path = export_dir / f"{slug}.step"
    step_path.write_bytes(data)
    try:
        imported = b3d.import_step(str(step_path))
        solids = list(imported.solids())
    except Exception as exc:
        step_path.unlink(missing_ok=True)
        raise ImportAssetError(f"Could not parse STEP CAD file: {exc}") from exc

    if not solids:
        step_path.unlink(missing_ok=True)
        raise ImportAssetError("STEP file contains no 3D solids.")

    meshes_z_up: dict[str, trimesh.Trimesh] = {}
    materials: dict[str, str] = {}
    for idx, solid in enumerate(solids):
        part_label = getattr(solid, "label", "") or f"{slug}_part_{idx + 1}"
        if part_label in meshes_z_up:
            part_label = f"{part_label}_{idx + 1}"
        meshes_z_up[part_label] = Shape(solid).to_trimesh()
        materials[part_label] = "brushed_steel"

    # Auto-normalize millimeter-scale STEP files (> 10m) into meters
    all_bb = BoundingBox.merge([BoundingBox.from_trimesh(m) for m in meshes_z_up.values()])
    scale_factor = 0.001 if max(all_bb.size_x, all_bb.size_y, all_bb.size_z) > 10.0 else 1.0
    if scale_factor != 1.0:
        for m in meshes_z_up.values():
            m.apply_scale(scale_factor)
        all_bb = BoundingBox.merge([BoundingBox.from_trimesh(m) for m in meshes_z_up.values()])

    # Rest on z = 0
    if abs(all_bb.min_z) > 1e-6:
        for m in meshes_z_up.values():
            m.apply_translation([0.0, 0.0, -all_bb.min_z])

    glb_path = export_dir / f"{slug}.glb"
    _export_baked_glb_from_z_up(meshes_z_up, materials, glb_path, slug)

    merged = (
        next(iter(meshes_z_up.values()))
        if len(meshes_z_up) == 1
        else trimesh.util.concatenate(list(meshes_z_up.values()))
    )
    assert isinstance(merged, trimesh.Trimesh)
    stl_path = export_dir / f"{slug}.stl"
    raw_stl = merged.export(file_type="stl")
    if isinstance(raw_stl, str):
        stl_path.write_text(raw_stl, encoding="utf-8")
    else:
        stl_path.write_bytes(bytes(raw_stl))

    report = _build_imported_report(
        scene_name=slug,
        meshes_z_up=meshes_z_up,
        materials=materials,
        source="imported_step",
    )
    report_path = export_dir / f"{slug}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return _write_manifest(
        export_dir,
        slug=slug,
        scene_name=slug,
        glb=glb_path.name,
        stl=stl_path.name,
        step=step_path.name,
        report=report_path.name,
        source="imported_step",
    )


def _import_python_scene(export_dir: Path, slug: str, data: bytes) -> dict[str, Any]:
    """Compile an uploaded Intent3D Python scene script directly into export_dir."""
    try:
        source_text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ImportAssetError("Python scene script must be UTF-8 encoded.") from exc

    runner_code = """
import runpy, sys
from pathlib import Path
from intent3d.dsl import Scene

script_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
default_name = sys.argv[3]

latest_p = out_dir / "latest.json"
before_ts = latest_p.stat().st_mtime_ns if latest_p.exists() else 0
ns = runpy.run_path(str(script_path), run_name="__main__")
after_ts = latest_p.stat().st_mtime_ns if latest_p.exists() else 0

if after_ts <= before_ts:
    scenes = [v for v in ns.values() if isinstance(v, Scene)]
    if not scenes:
        for k, v in ns.items():
            if callable(v) and k.startswith("build_"):
                cand = v()
                if isinstance(cand, Scene):
                    scenes.append(cand)
                    break
    if not scenes:
        raise RuntimeError("No Intent3D Scene instance or build_*() factory found in script.")
    target = scenes[-1]
    if not target.name or target.name == "model":
        target.name = default_name
    target.compile(output_dir=out_dir, notify_preview=False)
"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        script_file = tmp_path / f"{slug}.py"
        runner_file = tmp_path / "_runner.py"
        script_file.write_text(source_text, encoding="utf-8")
        runner_file.write_text(runner_code, encoding="utf-8")

        proc = subprocess.run(
            [sys.executable, str(runner_file), str(script_file), str(export_dir.resolve()), slug],
            cwd=str(export_dir.resolve().parent),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
            raise ImportAssetError(f"Scene script compilation failed: {' | '.join(err_tail)}")

    manifest_path = export_dir / "latest.json"
    if not manifest_path.is_file():
        raise ImportAssetError("Scene script ran but did not produce an Intent3D export.")
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    return manifest


def import_asset_bytes(export_dir: Path, filename: str, data: bytes) -> dict[str, Any]:
    """Validate and import a .glb, .stl, .step/.stp, or .py file into the Studio library."""
    if not filename or not filename.strip():
        raise ImportAssetError("Missing filename for import.")
    if not data:
        raise ImportAssetError("Uploaded file is empty.")
    if len(data) > MAX_IMPORT_BYTES:
        raise ImportAssetError(
            f"File exceeds maximum size ({MAX_IMPORT_BYTES // (1024 * 1024)} MB)."
        )

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ImportAssetError(f"Unsupported file format '{ext}'. Supported: {supported}")

    export_dir.mkdir(parents=True, exist_ok=True)
    slug = _sanitize_slug(filename)

    if ext == ".glb":
        return _import_glb(export_dir, slug, data)
    if ext == ".stl":
        return _import_stl(export_dir, slug, data)
    if ext in (".step", ".stp"):
        return _import_step(export_dir, slug, data)
    return _import_python_scene(export_dir, slug, data)
