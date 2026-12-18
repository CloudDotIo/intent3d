"""Multi-format export pipeline (.glb, .stl, .step, report.json) with live studio notification."""

from __future__ import annotations

import json
import logging
import math
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import build123d as b3d
import numpy as np
import trimesh

from intent3d.dsl import Scene
from intent3d.finisher import AutoFinisher, CompileReport, FinishedPart
from intent3d.materials import bake_assembly, get_material

logger = logging.getLogger(__name__)

# Right-handed rotation Rx(-90 deg) converting CAD Z-up (+X right, -Y front, +Z up)
# into glTF Y-up (+X right, +Y up, +Z front) while preserving triangle winding & normals.
_CAD_TO_GLTF_MATRIX = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass
class CompileResult:
    """Artifacts and diagnostics produced by Scene.compile()."""

    scene_name: str
    report: CompileReport
    glb_path: Path | None
    stl_path: Path | None
    step_path: Path | None
    report_path: Path
    notified_preview: bool = False


def _export_glb(
    finished_parts: dict[str, FinishedPart],
    output_path: Path,
    scene_name: str,
) -> Path:
    """Bake PBR materials, convert Z-up -> glTF Y-up, and write a binary .glb scene."""
    render_meshes = {name: fp.mesh for name, fp in finished_parts.items()}
    materials = {name: fp.material for name, fp in finished_parts.items()}
    baked = bake_assembly(render_meshes, materials)

    gltf_scene = trimesh.Scene()
    gltf_scene.metadata["generator"] = "Intent3D"
    gltf_scene.metadata["scene_name"] = scene_name

    rot = _CAD_TO_GLTF_MATRIX[:3, :3]
    for name, baked_mesh in baked.items():
        # Transform baked vertices & normals cleanly from CAD Z-up into glTF Y-up
        # while preserving TextureVisuals.vertex_attributes["color"] (trimesh copy drops it).
        verts = np.asarray(baked_mesh.vertices, dtype=np.float64)
        if len(verts) > 0:
            saved_normals = (
                np.asarray(baked_mesh._cache.cache["vertex_normals"], dtype=np.float64)
                if "vertex_normals" in baked_mesh._cache.cache
                else None
            )
            visual = baked_mesh.visual
            saved_color = (
                visual.vertex_attributes.get("color")
                if isinstance(visual, trimesh.visual.TextureVisuals)
                else None
            )
            baked_mesh.vertices = verts @ rot.T
            if saved_normals is not None:
                baked_mesh._cache.cache["vertex_normals"] = saved_normals @ rot.T
            if saved_color is not None and isinstance(visual, trimesh.visual.TextureVisuals):
                visual.vertex_attributes["color"] = saved_color
        gltf_scene.add_geometry(baked_mesh, node_name=name, geom_name=name)

    raw_glb = gltf_scene.export(file_type="glb", include_normals=True)
    if not isinstance(raw_glb, (bytes, bytearray)) or len(raw_glb) == 0:
        raise RuntimeError(f"GLB export produced empty buffer for scene '{scene_name}'.")
    output_path.write_bytes(bytes(raw_glb))
    return output_path


def _export_stl(finished_parts: dict[str, FinishedPart], output_path: Path) -> Path:
    """Merge all watertight analysis meshes and write a binary .stl file (Z-up in meters)."""
    meshes = [
        fp.analysis_mesh.copy() for fp in finished_parts.values() if len(fp.analysis_mesh.faces) > 0
    ]
    if not meshes:
        raise RuntimeError("Cannot export STL: scene contains no mesh geometry.")
    merged = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
    assert isinstance(merged, trimesh.Trimesh)
    raw_stl = merged.export(file_type="stl")
    if isinstance(raw_stl, str):
        output_path.write_text(raw_stl, encoding="utf-8")
    else:
        output_path.write_bytes(bytes(raw_stl))
    return output_path


def _export_step(
    finished_parts: dict[str, FinishedPart],
    output_path: Path,
    scene_name: str,
) -> Path:
    """Export all B-Rep parts as a named, color-coded OpenCASCADE STEP assembly."""
    children: list[b3d.Shape] = []
    for name, fp in finished_parts.items():
        if fp.shape.brep is None:
            logger.warning(
                "Part '%s' uses mesh boolean fallback and cannot be included as B-Rep in STEP.",
                name,
            )
            continue
        preset = get_material(fp.material)
        r, g, b, a = preset.base_color
        color = b3d.Color(r, g, b, a)
        brep_copy = fp.shape.brep.moved(b3d.Location((0.0, 0.0, 0.0)))
        brep_copy.label = name
        brep_copy.color = color
        children.append(brep_copy)

    if not children:
        raise RuntimeError("Cannot export STEP: no B-Rep solids available in scene.")

    assembly = b3d.Compound(label=scene_name, children=children)
    b3d.export_step(assembly, str(output_path))
    return output_path


def _notify_preview_server(preview_url: str, payload: Mapping[str, object]) -> bool:
    """Best-effort HTTP POST notification to trigger WebSocket reload in Studio Preview."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        preview_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=0.6) as resp:
            return int(resp.status) < 400
    except (urllib.error.URLError, TimeoutError, OSError):
        # Preview server is optional during headless CLI builds; log at debug level only.
        logger.debug("Studio preview server not reachable at %s (offline build).", preview_url)
        return False


def compile_scene(
    scene: Scene,
    *,
    output_dir: Path = Path("exports"),
    export_glb: bool = True,
    export_stl: bool = True,
    export_step: bool = True,
    notify_preview: bool = True,
    preview_url: str = "http://127.0.0.1:8765/api/notify",
) -> CompileResult:
    """Execute full Intent3D compiler pipeline: solve -> auto-finish -> bake -> export -> notify."""
    if not scene.parts:
        raise ValueError(f"Scene '{scene.name}' has no parts to compile.")

    # Validate all referenced material names upfront before heavy B-Rep work
    for part in scene.parts.values():
        get_material(part.material)

    output_dir.mkdir(parents=True, exist_ok=True)
    finish_result = AutoFinisher().run(scene)

    safe_name = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in scene.name)
    if not safe_name:
        safe_name = "model"

    glb_path: Path | None = None
    stl_path: Path | None = None
    step_path: Path | None = None

    if export_glb:
        glb_path = _export_glb(finish_result.parts, output_dir / f"{safe_name}.glb", scene.name)
    if export_stl:
        stl_path = _export_stl(finish_result.parts, output_dir / f"{safe_name}.stl")
    if export_step:
        step_path = _export_step(finish_result.parts, output_dir / f"{safe_name}.step", scene.name)

    report_path = output_dir / f"{safe_name}_report.json"
    report_json = finish_result.report.to_json(indent=2)
    report_path.write_text(report_json, encoding="utf-8")

    # Write a latest manifest pointer so preview server always resolves the freshest compile cleanly
    latest_manifest = {
        "scene_name": scene.name,
        "slug": safe_name,
        "timestamp": datetime.now(UTC).isoformat(),
        "glb": glb_path.name if glb_path else None,
        "stl": stl_path.name if stl_path else None,
        "step": step_path.name if step_path else None,
        "report": report_path.name,
    }
    (output_dir / "latest.json").write_text(
        json.dumps(latest_manifest, indent=2),
        encoding="utf-8",
    )

    notified = False
    if notify_preview:
        notified = _notify_preview_server(preview_url, latest_manifest)

    if math.isnan(finish_result.report.total_mass_kg):
        logger.warning("Compiled mass was NaN for scene '%s'.", scene.name)

    return CompileResult(
        scene_name=scene.name,
        report=finish_result.report,
        glb_path=glb_path,
        stl_path=stl_path,
        step_path=step_path,
        report_path=report_path,
        notified_preview=notified,
    )
