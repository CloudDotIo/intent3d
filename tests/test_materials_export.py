"""Phase 4 tests: PBR catalog, Triplanar UVs, Vertex-AO/Curvature, and multi-format export."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import trimesh

from intent3d import (
    MATERIAL_PRESETS,
    C,
    MaterialPreset,
    Scene,
    Shape,
    get_material,
    register_material,
)

REQUIRED_PRESETS = {
    "brushed_steel",
    "chrome",
    "matte_black_metal",
    "anodized_aluminum",
    "oak_wood",
    "walnut_wood",
    "matte_plastic",
    "glossy_plastic",
    "ceramic_white",
    "concrete",
    "glass",
    "leather_brown",
    "rubber_matte",
    "brass",
    "fabric_gray",
}


def _parse_glb_json(glb_path: Path) -> dict[str, object]:
    """Read and parse the JSON header chunk of a binary glTF 2.0 (.glb) file."""
    data = glb_path.read_bytes()
    magic, version, total_len, chunk_len, chunk_type = struct.unpack("<4sIIII", data[:20])
    assert magic == b"glTF"
    assert version == 2
    assert total_len == len(data)
    assert chunk_type == 0x4E4F534A  # ASCII "JSON"
    return json.loads(data[20 : 20 + chunk_len].decode("utf-8"))  # type: ignore[no-any-return]


class TestMaterialCatalog:
    """Verify REQ-MAT-01 required PBR presets and custom material registration."""

    def test_all_15_required_presets_exist(self) -> None:
        assert len(MATERIAL_PRESETS) >= 15
        assert REQUIRED_PRESETS.issubset(set(MATERIAL_PRESETS.keys()))
        for name in REQUIRED_PRESETS:
            preset = get_material(name)
            assert 0.0 <= preset.metallic <= 1.0
            assert 0.0 <= preset.roughness <= 1.0
            assert len(preset.base_color) == 4

    def test_unknown_material_raises_helpful_error(self) -> None:
        with pytest.raises(KeyError) as exc:
            get_material("unobtanium_9000")
        assert "brushed_steel" in str(exc.value)

    def test_custom_material_registration(self) -> None:
        custom = MaterialPreset(
            name="test_cobalt_enamel",
            category="ceramic",
            base_color=(0.12, 0.25, 0.65, 1.0),
            metallic=0.1,
            roughness=0.18,
        )
        register_material(custom)
        assert get_material("test_cobalt_enamel") == custom


class TestZeroUVBakerAndExporter:
    """Verify REQ-MAT-02 and REQ-EXP-01 end-to-end multi-material export and reload."""

    def test_multi_material_export_glb_stl_step_and_report(self, tmp_path: Path) -> None:
        scene = Scene("studio_pedestal", auto_fillet=True, shadow_gap=0.0015)
        plinth = scene.add(
            "plinth",
            Shape.box(width=0.24, depth=0.20, height=0.05),
            material="brushed_steel",
        )
        column = scene.add(
            "column",
            Shape.cylinder(radius=0.045, height=0.30),
            material="oak_wood",
        )
        bowl = scene.add(
            "bowl",
            Shape.cylinder(radius=0.06, height=0.07).shell(
                thickness=C.CUP_WALL_THICKNESS,
                open_face="top",
            ),
            material="ceramic_white",
        )
        accent = scene.add(
            "ring",
            Shape.torus(major_radius=0.048, minor_radius=0.006),
            material="chrome",
        )

        scene.ground(plinth)
        scene.dock(column.socket("bottom"), plinth.socket("top"))
        scene.dock(bowl.socket("bottom"), column.socket("top"))
        scene.dock(accent.socket("center"), column.socket("top"), offset=(0.0, 0.0, -0.02))

        result = scene.compile(output_dir=tmp_path, notify_preview=False)

        assert result.report.is_stable is True
        assert result.report.floating_parts == []
        assert result.glb_path is not None and result.glb_path.exists()
        assert result.stl_path is not None and result.stl_path.exists()
        assert result.step_path is not None and result.step_path.exists()
        assert result.report_path.exists()

        assert result.glb_path.stat().st_size > 1000
        assert result.stl_path.stat().st_size > 1000
        assert result.step_path.stat().st_size > 1000

        # 1. Inspect raw glTF 2.0 header for NORMAL, TEXCOORD_0, COLOR_0, and PBR materials
        gltf_json = _parse_glb_json(result.glb_path)
        meshes = gltf_json["meshes"]
        assert isinstance(meshes, list) and len(meshes) == 4
        for mesh_entry in meshes:
            attrs = mesh_entry["primitives"][0]["attributes"]
            assert "POSITION" in attrs
            assert "NORMAL" in attrs
            assert "TEXCOORD_0" in attrs
            assert "COLOR_0" in attrs

        materials = gltf_json["materials"]
        assert isinstance(materials, list) and len(materials) == 4
        mat_names = {m["name"] for m in materials}
        assert mat_names == {"brushed_steel", "oak_wood", "ceramic_white", "chrome"}

        # 2. Reload GLB with trimesh and verify UVs, materials, and Y-up orientation!
        loaded_scene = trimesh.load(result.glb_path)
        assert isinstance(loaded_scene, trimesh.Scene)
        assert len(loaded_scene.geometry) == 4

        for geom in loaded_scene.geometry.values():
            assert isinstance(geom, trimesh.Trimesh)
            assert len(geom.vertices) > 0
            assert len(geom.faces) > 0
            assert hasattr(geom.visual, "uv") and geom.visual.uv is not None
            assert len(geom.visual.uv) == len(geom.vertices)
            # UVs should span non-zero real-world scale range
            uv_span = np.ptp(geom.visual.uv, axis=0)
            assert float(np.max(uv_span)) > 0.05

        # Total CAD height = 0.05 + 0.30 + 0.07 = 0.42m along Z -> MUST be along +Y in glTF!
        bounds = loaded_scene.bounds
        assert bounds[0][1] == pytest.approx(0.0, abs=0.002)
        assert bounds[1][1] == pytest.approx(0.42, abs=0.005)
        # CAD width = 0.24m along X -> stays X in glTF
        assert (bounds[1][0] - bounds[0][0]) == pytest.approx(0.24, abs=0.004)
        # CAD depth = 0.20m along Y -> maps to Z in glTF
        assert (bounds[1][2] - bounds[0][2]) == pytest.approx(0.20, abs=0.004)

        # 3. Reload STL and verify geometry
        stl_mesh = trimesh.load(result.stl_path)
        assert isinstance(stl_mesh, trimesh.Trimesh)
        assert len(stl_mesh.faces) > 100
        assert stl_mesh.is_watertight

        # 4. Verify STEP CAD text header & named entities
        step_text = result.step_path.read_text(encoding="utf-8", errors="ignore")
        assert "ISO-10303-21;" in step_text
        assert "plinth" in step_text

        # 5. Verify report JSON & latest manifest
        rep = json.loads(result.report_path.read_text(encoding="utf-8"))
        assert rep["scene_name"] == "studio_pedestal"
        assert rep["is_stable"] is True
        assert rep["floating_parts"] == []
        latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
        assert latest["glb"] == "studio_pedestal.glb"
