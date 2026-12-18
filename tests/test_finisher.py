"""Phase 3 tests: Auto-fillet fallback, shadow gaps, floating, collision, and stability checks."""

from __future__ import annotations

import json

import pytest

from intent3d import Scene, Shape
from intent3d.finisher import AutoFinisher, CompileReport, default_fillet_radius


class TestAutoFillet:
    """Verify REQ-FIN-01 material radii and REQ-FIN-02 crash-proof radius fallback."""

    def test_material_category_default_radii(self) -> None:
        assert default_fillet_radius("brushed_steel") == pytest.approx(0.0008)
        assert default_fillet_radius("oak_wood") == pytest.approx(0.0025)
        assert default_fillet_radius("matte_plastic") == pytest.approx(0.0015)
        assert default_fillet_radius("ceramic_white") == pytest.approx(0.0020)

    def test_auto_fillet_smooths_edges_and_reduces_volume_slightly(self) -> None:
        raw_box = Shape.box(0.10, 0.10, 0.10)
        scene = Scene("fillet_clean", auto_fillet=True, shadow_gap=0.0)
        cube = scene.add("cube", raw_box, material="oak_wood")
        scene.ground(cube)

        res = AutoFinisher().run(scene)
        assert res.report.fillet_warnings == []
        # Filleted cube has slightly smaller volume than sharp cube
        assert 0.95 * raw_box.volume < res.parts["cube"].shape.volume < raw_box.volume

    def test_impossible_fillet_radius_falls_back_without_crashing(self) -> None:
        """REQ-FIN-02: Deliberately excessive radius must never crash the build."""
        scene = Scene("fillet_fallback", auto_fillet=True, shadow_gap=0.0)
        thin_plate = scene.add(
            "thin_plate",
            Shape.box(0.08, 0.08, 0.004),
            material="oak_wood",
            fillet_radius=0.25,  # 250mm fillet on a 4mm thick plate!
        )
        scene.ground(thin_plate)

        res = AutoFinisher().run(scene)
        assert res.parts["thin_plate"].mesh.is_watertight
        assert res.parts["thin_plate"].shape.is_valid
        assert len(res.report.fillet_warnings) == 1
        warn = res.report.fillet_warnings[0]
        assert warn.part_name == "thin_plate"
        assert warn.requested_radius_m == pytest.approx(0.25)
        assert warn.status in ("reduced_radius", "partial_edges", "skipped")


class TestPhysicsDiagnostics:
    """Verify REQ-FIN-03 shadow gaps and REQ-FIN-04 floating, collision, and stability checks."""

    def test_detects_intentionally_floating_part(self) -> None:
        scene = Scene("floating_check", auto_fillet=False, shadow_gap=0.0)
        base = scene.add("base", Shape.box(0.20, 0.20, 0.04), material="brushed_steel")
        hover = scene.add("hover_cube", Shape.box(0.05, 0.05, 0.05), material="ceramic_white")
        scene.ground(base)
        # Deliberately leave a 20mm air gap (> 2mm tolerance)
        scene.dock(hover.socket("bottom"), base.socket("top"), offset=(0.0, 0.0, 0.02))

        res = AutoFinisher().run(scene)
        assert "hover_cube" in res.report.floating_parts
        assert "base" not in res.report.floating_parts
        assert any("hover_cube" in tip for tip in res.report.suggestions)

    def test_detects_two_touching_midair_parts_as_floating(self) -> None:
        scene = Scene("midair_cluster", auto_fillet=False, shadow_gap=0.0)
        base = scene.add("base", Shape.box(0.20, 0.20, 0.04), material="brushed_steel")
        a = scene.add("float_a", Shape.box(0.04, 0.04, 0.04), material="oak_wood")
        b = scene.add("float_b", Shape.box(0.04, 0.04, 0.04), material="oak_wood")
        scene.ground(base)
        scene.dock(a.socket("bottom"), base.socket("top"), offset=(0.0, 0.0, 0.05))
        scene.dock(b.socket("bottom"), a.socket("top"))

        res = AutoFinisher().run(scene)
        assert set(res.report.floating_parts) == {"float_a", "float_b"}

    def test_stability_stable_vs_tipping_object(self) -> None:
        # Stable centered tower
        stable_scene = Scene("stable_tower", auto_fillet=False, shadow_gap=0.0)
        s_base = stable_scene.add("base", Shape.box(0.24, 0.24, 0.04), material="brushed_steel")
        s_top = stable_scene.add("top", Shape.box(0.10, 0.10, 0.20), material="oak_wood")
        stable_scene.ground(s_base)
        stable_scene.dock(s_top.socket("bottom"), s_base.socket("top"))
        s_res = AutoFinisher().run(stable_scene)
        assert s_res.report.is_stable is True
        assert s_res.report.stability_margin_m > 0.05
        assert s_res.report.floating_parts == []
        assert s_res.report.unintended_collisions == []

        # Unstable cantilevered heavy block overhanging far beyond narrow foot
        tipping_scene = Scene("tipping_cantilever", auto_fillet=False, shadow_gap=0.0)
        t_foot = tipping_scene.add("foot", Shape.box(0.06, 0.06, 0.05), material="oak_wood")
        t_weight = tipping_scene.add(
            "heavy_overhang",
            Shape.box(0.30, 0.06, 0.06),
            material="brushed_steel",
        )
        tipping_scene.ground(t_foot)
        # Overhang shifts COM far past foot edge (+0.12m past center on 0.03m half-width foot)
        tipping_scene.dock(
            t_weight.socket("bottom_left"),
            t_foot.socket("top_left"),
            offset=(0.02, 0.0, 0.0),
        )
        t_res = AutoFinisher().run(tipping_scene)
        assert t_res.report.is_stable is False
        assert t_res.report.stability_margin_m < 0.0

    def test_detects_unintended_volumetric_collision(self) -> None:
        scene = Scene("collision_test", auto_fillet=False, shadow_gap=0.0)
        a = scene.add("block_a", Shape.box(0.10, 0.10, 0.10), material="brushed_steel")
        b = scene.add("block_b", Shape.box(0.10, 0.10, 0.10), material="matte_plastic")
        scene.ground(a)
        # Overlap by 3cm along X
        scene.dock(b.socket("left"), a.socket("right"), offset=(-0.03, 0.0, 0.0))

        res = AutoFinisher().run(scene)
        assert len(res.report.unintended_collisions) == 1
        col = res.report.unintended_collisions[0]
        assert {col.part_a, col.part_b} == {"block_a", "block_b"}
        assert col.overlap_volume_cm3 == pytest.approx(300.0, rel=0.05)

    def test_shadow_gap_applied_only_between_different_materials(self) -> None:
        scene = Scene("shadow_gap_test", auto_fillet=False, shadow_gap=0.002)
        base = scene.add("base", Shape.box(0.20, 0.20, 0.05), material="brushed_steel")
        upper = scene.add("upper", Shape.box(0.15, 0.15, 0.10), material="matte_black_metal")
        same = scene.add("same_mat", Shape.box(0.08, 0.08, 0.04), material="matte_black_metal")
        scene.ground(base)
        scene.dock(upper.socket("bottom"), base.socket("top"))
        scene.dock(same.socket("bottom"), upper.socket("top"))

        res = AutoFinisher().run(scene)
        assert res.report.shadow_gaps_applied == 1
        assert res.report.floating_parts == []
        # Render mesh of upper has recessed bottom above base top by ~shadow_gap
        base_top = float(res.parts["base"].mesh.bounds[1][2])
        upper_bot = float(res.parts["upper"].mesh.bounds[0][2])
        assert upper_bot - base_top == pytest.approx(0.002, abs=1e-4)

    def test_report_is_json_serializable(self) -> None:
        scene = Scene("json_report", auto_fillet=True, shadow_gap=0.0015)
        base = scene.add("base", Shape.box(0.20, 0.20, 0.05), material="brushed_steel")
        scene.ground(base)

        res = AutoFinisher().run(scene)
        assert isinstance(res.report, CompileReport)
        parsed = json.loads(res.report.to_json())
        assert parsed["scene_name"] == "json_report"
        assert parsed["is_stable"] is True
        assert parsed["floating_parts"] == []
        assert set(parsed["overall_bbox_m"].keys()) == {"width", "depth", "height"}
