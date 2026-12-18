"""Phase 1 tests: Real-world constants and B-Rep geometry kernel."""

from __future__ import annotations

import math

import build123d as b3d
import pytest

from intent3d.constants import C
from intent3d.geometry_kernel import GeometryError, Shape


class TestConstants:
    """Verify REQ-CON-01 real-world ergonomic and industrial design constants."""

    def test_minimum_constant_count_and_required_values(self) -> None:
        catalog = C.catalog()
        assert len(catalog) >= 25
        assert C.CHAIR_SEAT_HEIGHT == pytest.approx(0.45)
        assert C.TABLE_HEIGHT == pytest.approx(0.75)
        assert C.DOOR_HEIGHT == pytest.approx(2.10)
        assert C.DOOR_WIDTH == pytest.approx(0.90)
        assert C.HUMAN_GRIP_DIAMETER == pytest.approx(0.032)
        assert C.CUP_WALL_THICKNESS == pytest.approx(0.004)
        assert C.SHEET_METAL_THICKNESS == pytest.approx(0.002)

    def test_unit_helpers_and_search(self) -> None:
        assert C.mm(15) == pytest.approx(0.015)
        assert C.cm(45) == pytest.approx(0.45)
        assert C.inch(1) == pytest.approx(0.0254)
        chair_hits = C.search("chair")
        assert "CHAIR_SEAT_HEIGHT" in chair_hits


class TestPrimitives:
    """Verify REQ-GEO-01 primitives produce valid, closed build123d Solids."""

    def test_box(self) -> None:
        s = Shape.box(width=0.26, depth=0.30, height=0.045)
        assert isinstance(s.solid, b3d.Solid)
        assert s.is_valid
        assert s.volume == pytest.approx(0.26 * 0.30 * 0.045, rel=1e-4)
        bb = s.bbox
        assert bb.size_x == pytest.approx(0.26, abs=1e-5)
        assert bb.size_y == pytest.approx(0.30, abs=1e-5)
        assert bb.size_z == pytest.approx(0.045, abs=1e-5)

    def test_cylinder(self) -> None:
        s = Shape.cylinder(radius=0.04, height=0.10)
        assert isinstance(s.solid, b3d.Solid)
        assert s.is_valid
        assert s.volume == pytest.approx(math.pi * 0.04**2 * 0.10, rel=1e-3)

    def test_sphere(self) -> None:
        s = Shape.sphere(radius=0.05)
        assert isinstance(s.solid, b3d.Solid)
        assert s.is_valid
        assert s.volume == pytest.approx((4.0 / 3.0) * math.pi * 0.05**3, rel=1e-3)

    def test_cone(self) -> None:
        s = Shape.cone(bottom_radius=0.06, top_radius=0.02, height=0.12)
        assert isinstance(s.solid, b3d.Solid)
        assert s.is_valid
        expected = (math.pi * 0.12 / 3.0) * (0.06**2 + 0.06 * 0.02 + 0.02**2)
        assert s.volume == pytest.approx(expected, rel=1e-3)

    def test_pointed_cone(self) -> None:
        s = Shape.cone(bottom_radius=0.05, top_radius=0.0, height=0.10)
        assert isinstance(s.solid, b3d.Solid)
        assert s.is_valid
        assert s.volume == pytest.approx((math.pi * 0.05**2 * 0.10) / 3.0, rel=1e-3)

    def test_revolve_gold_standard_profile(self) -> None:
        profile = [
            (0.0, 0.0),
            (0.042, 0.0),
            (0.045, 0.02),
            (0.038, 0.06),
            (0.0, 0.06),
        ]
        s = Shape.revolve(profile=profile)
        assert isinstance(s.solid, b3d.Solid)
        assert s.is_valid
        assert s.volume > 0
        assert s.bbox.size_z == pytest.approx(0.06, abs=1e-4)
        assert s.bbox.size_x == pytest.approx(0.090, abs=1e-4)

    def test_revolve_auto_closes_open_profile(self) -> None:
        s = Shape.revolve(profile=[(0.03, 0.0), (0.04, 0.05), (0.02, 0.08)])
        assert isinstance(s.solid, b3d.Solid)
        assert s.is_valid
        assert s.volume > 0

    def test_loft_circles_and_rectangles(self) -> None:
        s_circ = Shape.loft(
            sections=[
                {"shape": "circle", "radius": 0.05, "z": 0.0},
                {"shape": "circle", "radius": 0.07, "z": 0.05},
                {"shape": "circle", "radius": 0.03, "z": 0.12},
            ]
        )
        assert isinstance(s_circ.solid, b3d.Solid)
        assert s_circ.is_valid
        assert s_circ.bbox.size_z == pytest.approx(0.12, abs=1e-4)

        s_rect = Shape.loft(
            sections=[
                {"shape": "rect", "width": 0.10, "depth": 0.08, "z": 0.0},
                {"shape": "rect", "width": 0.06, "depth": 0.06, "z": 0.10},
            ]
        )
        assert isinstance(s_rect.solid, b3d.Solid)
        assert s_rect.is_valid
        assert s_rect.volume > 0

    def test_sweep_along_3d_path(self) -> None:
        s = Shape.sweep(
            profile={"shape": "circle", "radius": 0.006},
            path=[(0.0, 0.0, 0.0), (0.0, -0.05, -0.03), (0.0, -0.08, -0.11)],
        )
        assert isinstance(s.solid, b3d.Solid)
        assert s.is_valid
        assert s.volume > 0

    def test_bonus_primitives(self) -> None:
        for shape in [
            Shape.rounded_box(0.10, 0.08, 0.05, radius=0.008),
            Shape.torus(major_radius=0.04, minor_radius=0.008),
            Shape.capsule(radius=0.015, length=0.12),
            Shape.tube(outer_radius=0.03, inner_radius=0.024, height=0.08),
            Shape.prism(sides=6, radius=0.03, height=0.04),
            Shape.stadium(width=0.10, depth=0.04, height=0.02),
            Shape.extrude_polygon(
                points=[(-0.04, 0.0), (0.04, 0.0), (0.02, 0.06), (-0.02, 0.06)],
                height=0.03,
            ),
            Shape.pipe(
                path=[(0.0, 0.0, 0.0), (0.0, -0.04, -0.04), (0.0, -0.06, -0.10)],
                radius=0.005,
            ),
        ]:
            assert isinstance(shape.solid, b3d.Solid)
            assert shape.is_valid
            assert shape.volume > 0

    def test_invalid_dimensions_raise_geometry_error(self) -> None:
        with pytest.raises(GeometryError):
            Shape.box(width=-0.1, depth=0.1, height=0.1)
        with pytest.raises(GeometryError):
            Shape.cylinder(radius=0.0, height=0.1)


class TestShellAndBooleans:
    """Verify REQ-GEO-02 shelling and REQ-GEO-03 boolean operations."""

    def test_cylinder_shell_cup(self) -> None:
        outer = Shape.cylinder(radius=0.036, height=0.085)
        cup = outer.shell(thickness=C.CUP_WALL_THICKNESS, open_face="top")
        assert isinstance(cup.solid, b3d.Solid)
        assert cup.is_valid
        # Volume must equal outer cylinder minus inner cavity cylinder
        r_in = 0.036 - C.CUP_WALL_THICKNESS
        h_in = 0.085 - C.CUP_WALL_THICKNESS
        expected = math.pi * 0.036**2 * 0.085 - math.pi * r_in**2 * h_in
        assert cup.volume == pytest.approx(expected, rel=0.03)
        # Ensure original shape was not mutated
        assert outer.volume > cup.volume * 2.0

    def test_box_shell_faces(self) -> None:
        for face in ("top", "bottom", "front", "back", "left", "right"):
            shelled = Shape.box(0.10, 0.10, 0.08).shell(thickness=0.005, open_face=face)
            assert isinstance(shelled.solid, b3d.Solid)
            assert shelled.is_valid
            assert 0.0 < shelled.volume < 0.10 * 0.10 * 0.08

    def test_booleans_and_operators(self) -> None:
        a = Shape.box(0.10, 0.10, 0.10)
        b = Shape.box(0.10, 0.10, 0.10).translate(0.05, 0.0, 0.0)

        u = a.union(b)
        assert u.is_valid
        assert u.volume == pytest.approx(0.15 * 0.10 * 0.10, rel=1e-3)
        assert (a + b).volume == pytest.approx(u.volume, rel=1e-3)

        sub = a.subtract(b)
        assert sub.is_valid
        assert sub.volume == pytest.approx(0.05 * 0.10 * 0.10, rel=1e-3)
        assert (a - b).volume == pytest.approx(sub.volume, rel=1e-3)

        inter = a.intersect(b)
        assert inter.is_valid
        assert inter.volume == pytest.approx(0.05 * 0.10 * 0.10, rel=1e-3)
        assert (a & b).volume == pytest.approx(inter.volume, rel=1e-3)

    def test_failed_boolean_raises_geometry_error_with_part_name(self) -> None:
        a = Shape.box(0.05, 0.05, 0.05)
        b = Shape.box(0.10, 0.10, 0.10)
        with pytest.raises(GeometryError) as exc_info:
            a.subtract(b, part_name="small_bracket")
        assert "small_bracket" in str(exc_info.value)

    def test_cut_hole(self) -> None:
        plate = Shape.box(0.10, 0.10, 0.02)
        drilled = plate.cut_hole(diameter=0.02, depth=0.02, face="top")
        assert drilled.is_valid
        expected = 0.10 * 0.10 * 0.02 - math.pi * 0.01**2 * 0.02
        assert drilled.volume == pytest.approx(expected, rel=1e-2)


class TestStructuralOperators:
    """Verify REQ-GEO-04 mirror, linear_array, and radial_array operators."""

    def test_mirror(self) -> None:
        leg = Shape.box(0.03, 0.03, 0.40).translate(0.20, 0.0, 0.0)
        pair = leg.mirror(axis="X")
        assert pair.is_valid
        assert pair.volume == pytest.approx(leg.volume * 2.0, rel=1e-3)
        assert pair.bbox.min_x == pytest.approx(-0.215, abs=1e-4)
        assert pair.bbox.max_x == pytest.approx(0.215, abs=1e-4)

    def test_linear_array(self) -> None:
        slat = Shape.box(0.01, 0.10, 0.005)
        grate = slat.linear_array(count=5, spacing=0.02, axis="X")
        assert grate.is_valid
        assert grate.volume == pytest.approx(slat.volume * 5.0, rel=1e-3)
        assert grate.bbox.size_x == pytest.approx(4 * 0.02 + 0.01, abs=1e-4)

    def test_radial_array(self) -> None:
        bolt = Shape.cylinder(radius=0.005, height=0.015)
        ring = bolt.radial_array(count=6, radius=0.04, axis="Z")
        assert ring.is_valid
        assert ring.volume == pytest.approx(bolt.volume * 6.0, rel=1e-3)
        assert ring.bbox.size_x == pytest.approx(0.09, abs=1e-3)
        expected_y = 2.0 * (0.04 * math.sin(math.pi / 3.0) + 0.005)
        assert ring.bbox.size_y == pytest.approx(expected_y, abs=1e-3)

        quad = bolt.radial_array(count=4, radius=0.04, axis="Z")
        assert quad.bbox.size_x == pytest.approx(0.09, abs=1e-3)
        assert quad.bbox.size_y == pytest.approx(0.09, abs=1e-3)
