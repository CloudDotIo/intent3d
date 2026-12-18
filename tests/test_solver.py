"""Phase 2 tests: Semantic sockets, topological constraint solver, and declarative DSL."""

from __future__ import annotations

import math

import pytest

from intent3d import C, CyclicConstraintError, Scene, Shape
from intent3d.solver import ConstraintError


class TestSockets:
    """Verify REQ-SOL-01 automatic standard, corner, surface, and custom sockets."""

    def test_standard_sockets_and_aliases(self) -> None:
        scene = Scene("socket_test")
        box = scene.add("block", Shape.box(width=0.40, depth=0.20, height=0.10))

        assert box.socket("center").position == pytest.approx((0.0, 0.0, 0.0))
        assert box.socket("top").position == pytest.approx((0.0, 0.0, 0.05))
        assert box.socket("bottom").position == pytest.approx((0.0, 0.0, -0.05))
        assert box.socket("front").position == pytest.approx((0.0, -0.10, 0.0))
        assert box.socket("back").position == pytest.approx((0.0, 0.10, 0.0))
        assert box.socket("left").position == pytest.approx((-0.20, 0.0, 0.0))
        assert box.socket("right").position == pytest.approx((0.20, 0.0, 0.0))

        assert box.socket("top_front").position == pytest.approx((0.0, -0.10, 0.05))
        assert box.socket("front_top").position == pytest.approx((0.0, -0.10, 0.05))
        assert box.socket("bottom_back").position == pytest.approx((0.0, 0.10, -0.05))
        assert box.socket("bottom_front").position == pytest.approx((0.0, -0.10, -0.05))

    def test_bottom_corner_with_inset_and_surface_sockets(self) -> None:
        scene = Scene("corner_test")
        seat = scene.add("seat", Shape.box(width=0.50, depth=0.50, height=0.04))

        fl = seat.bottom_corner("front_left", inset=0.05)
        br = seat.bottom_corner("br", inset=(0.04, 0.06))
        assert fl.position == pytest.approx((-0.20, -0.20, -0.02))
        assert fl.normal == pytest.approx((0.0, 0.0, -1.0))
        assert br.position == pytest.approx((0.21, 0.19, -0.02))

        front_gauge = seat.surface("front", u=0.75, v=0.5)
        assert front_gauge.position == pytest.approx((0.125, -0.25, 0.0))
        assert front_gauge.normal == pytest.approx((0.0, -1.0, 0.0))

    def test_custom_socket(self) -> None:
        scene = Scene("custom_sock")
        body = scene.add("body", Shape.box(0.20, 0.20, 0.20))
        body.add_socket("spout_mount", (0.0, -0.10, 0.04), normal=(0.0, -1.0, 0.0))
        assert body.socket("spout_mount").position == pytest.approx((0.0, -0.10, 0.04))


class TestConstraintSolver:
    """Verify REQ-SOL-02..05 ground, chained dock, align, fit_between, and cycle detection."""

    def test_ground_sets_min_z_exactly_zero(self) -> None:
        scene = Scene("ground_test")
        base = scene.add("base", Shape.box(0.30, 0.30, 0.06))
        scene.ground(base)
        scene.solve()
        assert base.bbox.min_z == pytest.approx(0.0, abs=1e-7)
        assert base.bbox.max_z == pytest.approx(0.06, abs=1e-7)

    def test_gold_standard_chained_dock_out_of_order(self) -> None:
        """Constraints declared out of dependency order must still resolve topologically."""
        scene = Scene("espresso_chain")
        base = scene.add("drip_tray", Shape.box(width=0.26, depth=0.30, height=0.045))
        body = scene.add("main_body", Shape.box(width=0.26, depth=0.20, height=0.32))
        group_head = scene.add(
            "group_head",
            Shape.revolve(
                profile=[(0.0, 0.0), (0.042, 0.0), (0.045, 0.02), (0.038, 0.06), (0.0, 0.06)]
            ),
        )
        mug = scene.add(
            "cup",
            Shape.cylinder(radius=0.036, height=0.085).shell(
                thickness=C.CUP_WALL_THICKNESS,
                open_face="top",
            ),
        )

        # Intentionally register child docks BEFORE grounding base to prove topological sort
        scene.dock(group_head.socket("back"), body.socket("front"), offset=(0.0, 0.0, 0.06))
        scene.dock(mug.socket("bottom"), base.socket("top_front"), offset=(0.0, 0.04, 0.0))
        scene.dock(body.socket("bottom_back"), base.socket("top_back"))
        scene.ground(base)

        scene.solve()

        assert base.bbox.min_z == pytest.approx(0.0, abs=1e-6)
        assert body.bbox.min_z == pytest.approx(0.045, abs=1e-6)
        assert body.bbox.max_y == pytest.approx(base.bbox.max_y, abs=1e-6)
        assert group_head.bbox.max_y == pytest.approx(body.bbox.min_y, abs=1e-5)
        assert group_head.bbox.center[2] == pytest.approx(body.bbox.center[2] + 0.06, abs=1e-5)
        assert mug.bbox.min_z == pytest.approx(0.045, abs=1e-6)
        assert mug.bbox.center[1] == pytest.approx(base.bbox.min_y + 0.04, abs=1e-6)

    def test_dock_with_normal_alignment(self) -> None:
        scene = Scene("align_norm")
        wall = scene.add("wall", Shape.box(0.20, 0.04, 0.20))
        peg = scene.add("peg", Shape.cylinder(radius=0.01, height=0.08))
        scene.ground(wall)
        # Peg's bottom normal is (0, 0, -1); wall's front normal is (0, -1, 0).
        # Face-to-face mating aligns peg.bottom normal to -wall.front = (0, +1, 0),
        # so peg sticks straight out forward along -Y.
        scene.dock(peg.socket("bottom"), wall.socket("front"), align_normal=True)
        scene.solve()

        assert peg.bbox.max_y == pytest.approx(wall.bbox.min_y, abs=1e-5)
        assert peg.bbox.size_y == pytest.approx(0.08, abs=1e-4)

    def test_align_and_place_on_and_stack(self) -> None:
        scene = Scene("helpers")
        p1 = scene.add("p1", Shape.box(0.20, 0.20, 0.05))
        p2 = scene.add("p2", Shape.box(0.10, 0.10, 0.05))
        p3 = scene.add("p3", Shape.box(0.06, 0.06, 0.04))
        badge = scene.add("badge", Shape.box(0.02, 0.005, 0.02))

        scene.ground(p1).stack(p1, p2, p3).place_on(badge, p2, face="front", u=0.5, v=0.5)
        scene.solve()

        assert p1.bbox.min_z == pytest.approx(0.0, abs=1e-6)
        assert p2.bbox.min_z == pytest.approx(0.05, abs=1e-6)
        assert p3.bbox.min_z == pytest.approx(0.10, abs=1e-6)
        assert badge.bbox.max_y == pytest.approx(p2.bbox.min_y, abs=1e-6)

    def test_fit_between_horizontal_and_diagonal(self) -> None:
        scene = Scene("fit_test")
        left_post = scene.add("left_post", Shape.box(0.04, 0.04, 0.40))
        right_post = scene.add("right_post", Shape.box(0.04, 0.04, 0.40))
        bar = scene.add("crossbar", Shape.cylinder(radius=0.01, height=0.10))
        diag = scene.add("brace", Shape.cylinder(radius=0.008, height=0.10))

        scene.ground(left_post)
        scene.dock(right_post.socket("left"), left_post.socket("right"), offset=(0.30, 0.0, 0.0))
        scene.fit_between(bar, left_post.socket("right"), right_post.socket("left"))
        scene.fit_between(diag, left_post.socket("bottom_right"), right_post.socket("top_left"))

        scene.solve()

        # Horizontal bar spans exactly 0.30m between left_post.right and right_post.left
        assert bar.bbox.min_x == pytest.approx(left_post.bbox.max_x, abs=1e-4)
        assert bar.bbox.max_x == pytest.approx(right_post.bbox.min_x, abs=1e-4)
        assert bar.bbox.size_z == pytest.approx(0.02, abs=1e-3)  # cross-section radius preserved

        # Diagonal brace midpoint matches exact midpoint of endpoints
        pa = left_post.world_socket("bottom_right").position
        pb = right_post.world_socket("top_left").position
        expected_mid = (0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2]))
        assert diag.bbox.center == pytest.approx(expected_mid, abs=1e-4)
        expected_len = math.dist(pa, pb)
        assert diag.active_shape.volume == pytest.approx(
            math.pi * 0.008**2 * expected_len, rel=0.02
        )

    def test_cyclic_constraints_raise_with_part_names(self) -> None:
        # 2-part cycle
        s2 = Scene("cycle2")
        a = s2.add("part_a", Shape.box(0.1, 0.1, 0.1))
        b = s2.add("part_b", Shape.box(0.1, 0.1, 0.1))
        s2.dock(a.socket("bottom"), b.socket("top"))
        s2.dock(b.socket("bottom"), a.socket("top"))
        with pytest.raises(CyclicConstraintError) as exc2:
            s2.solve()
        assert "part_a" in str(exc2.value)
        assert "part_b" in str(exc2.value)

        # 3-part cycle
        s3 = Scene("cycle3")
        x = s3.add("alpha", Shape.box(0.1, 0.1, 0.1))
        y = s3.add("beta", Shape.box(0.1, 0.1, 0.1))
        z = s3.add("gamma", Shape.box(0.1, 0.1, 0.1))
        s3.dock(x.socket("bottom"), y.socket("top"))
        s3.dock(y.socket("bottom"), z.socket("top"))
        s3.dock(z.socket("bottom"), x.socket("top"))
        with pytest.raises(CyclicConstraintError) as exc3:
            s3.solve()
        assert {"alpha", "beta", "gamma"}.issubset(set(exc3.value.cycle))

        # Self-cycle
        s1 = Scene("cycle1")
        p = s1.add("solo", Shape.box(0.1, 0.1, 0.1))
        s1.dock(p.socket("top"), p.socket("bottom"))
        with pytest.raises(CyclicConstraintError) as exc1:
            s1.solve()
        assert "solo" in str(exc1.value)

    def test_fit_between_zero_span_raises(self) -> None:
        scene = Scene("zero_span")
        a = scene.add("a", Shape.box(0.1, 0.1, 0.1))
        b = scene.add("b", Shape.cylinder(0.01, 0.1))
        scene.ground(a)
        scene.fit_between(b, a.socket("center"), a.socket("center"))
        with pytest.raises(ConstraintError):
            scene.solve()
