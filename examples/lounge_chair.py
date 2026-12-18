"""Intent3D Showcase 2: Mid-Century Architectural Lounge Chair (Zero World Coordinates).

Demonstrates corner-inset docking, dynamic structural cross-stretchers via `fit_between`,
ergonomic constants (`C.LOUNGE_*`), semantic custom sockets on tilted planes, warm walnut
shells, and plush saddle-leather cushions.
"""

from __future__ import annotations

import math
from pathlib import Path

from intent3d import C, Scene, Shape


def _tilt_xz(y_local: float, z_local: float, recline_deg: float) -> tuple[float, float]:
    """Rotate local (y, z) about X by recline_deg around the bottom hinge."""
    a = math.radians(recline_deg)
    return (
        y_local * math.cos(a) - z_local * math.sin(a),
        y_local * math.sin(a) + z_local * math.cos(a),
    )


def build_lounge_chair() -> Scene:
    """Build a mid-century modern lounge chair using only semantic sockets and constraints."""
    scene = Scene(
        name="lounge_chair",
        auto_fillet=True,
        shadow_gap=C.SHADOW_GAP_STANDARD,
        description="Mid-century architectural walnut and cognac leather lounge chair.",
    )

    leg_h = 0.31
    foot_h = 0.022
    leg_inset = (0.055, 0.055)

    # --- 1. Tapered Walnut Legs & Brass Glides ---
    foot_shape = Shape.cone(bottom_radius=0.013, top_radius=0.016, height=foot_h)
    leg_shape = Shape.cone(bottom_radius=0.016, top_radius=0.024, height=leg_h)

    feet = {
        q: scene.add(f"brass_foot_{q}", foot_shape, material="brass")
        for q in ("fl", "fr", "bl", "br")
    }
    legs = {
        q: scene.add(f"walnut_leg_{q}", leg_shape, material="walnut_wood")
        for q in ("fl", "fr", "bl", "br")
    }

    # --- 2. Structural Cross-Stretchers (fitted dynamically via fit_between) ---
    stretcher_proto = Shape.cylinder(radius=0.010, height=0.20)
    stretcher_left = scene.add("stretcher_left", stretcher_proto, material="matte_black_metal")
    stretcher_right = scene.add("stretcher_right", stretcher_proto, material="matte_black_metal")
    stretcher_center = scene.add("stretcher_center", stretcher_proto, material="matte_black_metal")

    # --- 3. Sculptural Walnut Seat Shell & Plush Leather Seat Cushion ---
    seat_shell = scene.add(
        "seat_shell",
        Shape.box(width=C.LOUNGE_SEAT_WIDTH, depth=C.LOUNGE_SEAT_DEPTH, height=0.026),
        material="walnut_wood",
        fillet_radius=0.008,
    )
    seat_cushion = scene.add(
        "seat_cushion",
        Shape.rounded_box(
            width=C.LOUNGE_SEAT_WIDTH - 0.092,
            depth=C.LOUNGE_SEAT_DEPTH - 0.075,
            height=C.CUSHION_THICKNESS,
            radius=0.018,
        ),
        material="leather_brown",
        auto_fillet=False,
    )

    # --- 4. Ergonomic Reclined Backrest Shell, Cushion & Steel Spine Brackets ---
    recline_deg = -12.0
    back_h = C.LOUNGE_BACKREST_HEIGHT
    back_t = 0.026
    back_shell = scene.add(
        "backrest_shell",
        Shape.box(
            width=C.LOUNGE_SEAT_WIDTH - 0.096,
            depth=back_t,
            height=back_h,
        ).rotate("X", recline_deg, origin=(0.0, 0.0, -back_h / 2.0)),
        material="walnut_wood",
        fillet_radius=0.008,
    )
    # Exact semantic sockets on the tilted backrest shell (bottom edge, front face, rear spines)
    hy, hz = _tilt_xz(back_t / 2.0, 0.0, recline_deg)
    back_shell.add_socket("hinge", (0.0, hy, -back_h / 2.0 + hz), normal=(0.0, 0.0, -1.0))

    cy, cz = _tilt_xz(-back_t / 2.0, 0.285, recline_deg)
    back_shell.add_socket("cushion_mount", (0.0, cy, -back_h / 2.0 + cz), normal=(0.0, -1.0, 0.0))

    sy, sz = _tilt_xz(back_t / 2.0, 0.16, recline_deg)
    back_shell.add_socket("spine_l", (-0.14, sy, -back_h / 2.0 + sz), normal=(0.0, 1.0, 0.0))
    back_shell.add_socket("spine_r", (0.14, sy, -back_h / 2.0 + sz), normal=(0.0, 1.0, 0.0))

    back_cush_t = 0.064
    back_cush_h = back_h - 0.125
    back_cushion = scene.add(
        "backrest_cushion",
        Shape.rounded_box(
            width=C.LOUNGE_SEAT_WIDTH - 0.124,
            depth=back_cush_t,
            height=back_cush_h,
            radius=0.018,
        ).rotate("X", recline_deg),
        material="leather_brown",
        auto_fillet=False,
    )
    bcy, bcz = _tilt_xz(back_cush_t / 2.0, 0.0, recline_deg)
    back_cushion.add_socket("shell_mount", (0.0, bcy, bcz), normal=(0.0, 1.0, 0.0))

    spine_t = 0.014
    spine_shape = Shape.box(width=0.026, depth=spine_t, height=0.22).rotate("X", recline_deg)
    spine_left = scene.add("spine_bracket_left", spine_shape, material="matte_black_metal")
    spine_right = scene.add("spine_bracket_right", spine_shape, material="matte_black_metal")
    spy, spz = _tilt_xz(-spine_t / 2.0, 0.0, recline_deg)
    spine_left.add_socket("shell_mount", (0.0, spy, spz), normal=(0.0, -1.0, 0.0))
    spine_right.add_socket("shell_mount", (0.0, spy, spz), normal=(0.0, -1.0, 0.0))

    # --- 5. Sculpted Walnut Armrests & Matte Black Tubular Supports ---
    arm_post_shape = Shape.cylinder(radius=0.010, height=C.CHAIR_ARMREST_HEIGHT - 0.025)
    arm_posts = {
        q: scene.add(f"arm_post_{q}", arm_post_shape, material="matte_black_metal")
        for q in ("fl", "fr", "bl", "br")
    }
    arm_pad_shape = Shape.rounded_box(width=0.052, depth=0.45, height=0.026, radius=0.008)
    arm_left = scene.add("armrest_left", arm_pad_shape, material="walnut_wood", auto_fillet=False)
    arm_right = scene.add("armrest_right", arm_pad_shape, material="walnut_wood", auto_fillet=False)

    # --- 6. Semantic Constraints (Zero World Coordinates!) ---
    scene.ground(feet["fl"])
    scene.dock(legs["fl"].socket("bottom"), feet["fl"].socket("top"))
    scene.dock(seat_shell.bottom_corner("fl", inset=leg_inset), legs["fl"].socket("top"))

    for q in ("fr", "bl", "br"):
        scene.dock(legs[q].socket("top"), seat_shell.bottom_corner(q, inset=leg_inset))
        scene.dock(feet[q].socket("top"), legs[q].socket("bottom"))

    # Dynamic structural H-stretchers seated flush on mid-height leg taper (r=0.020m)
    scene.fit_between(
        stretcher_left,
        legs["fl"].socket("center"),
        legs["bl"].socket("center"),
        inset=0.0195,
    )
    scene.fit_between(
        stretcher_right,
        legs["fr"].socket("center"),
        legs["br"].socket("center"),
        inset=0.0195,
    )
    scene.fit_between(
        stretcher_center,
        stretcher_left.socket("right"),
        stretcher_right.socket("left"),
    )

    # Seat cushion, reclined backrest, backrest cushion, and rear spine brackets
    scene.dock(
        seat_cushion.socket("bottom_front"),
        seat_shell.socket("top_front"),
        offset=(0.0, 0.014, 0.0),
    )
    scene.dock(back_shell.socket("hinge"), seat_shell.surface("top", u=0.5, v=0.96))
    scene.dock(back_cushion.socket("shell_mount"), back_shell.socket("cushion_mount"))
    scene.dock(spine_left.socket("shell_mount"), back_shell.socket("spine_l"))
    scene.dock(spine_right.socket("shell_mount"), back_shell.socket("spine_r"))

    # Armrest posts mounted along left/right outer rails of seat shell + armrests docked atop
    arm_inset = (0.022, 0.090)
    for q in ("fl", "fr", "bl", "br"):
        scene.dock(arm_posts[q].socket("bottom"), seat_shell.top_corner(q, inset=arm_inset))
    scene.dock(
        arm_left.socket("bottom_front"),
        arm_posts["fl"].socket("top"),
        offset=(0.0, -0.032, 0.0),
    )
    scene.dock(
        arm_right.socket("bottom_front"),
        arm_posts["fr"].socket("top"),
        offset=(0.0, -0.032, 0.0),
    )

    return scene


def main() -> None:
    """Compile, validate, and export the mid-century lounge chair showcase."""
    scene = build_lounge_chair()
    result = scene.compile(output_dir=Path("exports"))
    report = result.report
    print(f"Compiled '{result.scene_name}' -> {result.glb_path}")
    print(
        f"  BBox: {report.overall_bbox_m['width'] * 100:.1f} x "
        f"{report.overall_bbox_m['depth'] * 100:.1f} x "
        f"{report.overall_bbox_m['height'] * 100:.1f} cm | "
        f"Mass: {report.total_mass_kg:.2f} kg"
    )
    print(
        f"  Stable: {report.is_stable} (margin={report.stability_margin_m * 1000:.1f}mm) | "
        f"Floating: {report.floating_parts} | Collisions: {len(report.unintended_collisions)}"
    )
    assert report.is_stable is True, f"Lounge chair unstable: {report.suggestions}"
    assert report.floating_parts == [], f"Floating parts detected: {report.floating_parts}"
    assert report.unintended_collisions == [], (
        f"Collisions detected: {report.unintended_collisions}"
    )


if __name__ == "__main__":
    main()
