"""Intent3D Showcase 3 (Bonus): Bauhaus Articulated Architect Desk Lamp.

Demonstrates turned cast-iron weighted base, brass pivot joints, dynamic `fit_between`
articulated arms, revolved + hollowed sage-enamel conical shade, and warm emissive LED bulb.
"""

from __future__ import annotations

from pathlib import Path

from intent3d import C, Scene, Shape


def build_architect_lamp() -> Scene:
    """Build a Bauhaus articulated desk lamp with zero manual world coordinates."""
    scene = Scene(
        name="architect_lamp",
        auto_fillet=True,
        shadow_gap=C.SHADOW_GAP_FINE,
        description="Bauhaus cast-iron, brass, and sage-enamel articulated architect desk lamp.",
    )

    # --- 1. Weighted Turned Cast-Iron Base & Tactile Brass Toggle ---
    base = scene.add(
        "weighted_base",
        Shape.revolve(
            profile=[
                (0.0, 0.0),
                (0.098, 0.0),
                (0.098, 0.012),
                (0.090, 0.022),
                (0.072, 0.026),
                (0.0, 0.026),
            ]
        ),
        material="cast_iron",
        fillet_radius=0.0012,
    )
    switch_plate = scene.add(
        "switch_collar",
        Shape.cylinder(radius=0.011, height=0.006),
        material="brass",
    )
    switch_pin = scene.add(
        "switch_toggle",
        Shape.capsule(radius=0.0035, length=0.018, axis="Z").rotate("X", -16.0),
        material="brass",
        auto_fillet=False,
    )

    # --- 2. Articulated Brass Ball Joints & Dynamic `fit_between` Boom Arms ---
    stem = scene.add(
        "pivot_stem",
        Shape.cylinder(radius=0.011, height=0.068),
        material="brass",
    )
    lower_joint = scene.add("lower_joint", Shape.sphere(radius=0.015), material="brass")
    elbow_joint = scene.add("elbow_joint", Shape.sphere(radius=0.014), material="brass")
    head_joint = scene.add("head_joint", Shape.sphere(radius=0.013), material="brass")

    lower_arm = scene.add(
        "lower_arm",
        Shape.cylinder(radius=0.0065, height=0.20),
        material="matte_black_metal",
    )
    upper_arm = scene.add(
        "upper_arm",
        Shape.cylinder(radius=0.0060, height=0.20),
        material="matte_black_metal",
    )

    # --- 3. Spun Hollow Sage-Enamel Conical Shade & Glowing Warm Bulb ---
    shade_neck = scene.add(
        "shade_neck",
        Shape.cylinder(radius=0.008, height=0.022),
        material="brass",
    )
    shade_cap = scene.add(
        "shade_cap",
        Shape.cylinder(radius=0.032, height=0.042),
        material="brass",
    )
    shade_cone = scene.add(
        "lamp_shade",
        Shape.cone(
            bottom_radius=C.LAMP_SHADE_DIAMETER * 0.5,
            top_radius=0.034,
            height=0.118,
        ).shell(thickness=0.003, open_face="bottom"),
        material="sage_enamel",
        fillet_radius=0.0008,
    )
    bulb_stem = scene.add(
        "bulb_socket_stem",
        Shape.cylinder(radius=0.010, height=0.022),
        material="brass",
    )
    bulb = scene.add(
        "opal_led_bulb",
        Shape.sphere(radius=0.024),
        material="emissive_warm",
    )

    # --- 4. Semantic Constraints (Zero World Coordinates!) ---
    scene.ground(base)
    scene.dock(switch_plate.socket("bottom"), base.surface("top", u=0.5, v=0.22))
    scene.dock(switch_pin.socket("bottom"), switch_plate.socket("top"))

    scene.dock(stem.socket("bottom"), base.surface("top", u=0.5, v=0.68))
    scene.dock(lower_joint.socket("bottom"), stem.socket("top"))

    # Position elbow and head joints relative to lower_joint, then fit boom rods between.
    scene.dock(
        elbow_joint.socket("center"),
        lower_joint.socket("center"),
        offset=(0.0, 0.085, 0.22),
    )
    scene.dock(
        head_joint.socket("center"),
        elbow_joint.socket("center"),
        offset=(0.0, -0.145, 0.14),
    )
    scene.fit_between(
        lower_arm,
        lower_joint.socket("center"),
        elbow_joint.socket("center"),
        inset=0.0135,
    )
    scene.fit_between(
        upper_arm,
        elbow_joint.socket("center"),
        head_joint.socket("center"),
        inset=0.0125,
    )

    scene.dock(shade_neck.socket("top"), head_joint.socket("bottom"))
    scene.dock(shade_cap.socket("top"), shade_neck.socket("bottom"))
    scene.dock(shade_cone.socket("top"), shade_cap.socket("bottom"))
    scene.dock(bulb_stem.socket("top"), shade_cone.socket("top"), offset=(0.0, 0.0, -0.003))
    scene.dock(bulb.socket("top"), bulb_stem.socket("bottom"))

    return scene


def main() -> None:
    """Compile, validate, and export the Bauhaus desk lamp showcase."""
    scene = build_architect_lamp()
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
    assert report.is_stable is True, f"Desk lamp unstable: {report.suggestions}"
    assert report.floating_parts == [], f"Floating parts detected: {report.floating_parts}"
    assert report.unintended_collisions == [], (
        f"Collisions detected: {report.unintended_collisions}"
    )


if __name__ == "__main__":
    main()
