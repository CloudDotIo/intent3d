"""Intent3D Showcase 1: Italian Dual-Boiler Espresso Machine (Zero World Coordinates).

Demonstrates One-Shot industrial CAD modeling purely through high-level B-Rep shapes,
real-world constants (C), semantic sockets, topological constraints, crash-proof
auto-finishing, shadow gaps, and Zero-UV procedural PBR baking.
"""

from __future__ import annotations

from pathlib import Path

from intent3d import C, Scene, Shape


def build_espresso_machine() -> Scene:
    """Build a multi-material Italian espresso machine with zero manual world coordinates."""
    scene = Scene(
        name="espresso_machine",
        auto_fillet=True,
        shadow_gap=C.SHADOW_GAP_STANDARD,
        description="Italian dual-boiler espresso machine with E61 group head and cup.",
    )

    # --- 1. Base Drip Tray & Slotted Chrome Grate ---
    drip_tray = scene.add(
        "drip_tray",
        Shape.box(width=0.28, depth=0.34, height=0.044),
        material="brushed_steel",
    )

    grate_deck = Shape.box(width=0.244, depth=0.112, height=0.006)
    grate_slots = Shape.stadium(width=0.008, depth=0.082, height=0.012).linear_array(
        count=11,
        spacing=0.020,
        axis="X",
    )
    drip_grate = scene.add(
        "drip_grate",
        grate_deck.subtract(grate_slots, part_name="drip_grate"),
        material="chrome",
        fillet_radius=0.0005,
    )

    # --- 2. Matte Black Chassis & Warm Walnut Side Cheeks ---
    main_body = scene.add(
        "main_body",
        Shape.box(width=0.256, depth=0.210, height=0.310).shell(
            thickness=0.006,
            open_face="bottom",
        ),
        material="matte_black_metal",
    )
    side_cheek_shape = Shape.box(width=0.012, depth=0.204, height=0.296)
    cheek_left = scene.add("walnut_cheek_left", side_cheek_shape, material="walnut_wood")
    cheek_right = scene.add("walnut_cheek_right", side_cheek_shape, material="walnut_wood")

    # --- 3. Heated Cup-Warmer Deck & Chrome Guard Rails ---
    cup_warmer = scene.add(
        "cup_warmer_tray",
        Shape.box(width=0.254, depth=0.208, height=0.008),
        material="brushed_steel",
    )
    rail_back = scene.add(
        "cup_rail_back",
        Shape.box(width=0.236, depth=0.007, height=0.030),
        material="chrome",
    )
    rail_side_shape = Shape.box(width=0.007, depth=0.172, height=0.030)
    rail_left = scene.add("cup_rail_left", rail_side_shape, material="chrome")
    rail_right = scene.add("cup_rail_right", rail_side_shape, material="chrome")

    # --- 4. E61 Chrome Group Head, Portafilter & Turned Walnut Handle ---
    group_neck = scene.add(
        "group_neck",
        Shape.box(width=0.068, depth=0.028, height=0.056),
        material="chrome",
    )
    group_head = scene.add(
        "group_head",
        Shape.revolve(
            profile=[
                (0.0, 0.0),
                (0.038, 0.0),
                (0.042, 0.012),
                (0.042, 0.046),
                (0.036, 0.064),
                (0.0, 0.064),
            ]
        ),
        material="chrome",
    )
    portafilter_basket = scene.add(
        "portafilter_basket",
        Shape.revolve(
            profile=[
                (0.0, 0.0),
                (0.028, 0.0),
                (0.034, 0.008),
                (0.036, 0.030),
                (0.039, 0.034),
                (0.0, 0.034),
            ]
        ),
        material="chrome",
    )
    portafilter_spout = scene.add(
        "portafilter_spout",
        Shape.revolve(
            profile=[
                (0.0, 0.0),
                (0.007, 0.0),
                (0.009, 0.010),
                (0.017, 0.022),
                (0.0, 0.022),
            ]
        ),
        material="chrome",
    )
    # Ergonomic turned walnut handle pointing forward (-Y)
    portafilter_handle = scene.add(
        "portafilter_handle",
        Shape.revolve(
            profile=[
                (0.0, 0.0),
                (0.009, 0.0),
                (0.011, 0.022),
                (0.0155, 0.088),
                (C.HUMAN_GRIP_DIAMETER * 0.5, 0.106),
                (0.011, 0.116),
                (0.0, 0.118),
            ],
            axis="Y",
        ).rotate("Z", 180.0),
        material="walnut_wood",
    )

    # --- 5. Front Panel Instrumentation (Brass Pressure Gauge, Brew Lever, Pilot LED) ---
    gauge_bezel = scene.add(
        "pressure_gauge_bezel",
        Shape.cylinder(radius=0.025, height=0.011).rotate("X", 90.0),
        material="brass",
    )
    gauge_dial = scene.add(
        "pressure_gauge_dial",
        Shape.cylinder(radius=0.021, height=0.003).rotate("X", 90.0),
        material="ceramic_white",
        fillet_radius=0.0005,
    )
    gauge_pin = scene.add(
        "pressure_gauge_pin",
        Shape.cylinder(radius=0.003, height=0.0025).rotate("X", 90.0),
        material="brass",
        auto_fillet=False,
    )
    gauge_needle = scene.add(
        "pressure_gauge_needle",
        Shape.box(width=0.0022, depth=0.0018, height=0.015).rotate("Y", -38.0),
        material="matte_black_metal",
        auto_fillet=False,
    )
    brew_collet = scene.add(
        "brew_switch_collet",
        Shape.cylinder(radius=0.010, height=0.012).rotate("X", 90.0),
        material="brass",
    )
    brew_toggle = scene.add(
        "brew_toggle_lever",
        Shape.capsule(radius=0.0045, length=0.032, axis="Y").rotate("X", -18.0),
        material="chrome",
        auto_fillet=False,
    )
    power_led = scene.add(
        "power_indicator_led",
        Shape.cylinder(radius=0.0055, height=0.006).rotate("X", 90.0),
        material="emissive_amber",
    )

    # --- 6. Steam Control Dial & Articulated Curved Chrome Steam Wand ---
    steam_knob = scene.add(
        "steam_knob",
        Shape.revolve(
            profile=[
                (0.0, 0.0),
                (0.013, 0.0),
                (0.019, 0.007),
                (0.020, 0.024),
                (0.016, 0.028),
                (0.0, 0.028),
            ],
            axis="Y",
        ).rotate("Z", 180.0),
        material="walnut_wood",
    )
    steam_knob_cap = scene.add(
        "steam_knob_cap",
        Shape.cylinder(radius=0.009, height=0.003).rotate("X", 90.0),
        material="brass",
    )
    steam_wand = scene.add(
        "steam_wand",
        Shape.pipe(
            path=[
                (0.0, 0.0, 0.0),
                (0.006, -0.022, -0.028),
                (0.012, -0.044, -0.095),
                (0.010, -0.056, -0.140),
            ],
            radius=0.0045,
        ),
        material="chrome",
        auto_fillet=False,
    )

    # --- 7. Ceramic Espresso Cup (Shelled), Handle, Saucer & Crema ---
    saucer = scene.add(
        "espresso_saucer",
        Shape.revolve(
            profile=[
                (0.0, 0.0),
                (0.034, 0.0),
                (0.054, 0.010),
                (0.052, 0.013),
                (0.032, 0.005),
                (0.0, 0.005),
            ]
        ),
        material="ceramic_white",
        fillet_radius=0.001,
    )
    cup = scene.add(
        "espresso_cup",
        Shape.cylinder(radius=C.ESPRESSO_CUP_RADIUS, height=C.ESPRESSO_CUP_HEIGHT).shell(
            thickness=C.CUP_WALL_THICKNESS,
            open_face="top",
        ),
        material="ceramic_white",
        fillet_radius=0.0012,
    )
    cup_handle = scene.add(
        "espresso_cup_handle",
        Shape.pipe(
            path=[
                (0.0, 0.0, 0.016),
                (0.019, 0.0, 0.014),
                (0.021, 0.0, 0.000),
                (0.016, 0.0, -0.014),
                (0.0, 0.0, -0.016),
            ],
            radius=0.0038,
        ),
        material="ceramic_white",
        auto_fillet=False,
    )
    crema = scene.add(
        "espresso_crema",
        Shape.cylinder(
            radius=C.ESPRESSO_CUP_RADIUS - C.CUP_WALL_THICKNESS - 0.0005,
            height=0.004,
        ),
        material="ceramic_espresso",
        fillet_radius=0.0006,
    )

    # --- 8. Semantic Constraints (Zero World Coordinates!) ---
    scene.ground(drip_tray)
    scene.dock(main_body.socket("bottom_back"), drip_tray.socket("top_back"))
    scene.dock(
        drip_grate.socket("bottom_front"), drip_tray.socket("top_front"), offset=(0.0, 0.012, 0.0)
    )

    scene.dock(cheek_left.socket("right"), main_body.socket("left"))
    scene.dock(cheek_right.socket("left"), main_body.socket("right"))

    scene.dock(cup_warmer.socket("bottom"), main_body.socket("top"))
    scene.dock(
        rail_back.socket("bottom_back"), cup_warmer.socket("top_back"), offset=(0.0, -0.010, 0.0)
    )
    scene.dock(rail_left.socket("bottom_back_left"), rail_back.socket("bottom_front_left"))
    scene.dock(rail_right.socket("bottom_back_right"), rail_back.socket("bottom_front_right"))

    # Group head + portafilter chain mounted on front face
    scene.dock(group_neck.socket("back"), main_body.surface("front", u=0.5, v=0.68))
    scene.dock(group_head.socket("back"), group_neck.socket("front"))
    scene.dock(portafilter_basket.socket("top"), group_head.socket("bottom"))
    scene.dock(portafilter_spout.socket("top"), portafilter_basket.socket("bottom"))
    scene.dock(
        portafilter_handle.socket("back"),
        portafilter_basket.socket("front"),
        offset=(0.0, 0.0025, 0.0),
    )

    # Front controls & steam wand
    scene.dock(gauge_bezel.socket("back"), main_body.surface("front", u=0.5, v=0.88))
    scene.dock(gauge_dial.socket("back"), gauge_bezel.socket("front"))
    scene.dock(gauge_pin.socket("back"), gauge_dial.socket("front"))
    scene.dock(
        gauge_needle.socket("back"),
        gauge_dial.socket("front"),
        offset=(0.0035, 0.0, 0.0045),
    )
    scene.dock(brew_collet.socket("back"), main_body.surface("front", u=0.18, v=0.82))
    scene.dock(brew_toggle.socket("back"), brew_collet.socket("front"))
    scene.dock(power_led.socket("back"), main_body.surface("front", u=0.18, v=0.68))

    scene.dock(steam_knob.socket("back"), main_body.surface("front", u=0.82, v=0.82))
    scene.dock(steam_knob_cap.socket("back"), steam_knob.socket("front"))
    scene.dock(steam_wand.socket("top_back"), main_body.surface("front", u=0.82, v=0.68))

    # Espresso cup assembly centered on drip grate directly under portafilter spouts
    scene.dock(saucer.socket("bottom"), drip_grate.socket("top"))
    scene.dock(cup.socket("bottom"), saucer.socket("bottom"), offset=(0.0, 0.0, 0.005))
    scene.dock(cup_handle.socket("left"), cup.socket("right"))
    scene.dock(crema.socket("bottom"), cup.socket("bottom"), offset=(0.0, 0.0, 0.040))

    return scene


def main() -> None:
    """Compile, validate, and export the espresso machine showcase."""
    scene = build_espresso_machine()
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
    assert report.is_stable is True, f"Espresso machine unstable: {report.suggestions}"
    assert report.floating_parts == [], f"Floating parts detected: {report.floating_parts}"
    assert report.unintended_collisions == [], (
        f"Collisions detected: {report.unintended_collisions}"
    )


if __name__ == "__main__":
    main()
