"""Real-world ergonomic, architectural, and industrial design constants in meters."""

from __future__ import annotations

from typing import Final


class Constants:
    """Namespace of real-world measurements in meters (1.0 = 1m) for AI CAD authoring."""

    # --- Human Ergonomics & Reference ---
    HUMAN_HEIGHT: Final[float] = 1.75
    HUMAN_EYE_HEIGHT_STANDING: Final[float] = 1.63
    HUMAN_EYE_HEIGHT_SEATED: Final[float] = 1.20
    HUMAN_SHOULDER_WIDTH: Final[float] = 0.46
    HUMAN_HIP_WIDTH: Final[float] = 0.38
    HUMAN_REACH_COMFORTABLE: Final[float] = 0.55
    HUMAN_GRIP_DIAMETER: Final[float] = 0.032
    HUMAN_KNOB_DIAMETER: Final[float] = 0.028
    HUMAN_BUTTON_DIAMETER: Final[float] = 0.014
    HUMAN_HANDLE_CLEARANCE: Final[float] = 0.035
    HUMAN_FINGER_WIDTH: Final[float] = 0.018

    # --- Seating & Lounge Furniture ---
    CHAIR_SEAT_HEIGHT: Final[float] = 0.45
    CHAIR_SEAT_WIDTH: Final[float] = 0.46
    CHAIR_SEAT_DEPTH: Final[float] = 0.44
    CHAIR_BACKREST_HEIGHT: Final[float] = 0.42
    CHAIR_ARMREST_HEIGHT: Final[float] = 0.22
    LOUNGE_SEAT_HEIGHT: Final[float] = 0.39
    LOUNGE_SEAT_WIDTH: Final[float] = 0.62
    LOUNGE_SEAT_DEPTH: Final[float] = 0.56
    LOUNGE_BACKREST_HEIGHT: Final[float] = 0.48
    BARSTOOL_SEAT_HEIGHT: Final[float] = 0.75
    SOFA_SEAT_HEIGHT: Final[float] = 0.42
    CUSHION_THICKNESS: Final[float] = 0.075

    # --- Tables, Desks & Surfaces ---
    TABLE_HEIGHT: Final[float] = 0.75
    DESK_HEIGHT: Final[float] = 0.74
    DESK_DEPTH: Final[float] = 0.75
    STANDING_DESK_HEIGHT: Final[float] = 1.08
    COFFEE_TABLE_HEIGHT: Final[float] = 0.42
    SIDE_TABLE_HEIGHT: Final[float] = 0.55
    COUNTERTOP_HEIGHT: Final[float] = 0.90
    COUNTERTOP_DEPTH: Final[float] = 0.60
    TABLETOP_THICKNESS: Final[float] = 0.028
    SHELF_THICKNESS: Final[float] = 0.022

    # --- Architecture & Interior ---
    DOOR_HEIGHT: Final[float] = 2.10
    DOOR_WIDTH: Final[float] = 0.90
    DOOR_THICKNESS: Final[float] = 0.044
    DOOR_HANDLE_HEIGHT: Final[float] = 1.05
    WINDOW_SILL_HEIGHT: Final[float] = 0.90
    CEILING_HEIGHT: Final[float] = 2.60
    STAIR_RISER: Final[float] = 0.175
    STAIR_TREAD: Final[float] = 0.28
    WALL_THICKNESS: Final[float] = 0.15
    HANDRAIL_HEIGHT: Final[float] = 0.95

    # --- Kitchen, Vessels & Appliances ---
    CUP_WALL_THICKNESS: Final[float] = 0.004
    ESPRESSO_CUP_RADIUS: Final[float] = 0.032
    ESPRESSO_CUP_HEIGHT: Final[float] = 0.062
    COFFEE_MUG_RADIUS: Final[float] = 0.040
    COFFEE_MUG_HEIGHT: Final[float] = 0.095
    PORTAFILTER_BASKET_DIAMETER: Final[float] = 0.058
    SAUCER_RADIUS: Final[float] = 0.064
    PLATE_DIAMETER: Final[float] = 0.26
    BOTTLE_DIAMETER: Final[float] = 0.075
    BOTTLE_HEIGHT: Final[float] = 0.26

    # --- Lighting & Electronics ---
    DESK_LAMP_HEIGHT: Final[float] = 0.46
    LAMP_SHADE_DIAMETER: Final[float] = 0.16
    LED_BULB_RADIUS: Final[float] = 0.028
    LAPTOP_WIDTH: Final[float] = 0.312
    LAPTOP_DEPTH: Final[float] = 0.221
    MONITOR_27_WIDTH: Final[float] = 0.614
    MONITOR_27_HEIGHT: Final[float] = 0.365
    PHONE_WIDTH: Final[float] = 0.072
    PHONE_HEIGHT: Final[float] = 0.148
    PHONE_THICKNESS: Final[float] = 0.008

    # --- Fabrication, Wall Thickness & Hardware ---
    SHEET_METAL_THICKNESS: Final[float] = 0.002
    HEAVY_STEEL_PLATE: Final[float] = 0.005
    PLASTIC_WALL_THICKNESS: Final[float] = 0.0025
    WOOD_PLY_THICKNESS: Final[float] = 0.015
    WOOD_PLANK_THICKNESS: Final[float] = 0.024
    TUBE_FURNITURE_DIAMETER: Final[float] = 0.022
    TUBE_WALL_THICKNESS: Final[float] = 0.002
    SHADOW_GAP_FINE: Final[float] = 0.001
    SHADOW_GAP_STANDARD: Final[float] = 0.0015
    SHADOW_GAP_ARCHITECTURAL: Final[float] = 0.003
    FIT_CLEARANCE_TIGHT: Final[float] = 0.0003
    FIT_CLEARANCE_SLIDING: Final[float] = 0.001
    FASTENER_M6_HEAD_DIAMETER: Final[float] = 0.010
    FASTENER_M8_HEAD_DIAMETER: Final[float] = 0.013
    RUBBER_FOOT_HEIGHT: Final[float] = 0.006
    RUBBER_FOOT_RADIUS: Final[float] = 0.012

    @classmethod
    def mm(cls, millimeters: float) -> float:
        """Convert millimeters to meters."""
        return millimeters * 0.001

    @classmethod
    def cm(cls, centimeters: float) -> float:
        """Convert centimeters to meters."""
        return centimeters * 0.01

    @classmethod
    def inch(cls, inches: float) -> float:
        """Convert inches to meters."""
        return inches * 0.0254

    @classmethod
    def catalog(cls) -> dict[str, float]:
        """Return all defined real-world constants mapped by uppercase name."""
        return {
            name: value
            for name, value in cls.__dict__.items()
            if name.isupper() and isinstance(value, (int, float))
        }

    @classmethod
    def search(cls, keyword: str) -> dict[str, float]:
        """Filter constants whose name contains the case-insensitive keyword."""
        needle = keyword.upper()
        return {k: v for k, v in cls.catalog().items() if needle in k}


C = Constants
