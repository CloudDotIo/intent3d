"""Semantic socket definitions and automatic bounding-box anchor generation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from intent3d.geometry_kernel import BoundingBox, FaceName

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT3 = 1.0 / math.sqrt(3.0)


def _normalize(vec: tuple[float, float, float]) -> tuple[float, float, float]:
    norm = math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)
    if norm < 1e-12:
        return (0.0, 0.0, 1.0)
    return (vec[0] / norm, vec[1] / norm, vec[2] / norm)


@dataclass(frozen=True)
class Socket:
    """Semantic attachment point on a part with local position and outward unit normal."""

    part_name: str
    name: str
    position: tuple[float, float, float]
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def shifted(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> Socket:
        """Return a derived socket displaced by (dx, dy, dz) in meters."""
        return Socket(
            part_name=self.part_name,
            name=f"{self.name}_shifted",
            position=(self.position[0] + dx, self.position[1] + dy, self.position[2] + dz),
            normal=self.normal,
        )

    def transformed(self, matrix: np.ndarray) -> Socket:
        """Transform socket position and normal by a 4x4 affine matrix."""
        pos_h = np.array(
            [self.position[0], self.position[1], self.position[2], 1.0], dtype=np.float64
        )
        new_pos = matrix @ pos_h
        linear = matrix[:3, :3]
        try:
            normal_mat = np.linalg.inv(linear).T
        except np.linalg.LinAlgError:
            normal_mat = linear
        new_n = normal_mat @ np.array(self.normal, dtype=np.float64)
        unit_n = _normalize((float(new_n[0]), float(new_n[1]), float(new_n[2])))
        return Socket(
            part_name=self.part_name,
            name=self.name,
            position=(float(new_pos[0]), float(new_pos[1]), float(new_pos[2])),
            normal=unit_n,
        )


_SOCKET_ALIASES: dict[str, str] = {
    "front_top": "top_front",
    "back_top": "top_back",
    "left_top": "top_left",
    "right_top": "top_right",
    "front_bottom": "bottom_front",
    "back_bottom": "bottom_back",
    "left_bottom": "bottom_left",
    "right_bottom": "bottom_right",
    "left_front": "front_left",
    "right_front": "front_right",
    "left_back": "back_left",
    "right_back": "back_right",
    "top_left_front": "top_front_left",
    "top_right_front": "top_front_right",
    "top_left_back": "top_back_left",
    "top_right_back": "top_back_right",
    "bottom_left_front": "bottom_front_left",
    "bottom_right_front": "bottom_front_right",
    "bottom_left_back": "bottom_back_left",
    "bottom_right_back": "bottom_back_right",
}


def canonical_socket_name(name: str) -> str:
    """Normalize socket alias names to canonical semantic names."""
    key = name.strip().lower()
    return _SOCKET_ALIASES.get(key, key)


def generate_standard_sockets(part_name: str, bbox: BoundingBox) -> dict[str, Socket]:
    """Generate center, face, edge-midpoint, and corner sockets from a part bounding box.

    Coordinate convention (right-handed Z-up CAD frame):
    - left = -X, right = +X
    - front = -Y, back = +Y
    - bottom = -Z, top = +Z
    """
    cx, cy, cz = bbox.center
    x0, x1 = bbox.min_x, bbox.max_x
    y0, y1 = bbox.min_y, bbox.max_y
    z0, z1 = bbox.min_z, bbox.max_z
    s2 = _INV_SQRT2
    s3 = _INV_SQRT3

    specs: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
        # Center + 6 primary faces
        "center": ((cx, cy, cz), (0.0, 0.0, 1.0)),
        "top": ((cx, cy, z1), (0.0, 0.0, 1.0)),
        "bottom": ((cx, cy, z0), (0.0, 0.0, -1.0)),
        "front": ((cx, y0, cz), (0.0, -1.0, 0.0)),
        "back": ((cx, y1, cz), (0.0, 1.0, 0.0)),
        "left": ((x0, cy, cz), (-1.0, 0.0, 0.0)),
        "right": ((x1, cy, cz), (1.0, 0.0, 0.0)),
        # 12 edge midpoints
        "top_front": ((cx, y0, z1), (0.0, -s2, s2)),
        "top_back": ((cx, y1, z1), (0.0, s2, s2)),
        "top_left": ((x0, cy, z1), (-s2, 0.0, s2)),
        "top_right": ((x1, cy, z1), (s2, 0.0, s2)),
        "bottom_front": ((cx, y0, z0), (0.0, -s2, -s2)),
        "bottom_back": ((cx, y1, z0), (0.0, s2, -s2)),
        "bottom_left": ((x0, cy, z0), (-s2, 0.0, -s2)),
        "bottom_right": ((x1, cy, z0), (s2, 0.0, -s2)),
        "front_left": ((x0, y0, cz), (-s2, -s2, 0.0)),
        "front_right": ((x1, y0, cz), (s2, -s2, 0.0)),
        "back_left": ((x0, y1, cz), (-s2, s2, 0.0)),
        "back_right": ((x1, y1, cz), (s2, s2, 0.0)),
        # 8 corners
        "top_front_left": ((x0, y0, z1), (-s3, -s3, s3)),
        "top_front_right": ((x1, y0, z1), (s3, -s3, s3)),
        "top_back_left": ((x0, y1, z1), (-s3, s3, s3)),
        "top_back_right": ((x1, y1, z1), (s3, s3, s3)),
        "bottom_front_left": ((x0, y0, z0), (-s3, -s3, -s3)),
        "bottom_front_right": ((x1, y0, z0), (s3, -s3, -s3)),
        "bottom_back_left": ((x0, y1, z0), (-s3, s3, -s3)),
        "bottom_back_right": ((x1, y1, z0), (s3, s3, -s3)),
    }

    return {
        name: Socket(part_name=part_name, name=name, position=pos, normal=norm)
        for name, (pos, norm) in specs.items()
    }


def _parse_quadrant(quadrant: str | tuple[int, int]) -> tuple[int, int, str]:
    """Parse a quadrant label into (x_sign, y_sign, canonical_label)."""
    if isinstance(quadrant, tuple):
        sx = -1 if quadrant[0] < 0 else 1
        sy = -1 if quadrant[1] < 0 else 1
        label = f"{'front' if sy < 0 else 'back'}_{'left' if sx < 0 else 'right'}"
        return (sx, sy, label)

    key = quadrant.strip().lower().replace("-", "_")
    mapping: dict[str, tuple[int, int, str]] = {
        "front_left": (-1, -1, "front_left"),
        "left_front": (-1, -1, "front_left"),
        "fl": (-1, -1, "front_left"),
        "front_right": (1, -1, "front_right"),
        "right_front": (1, -1, "front_right"),
        "fr": (1, -1, "front_right"),
        "back_left": (-1, 1, "back_left"),
        "left_back": (-1, 1, "back_left"),
        "bl": (-1, 1, "back_left"),
        "back_right": (1, 1, "back_right"),
        "right_back": (1, 1, "back_right"),
        "br": (1, 1, "back_right"),
    }
    if key not in mapping:
        raise ValueError(
            f"Unknown corner quadrant '{quadrant}'. Expected front_left/fl, "
            "front_right/fr, back_left/bl, or back_right/br."
        )
    return mapping[key]


def make_corner_socket(
    part_name: str,
    bbox: BoundingBox,
    *,
    vertical: str,
    quadrant: str | tuple[int, int],
    inset: float | tuple[float, float] = 0.0,
) -> Socket:
    """Create a bottom_corner or top_corner socket inset inward from the selected quadrant."""
    sx, sy, qlabel = _parse_quadrant(quadrant)
    inset_x, inset_y = (
        (float(inset), float(inset))
        if isinstance(inset, (int, float))
        else (float(inset[0]), float(inset[1]))
    )

    x = (bbox.min_x + inset_x) if sx < 0 else (bbox.max_x - inset_x)
    y = (bbox.min_y + inset_y) if sy < 0 else (bbox.max_y - inset_y)
    if vertical == "bottom":
        z = bbox.min_z
        norm = (0.0, 0.0, -1.0)
    else:
        z = bbox.max_z
        norm = (0.0, 0.0, 1.0)

    return Socket(
        part_name=part_name,
        name=f"{vertical}_corner({qlabel},{inset_x:.4f},{inset_y:.4f})",
        position=(x, y, z),
        normal=norm,
    )


def make_surface_socket(
    part_name: str,
    bbox: BoundingBox,
    face: FaceName,
    *,
    u: float = 0.5,
    v: float = 0.5,
    offset: float = 0.0,
) -> Socket:
    """Create a parametric socket at normalized (u, v) in [0, 1]^2 on any bounding-box face.

    Conventions:
    - top / bottom: u runs left->right (+X), v runs front->back (+Y)
    - front / back: u runs left->right (+X), v runs bottom->top (+Z)
    - left / right: u runs front->back (+Y), v runs bottom->top (+Z)
    """
    x_u = bbox.min_x + u * bbox.size_x
    y_u = bbox.min_y + u * bbox.size_y
    y_v = bbox.min_y + v * bbox.size_y
    z_v = bbox.min_z + v * bbox.size_z

    if face == "top":
        pos = (x_u, y_v, bbox.max_z + offset)
        norm = (0.0, 0.0, 1.0)
    elif face == "bottom":
        pos = (x_u, y_v, bbox.min_z - offset)
        norm = (0.0, 0.0, -1.0)
    elif face == "front":
        pos = (x_u, bbox.min_y - offset, z_v)
        norm = (0.0, -1.0, 0.0)
    elif face == "back":
        pos = (x_u, bbox.max_y + offset, z_v)
        norm = (0.0, 1.0, 0.0)
    elif face == "left":
        pos = (bbox.min_x - offset, y_u, z_v)
        norm = (-1.0, 0.0, 0.0)
    elif face == "right":
        pos = (bbox.max_x + offset, y_u, z_v)
        norm = (1.0, 0.0, 0.0)
    else:
        raise ValueError(f"Unknown face '{face}' for surface socket.")

    return Socket(
        part_name=part_name,
        name=f"surface({face},{u:.3f},{v:.3f})",
        position=pos,
        normal=norm,
    )
