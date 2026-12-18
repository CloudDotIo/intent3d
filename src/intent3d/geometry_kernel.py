"""B-Rep geometry kernel wrapping build123d (OpenCASCADE) with manifold3d boolean fallback."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import build123d as b3d
import manifold3d
import numpy as np
import trimesh
from OCP.BRepBuilderAPI import BRepBuilderAPI_GTransform
from OCP.gp import gp_GTrsf, gp_Mat, gp_XYZ

logger = logging.getLogger(__name__)

AxisName = Literal["X", "Y", "Z", "x", "y", "z"]
FaceName = Literal["top", "bottom", "front", "back", "left", "right"]

_MIN_DIM = 1e-6
_MIN_VOLUME = 1e-12


class GeometryError(RuntimeError):
    """Raised when a B-Rep or mesh geometry operation fails."""

    def __init__(
        self,
        message: str,
        *,
        part_name: str | None = None,
        operation: str = "geometry",
        hint: str | None = None,
    ) -> None:
        self.part_name = part_name
        self.operation = operation
        self.hint = hint
        prefix = f"[{part_name}] " if part_name else ""
        suffix = f" Hint: {hint}" if hint else ""
        super().__init__(f"{prefix}{operation} failed: {message}{suffix}")


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned 3D bounding box in meters (Z-up CAD coordinates)."""

    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_z: float
    max_z: float

    @property
    def size_x(self) -> float:
        """Return extent along the X axis (width) in meters."""
        return self.max_x - self.min_x

    @property
    def size_y(self) -> float:
        """Return extent along the Y axis (depth) in meters."""
        return self.max_y - self.min_y

    @property
    def size_z(self) -> float:
        """Return extent along the Z axis (height) in meters."""
        return self.max_z - self.min_z

    @property
    def width(self) -> float:
        """Return width (X extent) in meters."""
        return self.size_x

    @property
    def depth(self) -> float:
        """Return depth (Y extent) in meters."""
        return self.size_y

    @property
    def height(self) -> float:
        """Return height (Z extent) in meters."""
        return self.size_z

    @property
    def center(self) -> tuple[float, float, float]:
        """Return geometric center point (x, y, z) in meters."""
        return (
            0.5 * (self.min_x + self.max_x),
            0.5 * (self.min_y + self.max_y),
            0.5 * (self.min_z + self.max_z),
        )

    @property
    def min_point(self) -> tuple[float, float, float]:
        """Return minimum corner (min_x, min_y, min_z)."""
        return (self.min_x, self.min_y, self.min_z)

    @property
    def max_point(self) -> tuple[float, float, float]:
        """Return maximum corner (max_x, max_y, max_z)."""
        return (self.max_x, self.max_y, self.max_z)

    @property
    def size(self) -> tuple[float, float, float]:
        """Return dimensions tuple (width, depth, height) in meters."""
        return (self.size_x, self.size_y, self.size_z)

    def as_dict(self) -> dict[str, float]:
        """Serialize dimensions as a JSON-friendly dictionary."""
        return {
            "width": round(self.size_x, 6),
            "depth": round(self.size_y, 6),
            "height": round(self.size_z, 6),
        }

    @classmethod
    def from_b3d_bbox(cls, bb: b3d.BoundBox) -> BoundingBox:
        """Construct from a build123d BoundBox."""
        return cls(
            min_x=float(bb.min.X),
            max_x=float(bb.max.X),
            min_y=float(bb.min.Y),
            max_y=float(bb.max.Y),
            min_z=float(bb.min.Z),
            max_z=float(bb.max.Z),
        )

    @classmethod
    def from_trimesh(cls, mesh: trimesh.Trimesh) -> BoundingBox:
        """Construct from a trimesh bounding box."""
        bounds = mesh.bounds
        return cls(
            min_x=float(bounds[0][0]),
            max_x=float(bounds[1][0]),
            min_y=float(bounds[0][1]),
            max_y=float(bounds[1][1]),
            min_z=float(bounds[0][2]),
            max_z=float(bounds[1][2]),
        )

    @classmethod
    def merge(cls, boxes: Sequence[BoundingBox]) -> BoundingBox:
        """Compute union bounding box across multiple bounding boxes."""
        if not boxes:
            return cls(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return cls(
            min_x=min(b.min_x for b in boxes),
            max_x=max(b.max_x for b in boxes),
            min_y=min(b.min_y for b in boxes),
            max_y=max(b.max_y for b in boxes),
            min_z=min(b.min_z for b in boxes),
            max_z=max(b.max_z for b in boxes),
        )


def _normalize_axis(axis: str) -> Literal["X", "Y", "Z"]:
    upper = axis.strip().upper()
    if upper not in ("X", "Y", "Z"):
        raise GeometryError(f"Invalid axis '{axis}'. Expected 'X', 'Y', or 'Z'.", operation="axis")
    return upper  # type: ignore[return-value]


def _axis_to_b3d(axis: str) -> b3d.Axis:
    ax = _normalize_axis(axis)
    if ax == "X":
        return b3d.Axis.X
    if ax == "Y":
        return b3d.Axis.Y
    return b3d.Axis.Z


def _validate_positive(name: str, value: float, op: str) -> None:
    if not math.isfinite(value) or value <= _MIN_DIM:
        raise GeometryError(
            f"Parameter '{name}' must be > 0 (got {value}).",
            operation=op,
        )


def _extract_brep(raw: Any, op: str, part_name: str | None = None) -> b3d.Solid | b3d.Compound:
    """Extract a validated Solid (or Compound of Solids) from a build123d result."""
    if isinstance(raw, b3d.Solid):
        if raw.volume <= _MIN_VOLUME:
            raise GeometryError(
                "Resulting solid has zero or negative volume.",
                part_name=part_name,
                operation=op,
            )
        return raw

    solids_attr = getattr(raw, "solids", None)
    solids = list(solids_attr()) if callable(solids_attr) else []
    valid_solids = [s for s in solids if isinstance(s, b3d.Solid) and s.volume > _MIN_VOLUME]
    if not valid_solids:
        raise GeometryError(
            "Operation produced no valid closed solids.",
            part_name=part_name,
            operation=op,
        )
    if len(valid_solids) == 1:
        return valid_solids[0]
    return b3d.Compound(children=valid_solids)


def _make_section_wire(section: Any, op: str) -> b3d.Wire:
    """Convert a section specification (dict, 3D point list, or Wire) into a closed Wire."""
    if isinstance(section, b3d.Wire):
        return section
    if isinstance(section, b3d.Face):
        return section.outer_wire()
    if isinstance(section, dict):
        kind = str(section.get("shape", "circle")).lower()
        z = float(section.get("z", 0.0))
        cx, cy = section.get("center", (0.0, 0.0))
        angle = float(section.get("angle", 0.0))
        plane = b3d.Plane(origin=(float(cx), float(cy), z), z_dir=(0.0, 0.0, 1.0))
        if abs(angle) > 1e-9:
            plane = plane.rotated((0.0, 0.0, angle))

        if kind == "circle":
            r = float(section["radius"])
            _validate_positive("radius", r, op)
            edge = b3d.Edge.make_circle(r, plane)
            return b3d.Wire([edge])
        if kind in ("rect", "rectangle", "box"):
            w = float(section["width"])
            d = float(section["depth"])
            _validate_positive("width", w, op)
            _validate_positive("depth", d, op)
            cr = float(section.get("corner_radius", 0.0))
            with b3d.BuildSketch(plane) as sk:
                if cr > _MIN_DIM:
                    clamped_cr = min(cr, 0.45 * min(w, d))
                    b3d.RectangleRounded(w, d, clamped_cr)
                else:
                    b3d.Rectangle(w, d)
            wire_out: b3d.Wire = sk.sketch.faces()[0].outer_wire()
            return wire_out
        if kind == "ellipse":
            rx = float(section["x_radius"])
            ry = float(section["y_radius"])
            _validate_positive("x_radius", rx, op)
            _validate_positive("y_radius", ry, op)
            edge = b3d.Edge.make_ellipse(rx, ry, plane)
            return b3d.Wire([edge])
        if kind == "polygon":
            pts = section["points"]
            vecs = [plane.from_local_coords((float(p[0]), float(p[1]), 0.0)) for p in pts]
            return b3d.Wire.make_polygon(vecs, close=True)
        raise GeometryError(f"Unsupported section shape '{kind}'.", operation=op)

    if isinstance(section, Sequence) and len(section) >= 3:
        vecs = [b3d.Vector(float(p[0]), float(p[1]), float(p[2])) for p in section]
        return b3d.Wire.make_polygon(vecs, close=True)

    raise GeometryError(f"Invalid loft/sweep section specification: {section!r}", operation=op)


def _make_profile_face_on_plane(profile: Any, plane: b3d.Plane, op: str) -> b3d.Face:
    """Create a 2D cross-section Face positioned on a local Plane."""
    if isinstance(profile, (int, float)):
        r = float(profile)
        _validate_positive("radius", r, op)
        return b3d.Face(b3d.Wire([b3d.Edge.make_circle(r, plane)]))
    if isinstance(profile, dict):
        kind = str(profile.get("shape", "circle")).lower()
        if kind == "circle":
            r = float(profile["radius"])
            _validate_positive("radius", r, op)
            return b3d.Face(b3d.Wire([b3d.Edge.make_circle(r, plane)]))
        if kind in ("rect", "rectangle", "box"):
            w = float(profile["width"])
            d = float(profile["depth"])
            _validate_positive("width", w, op)
            _validate_positive("depth", d, op)
            cr = float(profile.get("corner_radius", 0.0))
            with b3d.BuildSketch(plane) as sk:
                if cr > _MIN_DIM:
                    b3d.RectangleRounded(w, d, min(cr, 0.45 * min(w, d)))
                else:
                    b3d.Rectangle(w, d)
            face_out: b3d.Face = sk.sketch.faces()[0]
            return face_out
        if kind == "ellipse":
            rx = float(profile["x_radius"])
            ry = float(profile["y_radius"])
            _validate_positive("x_radius", rx, op)
            _validate_positive("y_radius", ry, op)
            return b3d.Face(b3d.Wire([b3d.Edge.make_ellipse(rx, ry, plane)]))
        if kind == "polygon":
            pts = profile["points"]
            vecs = [plane.from_local_coords((float(p[0]), float(p[1]), 0.0)) for p in pts]
            return b3d.Face(b3d.Wire.make_polygon(vecs, close=True))
    raise GeometryError(f"Unsupported sweep profile specification: {profile!r}", operation=op)


def _tessellate_brep(
    brep: b3d.Solid | b3d.Compound,
    linear_deflection: float | None = None,
    angular_deflection: float = 0.25,
) -> trimesh.Trimesh:
    """Tessellate a build123d Solid or Compound into a watertight trimesh.Trimesh."""
    # build123d's Solid.tessellate() passes isRelative=True to OCCT BRepMesh_IncrementalMesh,
    # so tolerance is a relative edge-length ratio (0.005 = 0.5% deflection -> crisp & fast).
    tol = linear_deflection if linear_deflection is not None else 0.005

    solids = [brep] if isinstance(brep, b3d.Solid) else list(brep.solids())
    meshes: list[trimesh.Trimesh] = []
    for solid in solids:
        raw_verts, raw_tris = solid.tessellate(tol, angular_deflection)
        if not raw_verts or not raw_tris:
            continue
        verts = np.array([(v.X, v.Y, v.Z) for v in raw_verts], dtype=np.float64)
        faces = np.array(raw_tris, dtype=np.int64)
        # Use digits_vertex=8 (10 nm) instead of trimesh's default 5 (10 µm) so meter-scale
        # sub-millimeter fillets never collapse micro-edges or lose watertightness.
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh.merge_vertices(digits_vertex=8)
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
        if not mesh.is_volume and mesh.faces.shape[0] > 0:
            trimesh.repair.fix_normals(mesh)
            trimesh.repair.fix_winding(mesh)
        if mesh.volume < 0:
            mesh.invert()
        meshes.append(mesh)

    if not meshes:
        raise GeometryError("Tessellation produced an empty mesh.", operation="tessellate")
    if len(meshes) == 1:
        return meshes[0]
    combined = trimesh.util.concatenate(meshes)
    assert isinstance(combined, trimesh.Trimesh)
    return combined


def _manifold_boolean(
    mesh_a: trimesh.Trimesh,
    mesh_b: trimesh.Trimesh,
    operation: Literal["union", "subtract", "intersect"],
    part_name: str | None = None,
) -> trimesh.Trimesh:
    """Execute a robust mesh boolean using manifold3d as fallback."""
    ma = manifold3d.Manifold(
        manifold3d.Mesh(
            vert_properties=np.asarray(mesh_a.vertices, dtype=np.float32),
            tri_verts=np.asarray(mesh_a.faces, dtype=np.uint32),
        )
    )
    mb = manifold3d.Manifold(
        manifold3d.Mesh(
            vert_properties=np.asarray(mesh_b.vertices, dtype=np.float32),
            tri_verts=np.asarray(mesh_b.faces, dtype=np.uint32),
        )
    )
    if operation == "union":
        res = ma + mb
    elif operation == "subtract":
        res = ma - mb
    else:
        res = ma ^ mb

    out_mesh = res.to_mesh()
    verts = np.asarray(out_mesh.vert_properties[:, :3], dtype=np.float64)
    faces = np.asarray(out_mesh.tri_verts, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        raise GeometryError(
            "Mesh boolean resulted in empty geometry.",
            part_name=part_name,
            operation=operation,
        )
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if tm.volume <= _MIN_VOLUME:
        raise GeometryError(
            "Mesh boolean resulted in zero volume.",
            part_name=part_name,
            operation=operation,
        )
    return tm


class Shape:
    """Immutable high-level B-Rep shape wrapper with fluent CAD operations.

    All units are meters in a right-handed Z-up CAD frame (+X right, -Y front, +Z top).
    """

    def __init__(
        self,
        brep: b3d.Solid | b3d.Compound | None,
        *,
        mesh_override: trimesh.Trimesh | None = None,
        used_mesh_fallback: bool = False,
        history: tuple[str, ...] = (),
    ) -> None:
        if brep is None and mesh_override is None:
            raise GeometryError("Shape requires either a B-Rep solid or a mesh override.")
        self._brep: b3d.Solid | b3d.Compound | None = brep
        self._mesh_override: trimesh.Trimesh | None = mesh_override
        self._used_mesh_fallback: bool = used_mesh_fallback
        self._history: tuple[str, ...] = history
        self._cached_bbox: BoundingBox | None = None

    @property
    def brep(self) -> b3d.Solid | b3d.Compound | None:
        """Return the underlying build123d Solid or Compound (if B-Rep is active)."""
        return self._brep

    @property
    def solid(self) -> b3d.Solid:
        """Return the primary build123d.Solid, raising if shape has multiple solids or no B-Rep."""
        if isinstance(self._brep, b3d.Solid):
            return self._brep
        if isinstance(self._brep, b3d.Compound):
            solids = list(self._brep.solids())
            if len(solids) == 1:
                return solids[0]
            raise GeometryError(
                f"Shape is a Compound of {len(solids)} solids; use .solids or .brep instead.",
                operation="solid",
            )
        raise GeometryError("Shape only contains a fallback mesh without B-Rep.", operation="solid")

    @property
    def solids(self) -> list[b3d.Solid]:
        """Return all constituent build123d.Solid objects."""
        if isinstance(self._brep, b3d.Solid):
            return [self._brep]
        if isinstance(self._brep, b3d.Compound):
            return list(self._brep.solids())
        return []

    @property
    def used_mesh_fallback(self) -> bool:
        """Return True if a mesh boolean fallback was used instead of pure B-Rep."""
        return self._used_mesh_fallback

    @property
    def history(self) -> tuple[str, ...]:
        """Return provenance list of modeling operations that built this shape."""
        return self._history

    @property
    def is_valid(self) -> bool:
        """Return True when the geometry is valid and has strictly positive volume."""
        if self._brep is not None:
            solids = self.solids
            if not solids:
                return False
            return all(bool(s.is_valid) and s.volume > _MIN_VOLUME for s in solids)
        if self._mesh_override is not None:
            return bool(
                self._mesh_override.is_watertight and self._mesh_override.volume > _MIN_VOLUME
            )
        return False

    @property
    def volume(self) -> float:
        """Return total volume in cubic meters."""
        if self._brep is not None:
            return float(sum(s.volume for s in self.solids))
        if self._mesh_override is not None:
            return float(abs(self._mesh_override.volume))
        return 0.0

    @property
    def bbox(self) -> BoundingBox:
        """Return cached local axis-aligned bounding box in meters."""
        if self._cached_bbox is None:
            if self._brep is not None:
                self._cached_bbox = BoundingBox.from_b3d_bbox(self._brep.bounding_box())
            elif self._mesh_override is not None:
                self._cached_bbox = BoundingBox.from_trimesh(self._mesh_override)
            else:
                self._cached_bbox = BoundingBox(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return self._cached_bbox

    def to_trimesh(
        self,
        linear_deflection: float | None = None,
        angular_deflection: float = 0.15,
    ) -> trimesh.Trimesh:
        """Return a fresh watertight trimesh.Trimesh representation of this shape."""
        if self._mesh_override is not None:
            return self._mesh_override.copy()
        assert self._brep is not None
        return _tessellate_brep(self._brep, linear_deflection, angular_deflection)

    # ------------------------------------------------------------------
    # Primitives (REQ-GEO-01 + ergonomic industrial-design primitives)
    # ------------------------------------------------------------------

    @classmethod
    def box(cls, width: float, depth: float, height: float) -> Shape:
        """Create a centered rectangular box of (width, depth, height) in meters."""
        _validate_positive("width", width, "box")
        _validate_positive("depth", depth, "box")
        _validate_positive("height", height, "box")
        solid = b3d.Box(width, depth, height).solid()
        return cls(_extract_brep(solid, "box"), history=(f"box({width},{depth},{height})",))

    @classmethod
    def rounded_box(
        cls,
        width: float,
        depth: float,
        height: float,
        radius: float = 0.005,
    ) -> Shape:
        """Create a centered box with pre-rounded edges."""
        base = cls.box(width, depth, height)
        clamped = min(radius, 0.45 * min(width, depth, height))
        if clamped <= _MIN_DIM:
            return base
        return base.fillet(clamped)

    @classmethod
    def cylinder(cls, radius: float, height: float) -> Shape:
        """Create a centered Z-aligned cylinder of given radius and height in meters."""
        _validate_positive("radius", radius, "cylinder")
        _validate_positive("height", height, "cylinder")
        solid = b3d.Cylinder(radius=radius, height=height).solid()
        return cls(_extract_brep(solid, "cylinder"), history=(f"cylinder({radius},{height})",))

    @classmethod
    def sphere(cls, radius: float) -> Shape:
        """Create a centered sphere of given radius in meters."""
        _validate_positive("radius", radius, "sphere")
        solid = b3d.Sphere(radius=radius).solid()
        return cls(_extract_brep(solid, "sphere"), history=(f"sphere({radius})",))

    @classmethod
    def cone(cls, bottom_radius: float, top_radius: float, height: float) -> Shape:
        """Create a centered Z-aligned cone or frustum in meters."""
        _validate_positive("height", height, "cone")
        if (
            bottom_radius < 0
            or top_radius < 0
            or (bottom_radius <= _MIN_DIM and top_radius <= _MIN_DIM)
        ):
            raise GeometryError(
                "Cone requires non-negative radii with at least one > 0 "
                f"(got {bottom_radius}, {top_radius}).",
                operation="cone",
            )
        solid = b3d.Cone(
            bottom_radius=bottom_radius,
            top_radius=top_radius,
            height=height,
        ).solid()
        return cls(
            _extract_brep(solid, "cone"),
            history=(f"cone({bottom_radius},{top_radius},{height})",),
        )

    @classmethod
    def torus(cls, major_radius: float, minor_radius: float) -> Shape:
        """Create a centered XY-plane torus of major and minor radius in meters."""
        _validate_positive("major_radius", major_radius, "torus")
        _validate_positive("minor_radius", minor_radius, "torus")
        if minor_radius >= major_radius:
            raise GeometryError(
                "Torus minor_radius must be strictly smaller than major_radius.",
                operation="torus",
            )
        solid = b3d.Torus(major_radius=major_radius, minor_radius=minor_radius).solid()
        return cls(
            _extract_brep(solid, "torus"), history=(f"torus({major_radius},{minor_radius})",)
        )

    @classmethod
    def capsule(cls, radius: float, length: float, axis: AxisName = "Z") -> Shape:
        """Create a centered rounded capsule (cylinder with hemispherical ends)."""
        _validate_positive("radius", radius, "capsule")
        _validate_positive("length", length, "capsule")
        if length <= 2.0 * radius + _MIN_DIM:
            return cls.sphere(radius)
        cyl_h = length - 2.0 * radius
        cyl = b3d.Cylinder(radius=radius, height=cyl_h).solid()
        cap_top = b3d.Sphere(radius=radius).solid().move(b3d.Location((0.0, 0.0, cyl_h / 2.0)))
        cap_bot = b3d.Sphere(radius=radius).solid().move(b3d.Location((0.0, 0.0, -cyl_h / 2.0)))
        fused = cyl.fuse(cap_top, cap_bot)
        shape = cls(_extract_brep(fused, "capsule"), history=(f"capsule({radius},{length})",))
        ax = _normalize_axis(axis)
        if ax == "X":
            return shape.rotate("Y", 90.0)
        if ax == "Y":
            return shape.rotate("X", 90.0)
        return shape

    @classmethod
    def tube(cls, outer_radius: float, inner_radius: float, height: float) -> Shape:
        """Create a centered hollow cylindrical tube along Z."""
        _validate_positive("outer_radius", outer_radius, "tube")
        _validate_positive("inner_radius", inner_radius, "tube")
        _validate_positive("height", height, "tube")
        if inner_radius >= outer_radius - _MIN_DIM:
            raise GeometryError(
                "Tube inner_radius must be smaller than outer_radius.",
                operation="tube",
            )
        outer = cls.cylinder(outer_radius, height)
        inner = cls.cylinder(inner_radius, height + 0.002)
        return outer.subtract(inner, part_name="tube")

    @classmethod
    def prism(cls, sides: int, radius: float, height: float) -> Shape:
        """Create a centered regular n-sided prism extruded along Z."""
        if sides < 3:
            raise GeometryError("Prism requires at least 3 sides.", operation="prism")
        _validate_positive("radius", radius, "prism")
        _validate_positive("height", height, "prism")
        with b3d.BuildSketch(b3d.Plane.XY.offset(-height / 2.0)) as sk:
            b3d.RegularPolygon(radius=radius, side_count=sides)
        solid = b3d.extrude(sk.sketch, amount=height)
        return cls(_extract_brep(solid, "prism"), history=(f"prism({sides},{radius},{height})",))

    @classmethod
    def stadium(cls, width: float, depth: float, height: float) -> Shape:
        """Create a centered stadium (rounded-end slot) solid extruded along Z."""
        _validate_positive("width", width, "stadium")
        _validate_positive("depth", depth, "stadium")
        _validate_positive("height", height, "stadium")
        cr = min(width, depth) * 0.499
        with b3d.BuildSketch(b3d.Plane.XY.offset(-height / 2.0)) as sk:
            b3d.RectangleRounded(width, depth, cr)
        solid = b3d.extrude(sk.sketch, amount=height)
        return cls(
            _extract_brep(solid, "stadium"),
            history=(f"stadium({width},{depth},{height})",),
        )

    @classmethod
    def extrude_polygon(
        cls,
        points: Sequence[tuple[float, float]],
        height: float,
        fillet_2d: float = 0.0,
        centered_z: bool = True,
    ) -> Shape:
        """Extrude a closed 2D polygon [(x, y), ...] along Z by height in meters."""
        if len(points) < 3:
            raise GeometryError("Polygon requires at least 3 points.", operation="extrude_polygon")
        _validate_positive("height", height, "extrude_polygon")
        z0 = -height / 2.0 if centered_z else 0.0
        vecs = [b3d.Vector(float(x), float(y), z0) for x, y in points]
        wire = b3d.Wire.make_polygon(vecs, close=True)
        face = b3d.Face(wire)
        if fillet_2d > _MIN_DIM:
            try:
                face = b3d.fillet(face.vertices(), radius=fillet_2d)
            except Exception as exc:
                logger.warning("2D polygon fillet skipped: %s", exc)
        solid = b3d.extrude(face, amount=height)
        return cls(
            _extract_brep(solid, "extrude_polygon"),
            history=(f"extrude_polygon({len(points)}pts,{height})",),
        )

    @classmethod
    def revolve(
        cls,
        profile: Sequence[tuple[float, float]],
        axis: AxisName = "Z",
        angle: float = 360.0,
    ) -> Shape:
        """Revolve a 2D (radius, z) profile around the specified axis into a closed Solid."""
        if len(profile) < 2:
            raise GeometryError(
                "Revolve profile needs at least 2 (radius, z) points.", operation="revolve"
            )
        _validate_positive("angle", angle, "revolve")

        cleaned: list[tuple[float, float]] = []
        for r, z in profile:
            rf, zf = float(r), float(z)
            if rf < -1e-9:
                raise GeometryError(f"Revolve radius must be >= 0 (got {rf}).", operation="revolve")
            rf = max(0.0, rf)
            if not cleaned or math.hypot(rf - cleaned[-1][0], zf - cleaned[-1][1]) > 1e-9:
                cleaned.append((rf, zf))

        if len(cleaned) < 2:
            raise GeometryError(
                "Revolve profile collapsed to fewer than 2 distinct points.", operation="revolve"
            )

        is_closed = (
            math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= 1e-7
        )
        if not is_closed:
            if cleaned[-1][0] > 1e-9:
                cleaned.append((0.0, cleaned[-1][1]))
            if cleaned[0][0] > 1e-9:
                cleaned.insert(0, (0.0, cleaned[0][1]))

        vecs = [b3d.Vector(r, 0.0, z) for r, z in cleaned]
        wire = b3d.Wire.make_polygon(vecs, close=True)
        face = b3d.Face(wire)
        try:
            solid = b3d.revolve(face, axis=b3d.Axis.Z, revolution_arc=angle)
        except Exception as exc:
            raise GeometryError(str(exc), operation="revolve") from exc

        shape = cls(
            _extract_brep(solid, "revolve"), history=(f"revolve({len(profile)}pts,{angle}deg)",)
        )
        ax = _normalize_axis(axis)
        if ax == "X":
            return shape.rotate("Y", 90.0)
        if ax == "Y":
            return shape.rotate("X", -90.0)
        return shape

    @classmethod
    def loft(cls, sections: Sequence[Any], ruled: bool = False) -> Shape:
        """Loft a smooth or ruled closed Solid through two or more cross-sections."""
        if len(sections) < 2:
            raise GeometryError("Loft requires at least 2 cross-sections.", operation="loft")
        wires = [_make_section_wire(sec, "loft") for sec in sections]
        try:
            solid = b3d.Solid.loft(wires, ruled=ruled)
        except Exception as exc:
            raise GeometryError(str(exc), operation="loft") from exc
        return cls(_extract_brep(solid, "loft"), history=(f"loft({len(sections)}sections)",))

    @classmethod
    def sweep(
        cls,
        profile: Any,
        path: Sequence[tuple[float, float, float]],
        *,
        smooth: bool = True,
        frenet: bool = False,
    ) -> Shape:
        """Sweep a 2D cross-section profile along a 3D path into a closed Solid."""
        if len(path) < 2:
            raise GeometryError("Sweep path requires at least 2 3D points.", operation="sweep")
        pts = [b3d.Vector(float(p[0]), float(p[1]), float(p[2])) for p in path]
        try:
            if len(pts) == 2 or not smooth:
                edges = [b3d.Edge.make_line(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
                wire = b3d.Wire(edges)
            else:
                spline_pts: list[Any] = list(pts)
                wire = b3d.Wire([b3d.Edge.make_spline(spline_pts)])

            start_pt = wire.position_at(0.0)
            start_tan = wire.tangent_at(0.0)
            plane = b3d.Plane(origin=start_pt, z_dir=start_tan)
            face = _make_profile_face_on_plane(profile, plane, "sweep")
            solid = b3d.sweep(
                face,
                path=wire,
                is_frenet=frenet,
                transition=b3d.Transition.ROUND,
            )
        except GeometryError:
            raise
        except Exception as exc:
            raise GeometryError(str(exc), operation="sweep") from exc
        return cls(_extract_brep(solid, "sweep"), history=(f"sweep({len(path)}pts)",))

    @classmethod
    def pipe(
        cls,
        path: Sequence[tuple[float, float, float]],
        radius: float,
        *,
        inner_radius: float = 0.0,
        smooth: bool = True,
    ) -> Shape:
        """Sweep a circular solid rod or hollow pipe along a 3D spline/polyline path."""
        _validate_positive("radius", radius, "pipe")
        outer = cls.sweep({"shape": "circle", "radius": radius}, path, smooth=smooth)
        if inner_radius <= _MIN_DIM:
            return outer
        if inner_radius >= radius - _MIN_DIM:
            raise GeometryError("Pipe inner_radius must be smaller than radius.", operation="pipe")
        inner = cls.sweep({"shape": "circle", "radius": inner_radius}, path, smooth=smooth)
        return outer.subtract(inner, part_name="pipe")

    # ------------------------------------------------------------------
    # Shelling (REQ-GEO-02)
    # ------------------------------------------------------------------

    def shell(
        self,
        thickness: float,
        open_face: FaceName | Sequence[FaceName] | None = "top",
        *,
        part_name: str | None = None,
    ) -> Shape:
        """Hollow out this Solid inward by thickness, opening the specified face(s)."""
        _validate_positive("thickness", thickness, "shell")
        if self._brep is None:
            raise GeometryError(
                "Shell requires B-Rep geometry.",
                part_name=part_name,
                operation="shell",
            )
        target_solid = self.solid
        bb = self.bbox
        min_dim = min(bb.size_x, bb.size_y, bb.size_z)
        if thickness >= 0.5 * min_dim - _MIN_DIM:
            raise GeometryError(
                f"Shell thickness ({thickness}m) exceeds half the minimum dimension ({min_dim}m).",
                part_name=part_name,
                operation="shell",
            )

        openings: list[b3d.Face] = []
        if open_face is not None:
            face_names = [open_face] if isinstance(open_face, str) else list(open_face)
            all_faces = list(target_solid.faces())
            for fname in face_names:
                picked = _select_extreme_face(all_faces, fname, part_name)
                openings.append(picked)

        last_err: Exception | None = None
        for kind in (b3d.Kind.INTERSECTION, b3d.Kind.ARC):
            try:
                shelled = b3d.offset(
                    target_solid,
                    amount=-thickness,
                    openings=openings if openings else None,
                    kind=kind,
                )
                brep = _extract_brep(shelled, "shell", part_name=part_name)
                return Shape(
                    brep,
                    history=self._history + (f"shell({thickness},{open_face})",),
                )
            except Exception as exc:
                last_err = exc

        raise GeometryError(
            f"B-Rep shell failed: {last_err}",
            part_name=part_name,
            operation="shell",
            hint="Try a slightly smaller thickness or simpler base shape.",
        )

    # ------------------------------------------------------------------
    # Booleans (REQ-GEO-03) with automatic manifold3d fallback
    # ------------------------------------------------------------------

    def _boolean_op(
        self,
        other: Shape,
        op: Literal["union", "subtract", "intersect"],
        part_name: str | None = None,
    ) -> Shape:
        if not isinstance(other, Shape):
            raise GeometryError(
                f"Expected Shape operand for {op}.", part_name=part_name, operation=op
            )

        if self._brep is not None and other._brep is not None:
            try:
                res: Any
                if op == "union":
                    res = self._brep.fuse(other._brep)
                elif op == "subtract":
                    res = self._brep.cut(other._brep)
                else:
                    res = self._brep.intersect(other._brep)
                brep = _extract_brep(res, op, part_name=part_name)
                return Shape(brep, history=self._history + (op,))
            except GeometryError:
                # Re-check via manifold3d only to see if OCCT choked on a valid complex boolean
                # vs. a genuinely empty/degenerate result (which still raises GeometryError).
                pass
            except Exception as exc:
                logger.warning("B-Rep %s failed (%s); attempting manifold3d fallback.", op, exc)

        mesh_res = _manifold_boolean(self.to_trimesh(), other.to_trimesh(), op, part_name=part_name)
        return Shape(
            None,
            mesh_override=mesh_res,
            used_mesh_fallback=True,
            history=self._history + (f"{op}[manifold3d]",),
        )

    def union(self, other: Shape, *, part_name: str | None = None) -> Shape:
        """Return the boolean union of this shape and other."""
        return self._boolean_op(other, "union", part_name=part_name)

    def subtract(self, other: Shape, *, part_name: str | None = None) -> Shape:
        """Return this shape with other subtracted."""
        return self._boolean_op(other, "subtract", part_name=part_name)

    def intersect(self, other: Shape, *, part_name: str | None = None) -> Shape:
        """Return the boolean intersection of this shape and other."""
        return self._boolean_op(other, "intersect", part_name=part_name)

    def __add__(self, other: Shape) -> Shape:
        """Boolean union shorthand (a + b)."""
        return self.union(other)

    def __sub__(self, other: Shape) -> Shape:
        """Boolean subtraction shorthand (a - b)."""
        return self.subtract(other)

    def __and__(self, other: Shape) -> Shape:
        """Boolean intersection shorthand (a & b)."""
        return self.intersect(other)

    # ------------------------------------------------------------------
    # Transforms, Detailing & Feature Helpers
    # ------------------------------------------------------------------

    def translate(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> Shape:
        """Return a translated copy shifted by (dx, dy, dz) in meters."""
        if abs(dx) < 1e-12 and abs(dy) < 1e-12 and abs(dz) < 1e-12:
            return self
        if self._brep is not None:
            moved = self._brep.moved(b3d.Location((dx, dy, dz)))
            return Shape(
                _extract_brep(moved, "translate"),
                history=self._history + (f"translate({dx:.4f},{dy:.4f},{dz:.4f})",),
            )
        assert self._mesh_override is not None
        m = self._mesh_override.copy()
        m.apply_translation([dx, dy, dz])
        return Shape(
            None,
            mesh_override=m,
            used_mesh_fallback=self._used_mesh_fallback,
            history=self._history + (f"translate({dx:.4f},{dy:.4f},{dz:.4f})",),
        )

    def rotate(
        self,
        axis: AxisName | tuple[float, float, float],
        angle_deg: float,
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Shape:
        """Return a rotated copy around axis through origin by angle_deg degrees."""
        if abs(angle_deg) < 1e-12:
            return self
        if isinstance(axis, str):
            ax_name = _normalize_axis(axis)
            direction = (
                (1.0, 0.0, 0.0)
                if ax_name == "X"
                else (0.0, 1.0, 0.0)
                if ax_name == "Y"
                else (0.0, 0.0, 1.0)
            )
        else:
            direction = (float(axis[0]), float(axis[1]), float(axis[2]))
            norm = math.sqrt(direction[0] ** 2 + direction[1] ** 2 + direction[2] ** 2)
            if norm < 1e-12:
                raise GeometryError("Rotation axis vector cannot be zero.", operation="rotate")
            direction = (direction[0] / norm, direction[1] / norm, direction[2] / norm)

        if self._brep is not None:
            b3d_axis = b3d.Axis(b3d.Vector(*origin), b3d.Vector(*direction))
            rotated = self._brep.rotate(b3d_axis, angle_deg)
            return Shape(
                _extract_brep(rotated, "rotate"),
                history=self._history + (f"rotate({axis},{angle_deg:.2f})",),
            )
        assert self._mesh_override is not None
        m = self._mesh_override.copy()
        mat = trimesh.transformations.rotation_matrix(
            math.radians(angle_deg), direction, point=origin
        )
        m.apply_transform(mat)
        return Shape(
            None,
            mesh_override=m,
            used_mesh_fallback=self._used_mesh_fallback,
            history=self._history + (f"rotate({axis},{angle_deg:.2f})",),
        )

    def scale(self, factor: float | tuple[float, float, float]) -> Shape:
        """Return a uniformly or non-uniformly scaled copy around the local bounding-box center."""
        if isinstance(factor, (int, float)):
            sx = sy = sz = float(factor)
        else:
            sx, sy, sz = float(factor[0]), float(factor[1]), float(factor[2])
        _validate_positive("scale_x", sx, "scale")
        _validate_positive("scale_y", sy, "scale")
        _validate_positive("scale_z", sz, "scale")

        cx, cy, cz = self.bbox.center
        if self._brep is not None:
            centered = self._brep.moved(b3d.Location((-cx, -cy, -cz)))
            if abs(sx - sy) < 1e-9 and abs(sy - sz) < 1e-9:
                scaled = centered.scale(sx)
            else:
                gtrsf = gp_GTrsf()
                gtrsf.SetVectorialPart(gp_Mat(sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, sz))
                gtrsf.SetTranslationPart(gp_XYZ(0.0, 0.0, 0.0))
                builder = BRepBuilderAPI_GTransform(centered.wrapped, gtrsf, True)
                scaled_shape = b3d.Shape.cast(builder.Shape())
                scaled = _extract_brep(scaled_shape, "scale")
            restored = scaled.moved(b3d.Location((cx, cy, cz)))
            return Shape(
                _extract_brep(restored, "scale"),
                history=self._history + (f"scale({sx:.4f},{sy:.4f},{sz:.4f})",),
            )
        assert self._mesh_override is not None
        m = self._mesh_override.copy()
        m.apply_translation([-cx, -cy, -cz])
        mat = np.diag([sx, sy, sz, 1.0])
        m.apply_transform(mat)
        m.apply_translation([cx, cy, cz])
        return Shape(
            None,
            mesh_override=m,
            used_mesh_fallback=self._used_mesh_fallback,
            history=self._history + (f"scale({sx:.4f},{sy:.4f},{sz:.4f})",),
        )

    def apply_matrix(self, matrix: np.ndarray) -> Shape:
        """Apply an arbitrary 4x4 affine transformation matrix to this shape."""
        mat = np.asarray(matrix, dtype=np.float64)
        if mat.shape != (4, 4):
            raise GeometryError("Transform matrix must be 4x4.", operation="apply_matrix")
        if self._brep is not None:
            gtrsf = gp_GTrsf()
            gtrsf.SetVectorialPart(
                gp_Mat(
                    float(mat[0, 0]),
                    float(mat[0, 1]),
                    float(mat[0, 2]),
                    float(mat[1, 0]),
                    float(mat[1, 1]),
                    float(mat[1, 2]),
                    float(mat[2, 0]),
                    float(mat[2, 1]),
                    float(mat[2, 2]),
                )
            )
            gtrsf.SetTranslationPart(gp_XYZ(float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3])))
            builder = BRepBuilderAPI_GTransform(self._brep.wrapped, gtrsf, True)
            transformed = b3d.Shape.cast(builder.Shape())
            return Shape(
                _extract_brep(transformed, "apply_matrix"),
                history=self._history + ("apply_matrix",),
            )
        assert self._mesh_override is not None
        m = self._mesh_override.copy()
        m.apply_transform(mat)
        return Shape(
            None,
            mesh_override=m,
            used_mesh_fallback=self._used_mesh_fallback,
            history=self._history + ("apply_matrix",),
        )

    def recenter(self) -> Shape:
        """Return a copy centered at the local origin (0, 0, 0)."""
        cx, cy, cz = self.bbox.center
        return self.translate(-cx, -cy, -cz)

    def fillet(self, radius: float, *, part_name: str | None = None) -> Shape:
        """Fillet all sharp edges of this B-Rep shape by radius in meters."""
        _validate_positive("radius", radius, "fillet")
        if self._brep is None:
            raise GeometryError(
                "Fillet requires B-Rep geometry.", part_name=part_name, operation="fillet"
            )
        try:
            out_solids: list[b3d.Solid] = []
            for s in self.solids:
                edges = list(s.edges())
                out_solids.append(s.fillet(radius, edges) if edges else s)
            brep: b3d.Solid | b3d.Compound = (
                out_solids[0] if len(out_solids) == 1 else b3d.Compound(children=out_solids)
            )
            return Shape(
                _extract_brep(brep, "fillet", part_name=part_name),
                history=self._history + (f"fillet({radius})",),
            )
        except Exception as exc:
            raise GeometryError(str(exc), part_name=part_name, operation="fillet") from exc

    def chamfer(self, size: float, *, part_name: str | None = None) -> Shape:
        """Chamfer all edges of this B-Rep shape by size in meters."""
        _validate_positive("size", size, "chamfer")
        if self._brep is None:
            raise GeometryError(
                "Chamfer requires B-Rep geometry.", part_name=part_name, operation="chamfer"
            )
        try:
            out_solids: list[b3d.Solid] = []
            for s in self.solids:
                edges = list(s.edges())
                out_solids.append(s.chamfer(size, None, edges) if edges else s)
            brep: b3d.Solid | b3d.Compound = (
                out_solids[0] if len(out_solids) == 1 else b3d.Compound(children=out_solids)
            )
            return Shape(
                _extract_brep(brep, "chamfer", part_name=part_name),
                history=self._history + (f"chamfer({size})",),
            )
        except Exception as exc:
            raise GeometryError(str(exc), part_name=part_name, operation="chamfer") from exc

    def cut_hole(
        self,
        diameter: float,
        depth: float,
        face: FaceName = "top",
        offset: tuple[float, float] = (0.0, 0.0),
        *,
        part_name: str | None = None,
    ) -> Shape:
        """Bore a circular hole into the specified face centered at local (u, v) offset."""
        _validate_positive("diameter", diameter, "cut_hole")
        _validate_positive("depth", depth, "cut_hole")
        bb = self.bbox
        cx, cy, cz = bb.center
        r = diameter / 2.0
        extra = 0.002
        bore = Shape.cylinder(r, depth + extra)
        u, v = offset

        if face == "top":
            bore = bore.translate(cx + u, cy + v, bb.max_z - depth / 2.0 + extra / 2.0)
        elif face == "bottom":
            bore = bore.translate(cx + u, cy + v, bb.min_z + depth / 2.0 - extra / 2.0)
        elif face == "front":
            bore = bore.rotate("X", 90.0).translate(
                cx + u, bb.min_y + depth / 2.0 - extra / 2.0, cz + v
            )
        elif face == "back":
            bore = bore.rotate("X", 90.0).translate(
                cx + u, bb.max_y - depth / 2.0 + extra / 2.0, cz + v
            )
        elif face == "left":
            bore = bore.rotate("Y", 90.0).translate(
                bb.min_x + depth / 2.0 - extra / 2.0, cy + u, cz + v
            )
        elif face == "right":
            bore = bore.rotate("Y", 90.0).translate(
                bb.max_x - depth / 2.0 + extra / 2.0, cy + u, cz + v
            )
        else:
            raise GeometryError(
                f"Unknown face '{face}' for cut_hole.", part_name=part_name, operation="cut_hole"
            )

        return self.subtract(bore, part_name=part_name)

    # ------------------------------------------------------------------
    # Structural Operators (REQ-GEO-04)
    # ------------------------------------------------------------------

    def mirror(self, axis: AxisName = "X", *, include_original: bool = True) -> Shape:
        """Mirror across the plane normal to axis ('X'->YZ, 'Y'->XZ, 'Z'->XY)."""
        ax = _normalize_axis(axis)
        plane = b3d.Plane.YZ if ax == "X" else b3d.Plane.XZ if ax == "Y" else b3d.Plane.XY

        if self._brep is not None:
            mirrored = b3d.mirror(self._brep, about=plane)
            if not include_original:
                return Shape(
                    _extract_brep(mirrored, "mirror"), history=self._history + (f"mirror({ax})",)
                )
            all_solids = list(self.solids) + list(_extract_brep(mirrored, "mirror").solids())
            compound = b3d.Compound(children=all_solids)
            return Shape(compound, history=self._history + (f"mirror({ax})",))

        assert self._mesh_override is not None
        scale_vec = [
            -1.0 if ax == "X" else 1.0,
            -1.0 if ax == "Y" else 1.0,
            -1.0 if ax == "Z" else 1.0,
        ]
        m_copy = self._mesh_override.copy()
        m_copy.apply_transform(np.diag([*scale_vec, 1.0]))
        m_copy.invert()
        combined = (
            trimesh.util.concatenate([self._mesh_override, m_copy]) if include_original else m_copy
        )
        assert isinstance(combined, trimesh.Trimesh)
        return Shape(
            None,
            mesh_override=combined,
            used_mesh_fallback=True,
            history=self._history + (f"mirror({ax})",),
        )

    def linear_array(
        self,
        count: int,
        spacing: float,
        axis: AxisName = "X",
        *,
        centered: bool = True,
    ) -> Shape:
        """Replicate this shape count times along axis with step spacing in meters."""
        if count < 1:
            raise GeometryError("linear_array count must be >= 1.", operation="linear_array")
        if count == 1:
            return self
        ax = _normalize_axis(axis)
        start = -0.5 * (count - 1) * spacing if centered else 0.0

        if self._brep is not None:
            solids: list[b3d.Solid] = []
            for i in range(count):
                dist = start + i * spacing
                delta = (
                    dist if ax == "X" else 0.0,
                    dist if ax == "Y" else 0.0,
                    dist if ax == "Z" else 0.0,
                )
                moved = self._brep.moved(b3d.Location(delta))
                solids.extend(moved.solids())
            return Shape(
                b3d.Compound(children=solids),
                history=self._history + (f"linear_array({count},{spacing},{ax})",),
            )

        assert self._mesh_override is not None
        meshes: list[trimesh.Trimesh] = []
        for i in range(count):
            dist = start + i * spacing
            delta_vec = [
                dist if ax == "X" else 0.0,
                dist if ax == "Y" else 0.0,
                dist if ax == "Z" else 0.0,
            ]
            m = self._mesh_override.copy()
            m.apply_translation(delta_vec)
            meshes.append(m)
        combined = trimesh.util.concatenate(meshes)
        assert isinstance(combined, trimesh.Trimesh)
        return Shape(None, mesh_override=combined, used_mesh_fallback=True)

    def radial_array(
        self,
        count: int,
        radius: float = 0.0,
        axis: AxisName = "Z",
        *,
        start_angle_deg: float = 0.0,
    ) -> Shape:
        """Replicate this shape count times evenly around axis at radial offset radius."""
        if count < 1:
            raise GeometryError("radial_array count must be >= 1.", operation="radial_array")
        if radius < 0:
            raise GeometryError("radial_array radius must be >= 0.", operation="radial_array")
        ax = _normalize_axis(axis)
        b3d_ax = _axis_to_b3d(ax)
        step = 360.0 / count

        # Radial translation direction perpendicular to axis
        offset_vec = (radius, 0.0, 0.0) if ax in ("Z", "Y") else (0.0, radius, 0.0)

        if self._brep is not None:
            base_shifted = self._brep.moved(b3d.Location(offset_vec)) if radius > 0 else self._brep
            solids: list[b3d.Solid] = []
            for i in range(count):
                angle = start_angle_deg + i * step
                rotated = base_shifted.rotate(b3d_ax, angle)
                solids.extend(rotated.solids())
            return Shape(
                b3d.Compound(children=solids),
                history=self._history + (f"radial_array({count},{radius},{ax})",),
            )

        assert self._mesh_override is not None
        axis_vec = (
            [1.0, 0.0, 0.0] if ax == "X" else [0.0, 1.0, 0.0] if ax == "Y" else [0.0, 0.0, 1.0]
        )
        meshes: list[trimesh.Trimesh] = []
        for i in range(count):
            m = self._mesh_override.copy()
            if radius > 0:
                m.apply_translation(list(offset_vec))
            angle = start_angle_deg + i * step
            mat = trimesh.transformations.rotation_matrix(math.radians(angle), axis_vec)
            m.apply_transform(mat)
            meshes.append(m)
        combined = trimesh.util.concatenate(meshes)
        assert isinstance(combined, trimesh.Trimesh)
        return Shape(None, mesh_override=combined, used_mesh_fallback=True)


def _select_extreme_face(
    faces: Sequence[b3d.Face],
    face_name: FaceName,
    part_name: str | None,
) -> b3d.Face:
    """Select the face lying at the requested semantic extremum (+Z, -Z, -Y, +Y, -X, +X)."""
    if not faces:
        raise GeometryError("Solid has no faces.", part_name=part_name, operation="shell")

    if face_name == "top":
        return max(faces, key=lambda f: f.center().Z)
    if face_name == "bottom":
        return min(faces, key=lambda f: f.center().Z)
    if face_name == "front":
        return min(faces, key=lambda f: f.center().Y)
    if face_name == "back":
        return max(faces, key=lambda f: f.center().Y)
    if face_name == "left":
        return min(faces, key=lambda f: f.center().X)
    if face_name == "right":
        return max(faces, key=lambda f: f.center().X)
    raise GeometryError(
        f"Unknown open_face '{face_name}'. Expected top/bottom/front/back/left/right.",
        part_name=part_name,
        operation="shell",
    )
