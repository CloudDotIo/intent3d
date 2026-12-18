"""Compact declarative AI-facing DSL for defining multi-part parametric 3D scenes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from intent3d.geometry_kernel import BoundingBox, FaceName, Shape
from intent3d.sockets import (
    Socket,
    canonical_socket_name,
    generate_standard_sockets,
    make_corner_socket,
    make_surface_socket,
)
from intent3d.solver import (
    AlignConstraint,
    Constraint,
    ConstraintSolver,
    DockConstraint,
    FitBetweenConstraint,
    GroundConstraint,
)

if TYPE_CHECKING:
    from intent3d.exporter import CompileResult

_OPPOSITE_FACE: dict[FaceName, FaceName] = {
    "top": "bottom",
    "bottom": "top",
    "front": "back",
    "back": "front",
    "left": "right",
    "right": "left",
}


@dataclass
class Part:
    """Named scene component combining B-Rep geometry, material tag, and semantic sockets."""

    name: str
    shape: Shape
    material: str = "matte_plastic"
    auto_fillet: bool | None = None
    fillet_radius: float | None = None
    tags: tuple[str, ...] = ()
    custom_sockets: dict[str, Socket] = field(default_factory=dict)
    solved_shape: Shape | None = None
    world_matrix: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))

    def __post_init__(self) -> None:
        self._standard_sockets: dict[str, Socket] = generate_standard_sockets(
            self.name,
            self.shape.bbox,
        )

    @property
    def active_shape(self) -> Shape:
        """Return world-space solved shape if compiled/solved, otherwise local shape."""
        return self.solved_shape if self.solved_shape is not None else self.shape

    @property
    def bbox(self) -> BoundingBox:
        """Return world-space bounding box after solve, or local bounding box before solve."""
        return self.active_shape.bbox

    @property
    def local_bbox(self) -> BoundingBox:
        """Return original local bounding box before constraints are solved."""
        return self.shape.bbox

    def add_socket(
        self,
        name: str,
        position: tuple[float, float, float],
        normal: tuple[float, float, float] = (0.0, 0.0, 1.0),
    ) -> Socket:
        """Register a custom semantic socket in local part coordinates."""
        key = name.strip().lower()
        sock = Socket(part_name=self.name, name=key, position=position, normal=normal)
        self.custom_sockets[key] = sock
        return sock

    def socket(self, name: str) -> Socket:
        """Return a named local socket (custom or auto-generated from bounding box)."""
        raw = name.strip().lower()
        if raw in self.custom_sockets:
            return self.custom_sockets[raw]
        canon = canonical_socket_name(raw)
        if canon in self.custom_sockets:
            return self.custom_sockets[canon]
        if canon in self._standard_sockets:
            return self._standard_sockets[canon]
        available = sorted(set(self._standard_sockets) | set(self.custom_sockets))
        raise KeyError(
            f"Unknown socket '{name}' on part '{self.name}'. Available: {', '.join(available)}"
        )

    def world_socket(self, name: str) -> Socket:
        """Return the resolved world-space Socket after scene.solve()."""
        return self.socket(name).transformed(self.world_matrix)

    def bottom_corner(
        self,
        quadrant: str | tuple[int, int],
        inset: float | tuple[float, float] = 0.0,
    ) -> Socket:
        """Return a bottom-face corner socket inset inward by inset meters."""
        return make_corner_socket(
            self.name,
            self.shape.bbox,
            vertical="bottom",
            quadrant=quadrant,
            inset=inset,
        )

    def top_corner(
        self,
        quadrant: str | tuple[int, int],
        inset: float | tuple[float, float] = 0.0,
    ) -> Socket:
        """Return a top-face corner socket inset inward by inset meters."""
        return make_corner_socket(
            self.name,
            self.shape.bbox,
            vertical="top",
            quadrant=quadrant,
            inset=inset,
        )

    def surface(
        self,
        face: FaceName,
        u: float = 0.5,
        v: float = 0.5,
        *,
        offset: float = 0.0,
    ) -> Socket:
        """Return a parametric socket at normalized (u, v) in [0, 1]^2 on the given face."""
        return make_surface_socket(self.name, self.shape.bbox, face, u=u, v=v, offset=offset)


class Scene:
    """Declarative AI-native 3D scene graph compiled via semantic sockets and auto-finishing."""

    def __init__(
        self,
        name: str = "model",
        *,
        auto_fillet: bool = True,
        shadow_gap: float = 0.0015,
        description: str = "",
    ) -> None:
        self.name = name
        self.auto_fillet = auto_fillet
        self.shadow_gap = max(0.0, float(shadow_gap))
        self.description = description
        self._parts: dict[str, Part] = {}
        self._constraints: list[Constraint] = []
        self._solved: bool = False

    @property
    def parts(self) -> dict[str, Part]:
        """Return registered parts keyed by unique name."""
        return dict(self._parts)

    @property
    def constraints(self) -> list[Constraint]:
        """Return declared spatial constraints in registration order."""
        return list(self._constraints)

    def part(self, name: str) -> Part:
        """Look up a registered part by name."""
        if name not in self._parts:
            raise KeyError(f"Part '{name}' does not exist in scene '{self.name}'.")
        return self._parts[name]

    def add(
        self,
        name: str,
        shape: Shape,
        material: str = "matte_plastic",
        *,
        auto_fillet: bool | None = None,
        fillet_radius: float | None = None,
        tags: Sequence[str] = (),
    ) -> Part:
        """Register a named geometry part with a semantic material preset."""
        if not name or not name.strip():
            raise ValueError("Part name must be a non-empty string.")
        if name in self._parts:
            raise ValueError(f"Duplicate part name '{name}' in scene '{self.name}'.")
        part = Part(
            name=name,
            shape=shape,
            material=material,
            auto_fillet=auto_fillet,
            fillet_radius=fillet_radius,
            tags=tuple(tags),
        )
        self._parts[name] = part
        self._solved = False
        return part

    def ground(self, *parts: Part, elevation: float = 0.0) -> Scene:
        """Place one or more parts so their bounding-box min_z sits exactly at elevation."""
        for p in parts:
            self._constraints.append(GroundConstraint(part_name=p.name, elevation=elevation))
        self._solved = False
        return self

    def dock(
        self,
        src_socket: Socket,
        dst_socket: Socket,
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        align_normal: bool = False,
        rotation_deg: float = 0.0,
    ) -> Scene:
        """Dock src_socket onto dst_socket + offset (optionally aligning normals face-to-face)."""
        self._constraints.append(
            DockConstraint(
                src_socket=src_socket,
                dst_socket=dst_socket,
                offset=(float(offset[0]), float(offset[1]), float(offset[2])),
                align_normal=align_normal,
                rotation_deg=float(rotation_deg),
            )
        )
        self._solved = False
        return self

    def align(
        self,
        part: Part,
        target: Part,
        axes: str | Sequence[str] = "xy",
        *,
        mode: Literal["center", "min", "max"] = "center",
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Scene:
        """Align part to target along the requested axes ('x', 'y', 'z', 'xy', 'xyz')."""
        parsed: list[Literal["x", "y", "z"]] = []
        raw_axes = list(axes.lower()) if isinstance(axes, str) else [a.lower() for a in axes]
        for ax in raw_axes:
            if ax not in ("x", "y", "z"):
                raise ValueError(f"Invalid align axis '{ax}'. Expected subset of x, y, z.")
            if ax not in parsed:
                parsed.append(ax)  # type: ignore[arg-type]
        if not parsed:
            raise ValueError("align() requires at least one axis.")
        self._constraints.append(
            AlignConstraint(
                part_name=part.name,
                target_name=target.name,
                axes=tuple(parsed),
                mode=mode,
                offset=(float(offset[0]), float(offset[1]), float(offset[2])),
            )
        )
        self._solved = False
        return self

    def fit_between(
        self,
        part: Part,
        socket_a: Socket,
        socket_b: Socket,
        *,
        axis: Literal["X", "Y", "Z"] | None = None,
        radius_scale: bool = False,
        inset: float = 0.0,
    ) -> Scene:
        """Orient and stretch part so it spans cleanly between socket_a and socket_b."""
        self._constraints.append(
            FitBetweenConstraint(
                part_name=part.name,
                socket_a=socket_a,
                socket_b=socket_b,
                axis=axis,
                radius_scale=radius_scale,
                inset=float(inset),
            )
        )
        self._solved = False
        return self

    def place_on(
        self,
        part: Part,
        target: Part,
        *,
        face: FaceName = "top",
        u: float = 0.5,
        v: float = 0.5,
        offset: float = 0.0,
        src_socket: str | None = None,
        align_normal: bool = False,
    ) -> Scene:
        """Ergonomic shorthand docking part onto normalized (u, v) on target's face."""
        attach_name = src_socket if src_socket is not None else _OPPOSITE_FACE[face]
        dst = target.surface(face, u=u, v=v, offset=offset)
        return self.dock(part.socket(attach_name), dst, align_normal=align_normal)

    def stack(
        self,
        *parts: Part,
        gap: float = 0.0,
        anchor: str = "center",
    ) -> Scene:
        """Stack parts vertically bottom-to-top using socket docking."""
        if len(parts) < 2:
            return self
        src_name = "bottom" if anchor == "center" else f"bottom_{anchor}"
        dst_name = "top" if anchor == "center" else f"top_{anchor}"
        for lower, upper in zip(parts[:-1], parts[1:], strict=True):
            self.dock(upper.socket(src_name), lower.socket(dst_name), offset=(0.0, 0.0, gap))
        return self

    def add_corner_legs(
        self,
        prefix: str,
        target: Part,
        leg_shape: Shape,
        *,
        inset: float | tuple[float, float] = 0.04,
        material: str = "matte_black_metal",
        splay_deg: float = 0.0,
        auto_fillet: bool | None = None,
    ) -> list[Part]:
        """Add 4 corner legs docked cleanly to target's bottom_corner sockets."""
        quadrants: list[tuple[str, int, int]] = [
            ("fl", -1, -1),
            ("fr", 1, -1),
            ("bl", -1, 1),
            ("br", 1, 1),
        ]
        created: list[Part] = []
        for qname, sx, sy in quadrants:
            shape = leg_shape
            if abs(splay_deg) > 1e-6:
                shape = shape.rotate("X", sy * splay_deg).rotate("Y", -sx * splay_deg)
            leg = self.add(
                f"{prefix}_{qname}",
                shape,
                material=material,
                auto_fillet=auto_fillet,
            )
            self.dock(leg.socket("top"), target.bottom_corner(qname, inset=inset))
            created.append(leg)
        return created

    def solve(self) -> dict[str, Part]:
        """Solve the topological constraint graph and update all part world geometries."""
        solver = ConstraintSolver(
            {name: p.shape for name, p in self._parts.items()},
            self._constraints,
        )
        solved_states = solver.solve()
        for name, state in solved_states.items():
            part = self._parts[name]
            part.solved_shape = state.shape
            part.world_matrix = state.world_matrix
        self._solved = True
        return self.parts

    def compile(
        self,
        output_dir: str | Path = "exports",
        *,
        export_glb: bool = True,
        export_stl: bool = True,
        export_step: bool = True,
        notify_preview: bool = True,
        preview_url: str = "http://127.0.0.1:8765/api/notify",
    ) -> CompileResult:
        """Solve constraints, run auto-finisher & physics checks, bake materials, and export."""
        from intent3d.exporter import compile_scene

        return compile_scene(
            self,
            output_dir=Path(output_dir),
            export_glb=export_glb,
            export_stl=export_stl,
            export_step=export_step,
            notify_preview=notify_preview,
            preview_url=preview_url,
        )
