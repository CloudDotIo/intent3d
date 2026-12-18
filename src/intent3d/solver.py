"""Topological constraint solver for socket-based spatial assembly without world coordinates."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import trimesh

from intent3d.geometry_kernel import Shape
from intent3d.sockets import Socket


class ConstraintError(RuntimeError):
    """Raised when a spatial constraint cannot be resolved."""


class CyclicConstraintError(ConstraintError):
    """Raised when the constraint dependency graph contains a cycle."""

    def __init__(self, cycle: list[str]) -> None:
        self.cycle = cycle
        chain = " -> ".join(cycle)
        super().__init__(f"Cyclic constraint dependency detected: {chain}")


@dataclass(frozen=True)
class GroundConstraint:
    """Place a part so its bounding-box min_z equals elevation (default 0.0)."""

    part_name: str
    elevation: float = 0.0


@dataclass(frozen=True)
class DockConstraint:
    """Position src_socket onto dst_socket + offset, with optional normal alignment."""

    src_socket: Socket
    dst_socket: Socket
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    align_normal: bool = False
    rotation_deg: float = 0.0


@dataclass(frozen=True)
class AlignConstraint:
    """Align selected axes (x/y/z) of part_name to target_name."""

    part_name: str
    target_name: str
    axes: tuple[Literal["x", "y", "z"], ...] = ("x", "y")
    mode: Literal["center", "min", "max"] = "center"
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class FitBetweenConstraint:
    """Orient, scale, and position part_name to span exactly from socket_a to socket_b."""

    part_name: str
    socket_a: Socket
    socket_b: Socket
    axis: Literal["X", "Y", "Z"] | None = None
    radius_scale: bool = False
    inset: float = 0.0


Constraint = GroundConstraint | DockConstraint | AlignConstraint | FitBetweenConstraint


@dataclass
class SolvedPartState:
    """Resolved world-space geometry and affine transform for one part."""

    name: str
    shape: Shape
    world_matrix: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))


def _axis_angle_between(
    vec_from: tuple[float, float, float],
    vec_to: tuple[float, float, float],
) -> tuple[tuple[float, float, float], float] | None:
    """Compute minimal (unit_axis, angle_deg) rotating vec_from onto vec_to."""
    a = np.asarray(vec_from, dtype=np.float64)
    b = np.asarray(vec_to, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return None
    a /= na
    b /= nb
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return None
    if dot < -1.0 + 1e-9:
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        perp = np.cross(a, ref)
        perp /= float(np.linalg.norm(perp))
        return ((float(perp[0]), float(perp[1]), float(perp[2])), 180.0)
    cross = np.cross(a, b)
    axis = cross / float(np.linalg.norm(cross))
    angle_deg = math.degrees(math.acos(dot))
    return ((float(axis[0]), float(axis[1]), float(axis[2])), angle_deg)


def _find_cycle(nodes: list[str], adj: dict[str, list[str]]) -> list[str]:
    """Return an explicit cycle path [u, ..., u] if a directed cycle exists, else []."""
    color: dict[str, int] = {n: 0 for n in nodes}  # 0=white, 1=gray, 2=black
    parent: dict[str, str | None] = {n: None for n in nodes}

    def dfs(u: str) -> list[str]:
        color[u] = 1
        for v in adj.get(u, ()):
            if color[v] == 1:
                cycle = [v, u]
                cur = parent[u]
                while cur is not None and cur != v:
                    cycle.append(cur)
                    cur = parent[cur]
                if cur == v:
                    cycle.append(v)
                cycle.reverse()
                return cycle
            if color[v] == 0:
                parent[v] = u
                found = dfs(v)
                if found:
                    return found
        color[u] = 2
        return []

    for node in nodes:
        if color[node] == 0:
            found = dfs(node)
            if found:
                return found
    return []


class ConstraintSolver:
    """Directed-graph topological solver for Ground, Dock, Align, and FitBetween constraints."""

    def __init__(self, part_shapes: dict[str, Shape], constraints: list[Constraint]) -> None:
        self._part_shapes = part_shapes
        self._constraints = constraints

    def _validate_part_exists(self, name: str) -> None:
        if name not in self._part_shapes:
            raise ConstraintError(f"Constraint references unknown part '{name}'.")

    def _constraint_owner_and_deps(self, constraint: Constraint) -> tuple[str, list[str]]:
        if isinstance(constraint, GroundConstraint):
            self._validate_part_exists(constraint.part_name)
            return (constraint.part_name, [])
        if isinstance(constraint, DockConstraint):
            src = constraint.src_socket.part_name
            dst = constraint.dst_socket.part_name
            self._validate_part_exists(src)
            self._validate_part_exists(dst)
            return (src, [dst])
        if isinstance(constraint, AlignConstraint):
            self._validate_part_exists(constraint.part_name)
            self._validate_part_exists(constraint.target_name)
            return (constraint.part_name, [constraint.target_name])
        if isinstance(constraint, FitBetweenConstraint):
            p = constraint.part_name
            a = constraint.socket_a.part_name
            b = constraint.socket_b.part_name
            self._validate_part_exists(p)
            self._validate_part_exists(a)
            self._validate_part_exists(b)
            deps = [a] if a == b else [a, b]
            return (p, deps)
        raise ConstraintError(f"Unsupported constraint type: {type(constraint).__name__}")

    def topological_order(self) -> list[str]:
        """Compute deterministic topological solve order or raise CyclicConstraintError."""
        nodes = list(self._part_shapes.keys())
        adj: dict[str, list[str]] = defaultdict(list)
        in_degree: dict[str, int] = {n: 0 for n in nodes}
        seen_edges: set[tuple[str, str]] = set()

        for c in self._constraints:
            owner, deps = self._constraint_owner_and_deps(c)
            for dep in deps:
                if dep == owner:
                    raise CyclicConstraintError([owner, owner])
                edge = (dep, owner)
                if edge not in seen_edges:
                    seen_edges.add(edge)
                    adj[dep].append(owner)
                    in_degree[owner] += 1

        queue: deque[str] = deque(n for n in nodes if in_degree[n] == 0)
        order: list[str] = []
        while queue:
            u = queue.popleft()
            order.append(u)
            for v in adj[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    queue.append(v)

        if len(order) != len(nodes):
            cycle = _find_cycle(nodes, adj)
            if not cycle:
                remaining = [n for n in nodes if n not in set(order)]
                cycle = [*remaining, remaining[0]]
            raise CyclicConstraintError(cycle)

        return order

    def solve(self) -> dict[str, SolvedPartState]:
        """Resolve all constraints in topological order and return world-space part states."""
        order = self.topological_order()
        by_owner: dict[str, list[Constraint]] = defaultdict(list)
        for c in self._constraints:
            owner, _ = self._constraint_owner_and_deps(c)
            by_owner[owner].append(c)

        states: dict[str, SolvedPartState] = {
            name: SolvedPartState(name=name, shape=shape)
            for name, shape in self._part_shapes.items()
        }

        for part_name in order:
            state = states[part_name]
            for constraint in by_owner.get(part_name, ()):
                self._apply_constraint(state, constraint, states)

        return states

    def _apply_translation(self, state: SolvedPartState, dx: float, dy: float, dz: float) -> None:
        if abs(dx) < 1e-12 and abs(dy) < 1e-12 and abs(dz) < 1e-12:
            return
        t_mat = np.eye(4, dtype=np.float64)
        t_mat[0, 3] = dx
        t_mat[1, 3] = dy
        t_mat[2, 3] = dz
        state.world_matrix = t_mat @ state.world_matrix
        state.shape = state.shape.translate(dx, dy, dz)

    def _apply_rotation(
        self,
        state: SolvedPartState,
        axis: tuple[float, float, float],
        angle_deg: float,
        origin: tuple[float, float, float],
    ) -> None:
        if abs(angle_deg) < 1e-12:
            return
        r_mat = trimesh.transformations.rotation_matrix(
            math.radians(angle_deg),
            axis,
            point=origin,
        )
        state.world_matrix = r_mat @ state.world_matrix
        state.shape = state.shape.rotate(axis, angle_deg, origin=origin)

    def _apply_constraint(
        self,
        state: SolvedPartState,
        constraint: Constraint,
        states: dict[str, SolvedPartState],
    ) -> None:
        if isinstance(constraint, GroundConstraint):
            dz = constraint.elevation - state.shape.bbox.min_z
            self._apply_translation(state, 0.0, 0.0, dz)
            return

        if isinstance(constraint, DockConstraint):
            dst_state = states[constraint.dst_socket.part_name]
            dst_world = constraint.dst_socket.transformed(dst_state.world_matrix)
            src_world = constraint.src_socket.transformed(state.world_matrix)

            if constraint.align_normal:
                target_norm = (
                    -dst_world.normal[0],
                    -dst_world.normal[1],
                    -dst_world.normal[2],
                )
                rot = _axis_angle_between(src_world.normal, target_norm)
                if rot is not None:
                    self._apply_rotation(state, rot[0], rot[1], origin=src_world.position)
                    src_world = constraint.src_socket.transformed(state.world_matrix)

            if abs(constraint.rotation_deg) > 1e-9:
                spin_axis = dst_world.normal if constraint.align_normal else (0.0, 0.0, 1.0)
                self._apply_rotation(
                    state,
                    spin_axis,
                    constraint.rotation_deg,
                    origin=src_world.position,
                )
                src_world = constraint.src_socket.transformed(state.world_matrix)

            ox, oy, oz = constraint.offset
            dx = (dst_world.position[0] + ox) - src_world.position[0]
            dy = (dst_world.position[1] + oy) - src_world.position[1]
            dz = (dst_world.position[2] + oz) - src_world.position[2]
            self._apply_translation(state, dx, dy, dz)
            return

        if isinstance(constraint, AlignConstraint):
            target_bb = states[constraint.target_name].shape.bbox
            cur_bb = state.shape.bbox
            ox, oy, oz = constraint.offset

            def axis_delta(ax: Literal["x", "y", "z"], off: float) -> float:
                if ax not in constraint.axes:
                    return 0.0
                idx = {"x": 0, "y": 1, "z": 2}[ax]
                if constraint.mode == "min":
                    return (target_bb.min_point[idx] - cur_bb.min_point[idx]) + off
                if constraint.mode == "max":
                    return (target_bb.max_point[idx] - cur_bb.max_point[idx]) + off
                return (target_bb.center[idx] - cur_bb.center[idx]) + off

            self._apply_translation(
                state,
                axis_delta("x", ox),
                axis_delta("y", oy),
                axis_delta("z", oz),
            )
            return

        if isinstance(constraint, FitBetweenConstraint):
            state_a = states[constraint.socket_a.part_name]
            state_b = states[constraint.socket_b.part_name]
            pa = np.array(
                constraint.socket_a.transformed(state_a.world_matrix).position,
                dtype=np.float64,
            )
            pb = np.array(
                constraint.socket_b.transformed(state_b.world_matrix).position,
                dtype=np.float64,
            )
            delta = pb - pa
            dist = float(np.linalg.norm(delta))
            target_len = dist - 2.0 * constraint.inset
            if target_len <= 1e-6:
                raise ConstraintError(
                    f"fit_between for '{state.name}' has non-positive target span "
                    f"({target_len:.6f}m between {constraint.socket_a.part_name}."
                    f"{constraint.socket_a.name} and {constraint.socket_b.part_name}."
                    f"{constraint.socket_b.name})."
                )

            direction = delta / dist
            midpoint = 0.5 * (pa + pb)

            bb = state.shape.bbox
            cx, cy, cz = bb.center

            # Choose primary axis to stretch/align
            if constraint.axis is not None:
                primary: Literal["X", "Y", "Z"] = constraint.axis
            else:
                extents: dict[Literal["X", "Y", "Z"], float] = {
                    "Z": bb.size_z,
                    "X": bb.size_x,
                    "Y": bb.size_y,
                }
                primary = max(extents, key=lambda k: extents[k])

            local_len = {"X": bb.size_x, "Y": bb.size_y, "Z": bb.size_z}[primary]
            if local_len <= 1e-9:
                raise ConstraintError(
                    f"fit_between part '{state.name}' has zero extent along axis {primary}."
                )

            scale_ratio = target_len / local_len
            if constraint.radius_scale:
                scale_tuple = (scale_ratio, scale_ratio, scale_ratio)
            else:
                scale_tuple = (
                    scale_ratio if primary == "X" else 1.0,
                    scale_ratio if primary == "Y" else 1.0,
                    scale_ratio if primary == "Z" else 1.0,
                )

            # Center locally at origin, scale, align primary axis, and move to midpoint.
            self._apply_translation(state, -cx, -cy, -cz)

            s_mat = np.diag([scale_tuple[0], scale_tuple[1], scale_tuple[2], 1.0])
            state.world_matrix = s_mat @ state.world_matrix
            state.shape = state.shape.scale(scale_tuple)

            local_axis_vec = {
                "X": (1.0, 0.0, 0.0),
                "Y": (0.0, 1.0, 0.0),
                "Z": (0.0, 0.0, 1.0),
            }[primary]
            rot = _axis_angle_between(
                local_axis_vec,
                (float(direction[0]), float(direction[1]), float(direction[2])),
            )
            if rot is not None:
                self._apply_rotation(state, rot[0], rot[1], origin=(0.0, 0.0, 0.0))

            new_center = state.shape.bbox.center
            self._apply_translation(
                state,
                float(midpoint[0]) - new_center[0],
                float(midpoint[1]) - new_center[1],
                float(midpoint[2]) - new_center[2],
            )
            return

        raise ConstraintError(f"Unhandled constraint: {constraint!r}")
