"""Auto-finishing compiler: crash-proof auto-fillet, shadow gaps, and physics diagnostics."""

from __future__ import annotations

import json
import logging
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import build123d as b3d
import manifold3d
import numpy as np
import trimesh
from scipy.spatial import ConvexHull, cKDTree

from intent3d.dsl import Scene
from intent3d.geometry_kernel import BoundingBox, Shape

logger = logging.getLogger(__name__)

# Material category auto-fillet radii in meters (REQ-FIN-01)
CATEGORY_FILLET_RADIUS: dict[str, float] = {
    "metal": 0.0008,
    "wood": 0.0025,
    "plastic": 0.0015,
    "ceramic": 0.0020,
    "glass": 0.0010,
    "stone": 0.0018,
    "leather": 0.0030,
    "rubber": 0.0020,
    "fabric": 0.0030,
}

# Material name -> category lookup (covers all 15+ required and bonus presets)
MATERIAL_CATEGORIES: dict[str, str] = {
    "brushed_steel": "metal",
    "chrome": "metal",
    "matte_black_metal": "metal",
    "anodized_aluminum": "metal",
    "brass": "metal",
    "copper": "metal",
    "gold_brushed": "metal",
    "titanium": "metal",
    "cast_iron": "metal",
    "oak_wood": "wood",
    "walnut_wood": "wood",
    "walnut_dark": "wood",
    "ash_wood": "wood",
    "cork": "wood",
    "matte_plastic": "plastic",
    "glossy_plastic": "plastic",
    "carbon_fiber": "plastic",
    "sage_enamel": "plastic",
    "emissive_warm": "plastic",
    "emissive_amber": "plastic",
    "emissive_cool": "plastic",
    "ceramic_white": "ceramic",
    "ceramic_espresso": "ceramic",
    "terracotta": "ceramic",
    "marble_white": "ceramic",
    "concrete": "stone",
    "glass": "glass",
    "frosted_glass": "glass",
    "leather_brown": "leather",
    "leather_black": "leather",
    "rubber_matte": "rubber",
    "fabric_gray": "fabric",
    "boucle_cream": "fabric",
}

# Realistic physical densities in kg/m^3 for mass-weighted center-of-mass stability analysis
MATERIAL_DENSITY_KG_M3: dict[str, float] = {
    "brushed_steel": 7900.0,
    "chrome": 7190.0,
    "matte_black_metal": 7850.0,
    "anodized_aluminum": 2700.0,
    "brass": 8500.0,
    "copper": 8960.0,
    "gold_brushed": 19300.0,
    "titanium": 4500.0,
    "cast_iron": 7200.0,
    "oak_wood": 720.0,
    "walnut_wood": 640.0,
    "walnut_dark": 660.0,
    "ash_wood": 680.0,
    "cork": 240.0,
    "matte_plastic": 1150.0,
    "glossy_plastic": 1180.0,
    "carbon_fiber": 1600.0,
    "sage_enamel": 2500.0,
    "emissive_warm": 1200.0,
    "emissive_amber": 1200.0,
    "emissive_cool": 1200.0,
    "ceramic_white": 2400.0,
    "ceramic_espresso": 2400.0,
    "terracotta": 1950.0,
    "marble_white": 2700.0,
    "concrete": 2400.0,
    "glass": 2500.0,
    "frosted_glass": 2500.0,
    "leather_brown": 860.0,
    "leather_black": 860.0,
    "rubber_matte": 1200.0,
    "fabric_gray": 450.0,
    "boucle_cream": 420.0,
}

_CONTACT_TOLERANCE_M = 0.002
_GROUND_TOLERANCE_M = 0.002
_COLLISION_PENETRATION_TOL_M = 0.0005
_COLLISION_VOLUME_TOL_M3 = 1e-7
_FILLET_FALLBACK_FACTORS = (1.0, 0.5, 0.25, 0.1, 0.05)


@dataclass(frozen=True)
class FilletWarning:
    """Structured record of any auto-fillet fallback or skip event."""

    part_name: str
    requested_radius_m: float
    applied_radius_m: float
    status: Literal["reduced_radius", "partial_edges", "skipped"]
    message: str


@dataclass(frozen=True)
class CollisionRecord:
    """Detected unintended volumetric overlap between two distinct parts."""

    part_a: str
    part_b: str
    overlap_volume_cm3: float
    penetration_depth_mm: float


@dataclass(frozen=True)
class PartSummary:
    """Spatial and physical diagnostics for an individual compiled part."""

    name: str
    material: str
    bbox_m: dict[str, float]
    center_m: tuple[float, float, float]
    volume_cm3: float
    mass_kg: float
    triangle_count: int
    is_watertight: bool
    is_grounded: bool


@dataclass
class CompileReport:
    """JSON-serializable compilation, finishing, and physics diagnostic report (REQ-FIN-04)."""

    scene_name: str
    overall_bbox_m: dict[str, float]
    floating_parts: list[str]
    unintended_collisions: list[CollisionRecord]
    center_of_mass: tuple[float, float, float]
    is_stable: bool
    fillet_warnings: list[FilletWarning] = field(default_factory=list)
    total_mass_kg: float = 0.0
    stability_margin_m: float = 0.0
    support_polygon_area_m2: float = 0.0
    shadow_gaps_applied: int = 0
    part_summaries: dict[str, PartSummary] = field(default_factory=dict)
    suggestions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert report to a JSON-serializable dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize report to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)


@dataclass
class FinishedPart:
    """Post-finisher B-Rep + tessellated mesh representation for one scene part."""

    name: str
    material: str
    shape: Shape
    mesh: trimesh.Trimesh
    analysis_mesh: trimesh.Trimesh


@dataclass
class FinishResult:
    """Complete output of the AutoFinisher compiler pass."""

    parts: dict[str, FinishedPart]
    report: CompileReport


def resolve_material_category(material_name: str) -> str:
    """Resolve a preset or custom material name to its physical/fillet category."""
    key = material_name.strip().lower()
    if key in MATERIAL_CATEGORIES:
        return MATERIAL_CATEGORIES[key]
    for token, cat in (
        ("steel", "metal"),
        ("metal", "metal"),
        ("chrome", "metal"),
        ("alum", "metal"),
        ("brass", "metal"),
        ("copper", "metal"),
        ("iron", "metal"),
        ("gold", "metal"),
        ("wood", "wood"),
        ("oak", "wood"),
        ("walnut", "wood"),
        ("ceramic", "ceramic"),
        ("porcelain", "ceramic"),
        ("glass", "glass"),
        ("concrete", "stone"),
        ("stone", "stone"),
        ("marble", "ceramic"),
        ("leather", "leather"),
        ("rubber", "rubber"),
        ("fabric", "fabric"),
        ("cloth", "fabric"),
    ):
        if token in key:
            return cat
    return "plastic"


def default_fillet_radius(material_name: str) -> float:
    """Return the material-aware default auto-fillet radius in meters."""
    category = resolve_material_category(material_name)
    return CATEGORY_FILLET_RADIUS.get(category, 0.0015)


def material_density(material_name: str) -> float:
    """Return physical density in kg/m^3 for a material preset."""
    key = material_name.strip().lower()
    if key in MATERIAL_DENSITY_KG_M3:
        return MATERIAL_DENSITY_KG_M3[key]
    cat_defaults = {
        "metal": 7800.0,
        "wood": 680.0,
        "plastic": 1150.0,
        "ceramic": 2400.0,
        "glass": 2500.0,
        "stone": 2400.0,
        "leather": 860.0,
        "rubber": 1200.0,
        "fabric": 450.0,
    }
    return cat_defaults.get(resolve_material_category(key), 1150.0)


def _select_sharp_edges(solid: b3d.Solid) -> list[b3d.Edge]:
    """Select non-seam sharp edges shared by two distinct faces (empty for spheres/tori)."""
    sharp: list[b3d.Edge] = []
    all_edges = list(solid.edges())
    all_faces = list(solid.faces())
    if len(all_faces) <= 1:
        return []
    for edge in all_edges:
        try:
            if edge.length <= 1e-6:
                continue
            adj_faces = [f for f in all_faces if edge in f.edges()]
            if len(adj_faces) != 2:
                continue
            mid = edge.position_at(0.5)
            n1 = adj_faces[0].normal_at(mid)
            n2 = adj_faces[1].normal_at(mid)
            if abs(float(n1.dot(n2))) < 0.996:
                sharp.append(edge)
        except Exception:
            sharp.append(edge)
    return sharp


def _try_fillet_solid(
    solid: b3d.Solid,
    edges: list[b3d.Edge],
    radius: float,
    orig_vol: float,
    orig_diag: float,
) -> b3d.Solid | None:
    """Attempt OCCT fillet and verify resulting solid is valid and geometrically sane."""
    try:
        res = solid.fillet(radius, edges)
        solids = [res] if isinstance(res, b3d.Solid) else list(res.solids())
        if len(solids) != 1:
            return None
        cand = solids[0]
        if not cand.is_valid:
            return None
        vol = float(cand.volume)
        if vol <= 1e-12 or vol > orig_vol * 1.15:
            return None
        bb = BoundingBox.from_b3d_bbox(cand.bounding_box())
        diag = math.sqrt(bb.size_x**2 + bb.size_y**2 + bb.size_z**2)
        if diag > orig_diag * 1.15:
            return None
        return cand
    except Exception:
        return None


def auto_fillet_shape(
    shape: Shape,
    radius: float,
    *,
    part_name: str,
) -> tuple[Shape, FilletWarning | None]:
    """Apply crash-proof auto-fillet with progressive radius fallback and selective edge retry.

    Guarantees (REQ-FIN-02): never raises an exception that aborts a build.
    """
    if radius <= 1e-7 or shape.brep is None:
        return (shape, None)

    solids = shape.solids
    if not solids:
        return (shape, None)

    filleted_solids: list[b3d.Solid] = []
    worst_warning: FilletWarning | None = None

    for solid in solids:
        orig_vol = float(solid.volume)
        bb = BoundingBox.from_b3d_bbox(solid.bounding_box())
        orig_diag = math.sqrt(bb.size_x**2 + bb.size_y**2 + bb.size_z**2)
        min_dim = min(bb.size_x, bb.size_y, bb.size_z)
        sharp_edges = _select_sharp_edges(solid)
        if not sharp_edges:
            filleted_solids.append(solid)
            continue

        applied_solid: b3d.Solid | None = None
        applied_radius = 0.0

        # Build candidate radii: requested factors plus a safe clamp against min_dim
        candidates: list[float] = []
        for factor in _FILLET_FALLBACK_FACTORS:
            r_cand = radius * factor
            if r_cand > 1e-6 and r_cand < 0.48 * min_dim:
                candidates.append(r_cand)
        safe_cap = 0.25 * min_dim
        if not candidates and safe_cap > 1e-6:
            candidates = [safe_cap, safe_cap * 0.5, safe_cap * 0.25]

        # If requested radius itself is physically smaller than 0.48*min_dim, try exact first
        for cand_r in candidates:
            attempt = _try_fillet_solid(solid, sharp_edges, cand_r, orig_vol, orig_diag)
            if attempt is not None:
                applied_solid = attempt
                applied_radius = cand_r
                break

        if applied_solid is not None:
            filleted_solids.append(applied_solid)
            if applied_radius < radius * 0.99:
                worst_warning = FilletWarning(
                    part_name=part_name,
                    requested_radius_m=round(radius, 6),
                    applied_radius_m=round(applied_radius, 6),
                    status="reduced_radius",
                    message=(
                        f"Part '{part_name}' auto-fillet reduced from "
                        f"{radius * 1000:.2f}mm to {applied_radius * 1000:.2f}mm."
                    ),
                )
            continue

        # Tier 2 fallback: selective per-edge filleting skipping problematic individual edges
        partial_solid = solid
        partial_r = min(radius * 0.25, 0.2 * min_dim)
        succeeded_edges = 0
        if partial_r > 1e-6 and len(sharp_edges) <= 48:
            # Sort longest edges first (major silhouette edges matter most visually)
            ordered_edges = sorted(sharp_edges, key=lambda e: float(e.length), reverse=True)
            for idx in range(min(len(ordered_edges), 16)):
                cur_edges = _select_sharp_edges(partial_solid)
                if idx >= len(cur_edges):
                    break
                cur_ordered = sorted(cur_edges, key=lambda e: float(e.length), reverse=True)
                attempt = _try_fillet_solid(
                    partial_solid,
                    [cur_ordered[idx]],
                    partial_r,
                    float(partial_solid.volume),
                    orig_diag,
                )
                if attempt is not None:
                    partial_solid = attempt
                    succeeded_edges += 1

        if succeeded_edges > 0:
            filleted_solids.append(partial_solid)
            worst_warning = FilletWarning(
                part_name=part_name,
                requested_radius_m=round(radius, 6),
                applied_radius_m=round(partial_r, 6),
                status="partial_edges",
                message=(
                    f"Part '{part_name}' applied selective fillet ({partial_r * 1000:.2f}mm) "
                    f"to {succeeded_edges} edge(s); skipped complex junctions."
                ),
            )
        else:
            filleted_solids.append(solid)
            worst_warning = FilletWarning(
                part_name=part_name,
                requested_radius_m=round(radius, 6),
                applied_radius_m=0.0,
                status="skipped",
                message=(
                    f"Part '{part_name}' auto-fillet skipped (requested {radius * 1000:.2f}mm "
                    "incompatible with topology); original solid preserved."
                ),
            )

    new_brep: b3d.Solid | b3d.Compound = (
        filleted_solids[0] if len(filleted_solids) == 1 else b3d.Compound(children=filleted_solids)
    )
    return (
        Shape(new_brep, history=shape.history + (f"auto_fillet({radius:.5f})",)),
        worst_warning,
    )


def _aabb_gap(a: BoundingBox, b: BoundingBox) -> float:
    """Return Euclidean gap between two axis-aligned bounding boxes (0 if overlapping/touching)."""
    dx = max(0.0, max(a.min_x - b.max_x, b.min_x - a.max_x))
    dy = max(0.0, max(a.min_y - b.max_y, b.min_y - a.max_y))
    dz = max(0.0, max(a.min_z - b.max_z, b.min_z - a.max_z))
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _point_to_triangle_distances(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Compute exact Euclidean distance from each point p[i] to its paired triangle[i] (3x3)."""
    a = triangles[:, 0, :]
    b = triangles[:, 1, :]
    c = triangles[:, 2, :]
    ab = b - a
    ac = c - a
    ap = points - a

    d1 = np.sum(ab * ap, axis=1)
    d2 = np.sum(ac * ap, axis=1)
    bp = points - b
    d3 = np.sum(ab * bp, axis=1)
    d4 = np.sum(ac * bp, axis=1)
    cp = points - c
    d5 = np.sum(ab * cp, axis=1)
    d6 = np.sum(ac * cp, axis=1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Project onto triangle plane as default, then clamp per Voronoi region
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    v_in = vb / safe_denom
    w_in = vc / safe_denom
    closest = a + ab * v_in[:, None] + ac * w_in[:, None]

    # Region masks (Ericson, Real-Time Collision Detection)
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    m_b = (d3 >= 0.0) & (d4 <= d3)
    m_c = (d6 >= 0.0) & (d5 <= d6)
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & ~m_a & ~m_b
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & ~m_a & ~m_c
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0) & ~m_b & ~m_c

    t_ab = d1 / np.where(np.abs(d1 - d3) > 1e-12, d1 - d3, 1.0)
    t_ac = d2 / np.where(np.abs(d2 - d6) > 1e-12, d2 - d6, 1.0)
    t_bc = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-12, (d4 - d3) + (d5 - d6), 1.0)

    closest = np.where(m_ab[:, None], a + ab * t_ab[:, None], closest)
    closest = np.where(m_ac[:, None], a + ac * t_ac[:, None], closest)
    closest = np.where(m_bc[:, None], b + (c - b) * t_bc[:, None], closest)
    closest = np.where(m_a[:, None], a, closest)
    closest = np.where(m_b[:, None], b, closest)
    closest = np.where(m_c[:, None], c, closest)
    return np.asarray(np.linalg.norm(points - closest, axis=1), dtype=np.float64)


def _exact_slab_distance(
    mesh_pts: trimesh.Trimesh,
    mesh_tris: trimesh.Trimesh,
    tolerance_m: float,
) -> float:
    """Compute exact min distance from interface vertices of mesh_pts to interface triangles."""
    b_pts = mesh_pts.bounds
    b_tris = mesh_tris.bounds
    pad = max(tolerance_m * 2.5, 0.01)

    # Overlap slab expanded by pad
    slab_min = np.maximum(b_pts[0], b_tris[0]) - pad
    slab_max = np.minimum(b_pts[1], b_tris[1]) + pad
    if np.any(slab_min > slab_max):
        return float("inf")

    tris = np.asarray(mesh_tris.triangles, dtype=np.float64)
    if len(tris) == 0:
        return float("inf")
    tri_min = np.min(tris, axis=1)
    tri_max = np.max(tris, axis=1)
    tri_mask = np.all(tri_max >= slab_min, axis=1) & np.all(tri_min <= slab_max, axis=1)
    cand_tris = tris[tri_mask]
    if len(cand_tris) == 0:
        return float("inf")

    verts = np.asarray(mesh_pts.vertices, dtype=np.float64)
    v_mask = np.all(verts >= slab_min, axis=1) & np.all(verts <= slab_max, axis=1)
    cand_pts = verts[v_mask]
    if len(cand_pts) == 0:
        # Include triangle centroids of mesh_pts inside slab (e.g., face-on-face big planes)
        src_tris = np.asarray(mesh_pts.triangles, dtype=np.float64)
        src_c = np.mean(src_tris, axis=1)
        c_mask = np.all(src_c >= slab_min, axis=1) & np.all(src_c <= slab_max, axis=1)
        cand_pts = src_c[c_mask]
    if len(cand_pts) == 0:
        return float("inf")

    # Deterministic strided cap to keep worst-case pair work bounded
    if len(cand_pts) > 256:
        step = max(1, len(cand_pts) // 256)
        cand_pts = cand_pts[::step]
    if len(cand_tris) > 256:
        # Keep triangles closest to candidate point cloud centroid plus strided coverage
        t_centroids = np.mean(cand_tris, axis=1)
        p_center = np.mean(cand_pts, axis=0)
        order = np.argsort(np.linalg.norm(t_centroids - p_center, axis=1))
        cand_tris = cand_tris[order[:256]]

    # Evaluate exact point-to-triangle distance across all (cand_pts x cand_tris) in batches
    min_d = float("inf")
    n_t = len(cand_tris)
    batch = max(1, 16384 // max(n_t, 1))
    for start in range(0, len(cand_pts), batch):
        pts_chunk = cand_pts[start : start + batch]
        rep_pts = np.repeat(pts_chunk, n_t, axis=0)
        rep_tris = np.tile(cand_tris, (len(pts_chunk), 1, 1))
        d = float(np.min(_point_to_triangle_distances(rep_pts, rep_tris)))
        if d < min_d:
            min_d = d
            if min_d <= 1e-6:
                return min_d
    return min_d


def _mesh_min_distance(
    mesh_a: trimesh.Trimesh,
    mesh_b: trimesh.Trimesh,
    tolerance_m: float = _CONTACT_TOLERANCE_M,
) -> float:
    """Compute exact deterministic surface-to-surface minimum distance without rtree."""
    # Fast vertex KDTree check first (handles dense touching meshes instantaneously)
    va = np.asarray(mesh_a.vertices, dtype=np.float64)
    vb = np.asarray(mesh_b.vertices, dtype=np.float64)
    if len(va) == 0 or len(vb) == 0:
        return float("inf")

    tree_b = cKDTree(vb)
    dists_ab, _ = tree_b.query(va, k=1)
    min_d = float(np.min(dists_ab))
    if min_d <= tolerance_m:
        return min_d

    # Exact triangle-AABB slab distance (handles small parts touching large flat faces!)
    d_a2b = _exact_slab_distance(mesh_a, mesh_b, tolerance_m)
    if d_a2b <= tolerance_m:
        return d_a2b
    d_b2a = _exact_slab_distance(mesh_b, mesh_a, tolerance_m)
    return float(min(min_d, d_a2b, d_b2a))


def _detect_floating_parts(
    meshes: dict[str, trimesh.Trimesh],
    bboxes: dict[str, BoundingBox],
    tolerance_m: float = _CONTACT_TOLERANCE_M,
) -> tuple[list[str], set[str]]:
    """Return (floating_part_names, grounded_part_names) via ground-rooted connectivity BFS."""
    names = list(meshes.keys())
    grounded: set[str] = {n for n in names if bboxes[n].min_z <= _GROUND_TOLERANCE_M}
    if not names:
        return ([], grounded)

    # Build adjacency graph among parts within contact tolerance
    adj: dict[str, list[str]] = {n: [] for n in names}
    for i in range(len(names)):
        ni = names[i]
        for j in range(i + 1, len(names)):
            nj = names[j]
            if _aabb_gap(bboxes[ni], bboxes[nj]) > tolerance_m:
                continue
            if _mesh_min_distance(meshes[ni], meshes[nj], tolerance_m=tolerance_m) <= tolerance_m:
                adj[ni].append(nj)
                adj[nj].append(ni)

    supported: set[str] = set(grounded)
    queue: deque[str] = deque(grounded)
    while queue:
        cur = queue.popleft()
        for nxt in adj[cur]:
            if nxt not in supported:
                supported.add(nxt)
                queue.append(nxt)

    floating = [n for n in names if n not in supported]
    return (floating, grounded)


def _to_manifold(mesh: trimesh.Trimesh) -> manifold3d.Manifold | None:
    """Convert a watertight trimesh to manifold3d.Manifold safely."""
    try:
        m = manifold3d.Manifold(
            manifold3d.Mesh(
                vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
                tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
            )
        )
        if m.is_empty():
            return None
        return m
    except Exception:
        return None


def _detect_collisions(
    meshes: dict[str, trimesh.Trimesh],
    bboxes: dict[str, BoundingBox],
) -> list[CollisionRecord]:
    """Detect real volumetric interpenetrations between distinct parts via manifold3d."""
    names = list(meshes.keys())
    collisions: list[CollisionRecord] = []
    manifolds: dict[str, manifold3d.Manifold | None] = {}

    for i in range(len(names)):
        ni = names[i]
        bi = bboxes[ni]
        for j in range(i + 1, len(names)):
            nj = names[j]
            bj = bboxes[nj]
            ox = min(bi.max_x, bj.max_x) - max(bi.min_x, bj.min_x)
            oy = min(bi.max_y, bj.max_y) - max(bi.min_y, bj.min_y)
            oz = min(bi.max_z, bj.max_z) - max(bi.min_z, bj.min_z)
            if (
                ox <= _COLLISION_PENETRATION_TOL_M
                or oy <= _COLLISION_PENETRATION_TOL_M
                or oz <= _COLLISION_PENETRATION_TOL_M
            ):
                continue

            if ni not in manifolds:
                manifolds[ni] = _to_manifold(meshes[ni])
            if nj not in manifolds:
                manifolds[nj] = _to_manifold(meshes[nj])
            mi = manifolds[ni]
            mj = manifolds[nj]
            if mi is None or mj is None:
                continue

            try:
                inter = mi ^ mj
                vol = float(inter.volume())
                if vol > _COLLISION_VOLUME_TOL_M3:
                    pen_mm = min(ox, oy, oz) * 1000.0
                    collisions.append(
                        CollisionRecord(
                            part_a=ni,
                            part_b=nj,
                            overlap_volume_cm3=round(vol * 1e6, 4),
                            penetration_depth_mm=round(pen_mm, 3),
                        )
                    )
            except Exception as exc:
                logger.warning("Collision boolean check failed for (%s, %s): %s", ni, nj, exc)

    return collisions


def _analyze_stability(
    meshes: dict[str, trimesh.Trimesh],
    materials: dict[str, str],
) -> tuple[tuple[float, float, float], float, bool, float, float]:
    """Compute mass-weighted COM, total mass, stability flag, stability margin, and support area."""
    total_mass = 0.0
    weighted_com = np.zeros(3, dtype=np.float64)
    ground_xy_points: list[np.ndarray] = []

    for name, mesh in meshes.items():
        vol = abs(float(mesh.volume))
        if vol <= 1e-12:
            bb = BoundingBox.from_trimesh(mesh)
            vol = max(bb.size_x * bb.size_y * bb.size_z, 1e-12)
        density = material_density(materials[name])
        mass = vol * density
        com = np.asarray(mesh.center_mass if mesh.is_volume else mesh.centroid, dtype=np.float64)
        if not np.all(np.isfinite(com)):
            com = np.asarray(mesh.centroid, dtype=np.float64)
        total_mass += mass
        weighted_com += mass * com

        # Collect vertices touching ground plane (z <= _GROUND_TOLERANCE_M)
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        mask = verts[:, 2] <= _GROUND_TOLERANCE_M
        if np.any(mask):
            ground_xy_points.append(verts[mask, :2])

    com_vec = weighted_com / total_mass if total_mass > 1e-12 else np.zeros(3, dtype=np.float64)
    com_tuple = (
        round(float(com_vec[0]), 6),
        round(float(com_vec[1]), 6),
        round(float(com_vec[2]), 6),
    )

    if not ground_xy_points:
        return (com_tuple, round(total_mass, 4), False, -1.0, 0.0)

    pts_2d = np.vstack(ground_xy_points)
    # Deduplicate near-identical points to keep QHull numerically healthy
    pts_unique = np.unique(np.round(pts_2d, 5), axis=0)
    if len(pts_unique) < 3:
        return (com_tuple, round(total_mass, 4), False, -1.0, 0.0)

    try:
        hull = ConvexHull(pts_unique)
    except Exception:
        # Collinear contact points cannot support a 3D object stably
        return (com_tuple, round(total_mass, 4), False, -1.0, 0.0)

    # For ConvexHull in 2D, equations are [nx, ny, d] with outward normals:
    # point p is inside iff nx*px + ny*py + d <= 0 for all edges.
    # Signed margin = min_edge(-(nx*px + ny*py + d)) > 0 when strictly inside.
    com_xy = com_vec[:2]
    signed_dists = -(
        hull.equations[:, 0] * com_xy[0] + hull.equations[:, 1] * com_xy[1] + hull.equations[:, 2]
    )
    margin = float(np.min(signed_dists))
    is_stable = margin >= -1e-4
    support_area = float(hull.volume)  # In 2D, scipy ConvexHull.volume is area
    return (com_tuple, round(total_mass, 4), is_stable, round(margin, 5), round(support_area, 6))


def _apply_shadow_gaps(
    render_meshes: dict[str, trimesh.Trimesh],
    bboxes: dict[str, BoundingBox],
    materials: dict[str, str],
    grounded: set[str],
    shadow_gap: float,
) -> int:
    """Apply micro-recess shadow gaps between touching differing-material parts (REQ-FIN-03)."""
    if shadow_gap <= 1e-6:
        return 0

    names = list(render_meshes.keys())
    recesses: dict[str, list[tuple[int, int, float]]] = {n: [] for n in names}
    gap_count = 0
    seen_pairs: set[tuple[str, str]] = set()

    for i in range(len(names)):
        ni = names[i]
        bi = bboxes[ni]
        for j in range(i + 1, len(names)):
            nj = names[j]
            if materials[ni] == materials[nj]:
                continue
            bj = bboxes[nj]
            if _aabb_gap(bi, bj) > _CONTACT_TOLERANCE_M:
                continue

            # Detect primary contact axis where the two boxes kiss cleanly
            contact_axis: int | None = None
            ni_is_lower = True
            for ax in (2, 1, 0):  # prefer Z, then Y, then X
                i_min, i_max = bi.min_point[ax], bi.max_point[ax]
                j_min, j_max = bj.min_point[ax], bj.max_point[ax]
                other_axes = [k for k in (0, 1, 2) if k != ax]
                other_overlaps = all(
                    min(bi.max_point[k], bj.max_point[k]) - max(bi.min_point[k], bj.min_point[k])
                    > 0.002
                    for k in other_axes
                )
                if not other_overlaps:
                    continue
                if abs(i_max - j_min) <= _CONTACT_TOLERANCE_M:
                    contact_axis = ax
                    ni_is_lower = True
                    break
                if abs(j_max - i_min) <= _CONTACT_TOLERANCE_M:
                    contact_axis = ax
                    ni_is_lower = False
                    break

            if contact_axis is None:
                continue

            pair_key = (ni, nj)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            # Choose the non-grounded (or smaller-volume) part to recess slightly away from seam
            lower_name, upper_name = (ni, nj) if ni_is_lower else (nj, ni)
            lower_vol = abs(float(render_meshes[lower_name].volume))
            upper_vol = abs(float(render_meshes[upper_name].volume))

            if contact_axis == 2 and lower_name in grounded:
                # Never lift a grounded part off the floor; recess the upper part's bottom face up
                recesses[upper_name].append((2, -1, shadow_gap))
            elif upper_vol <= lower_vol:
                recesses[upper_name].append((contact_axis, -1, shadow_gap))
            else:
                recesses[lower_name].append((contact_axis, +1, shadow_gap))
            gap_count += 1

    # Apply collected recesses cleanly via linear scaling anchored at the opposite face
    for name, ops in recesses.items():
        if not ops:
            continue
        mesh = render_meshes[name]
        verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
        for ax, side, gap in ops:
            vmin = float(np.min(verts[:, ax]))
            vmax = float(np.max(verts[:, ax]))
            span = vmax - vmin
            if span <= gap * 5.0:
                continue
            effective_gap = min(gap, span * 0.08)
            scale = (span - effective_gap) / span
            if side == -1:
                # Recess min face inward while anchoring max face
                verts[:, ax] = vmax - (vmax - verts[:, ax]) * scale
            else:
                # Recess max face inward while anchoring min face
                verts[:, ax] = vmin + (verts[:, ax] - vmin) * scale
        mesh.vertices = verts

    return gap_count


def _build_suggestions(
    floating: list[str],
    collisions: list[CollisionRecord],
    is_stable: bool,
    stability_margin_m: float,
    com: tuple[float, float, float],
    fillet_warnings: list[FilletWarning],
    grounded: set[str],
) -> list[str]:
    """Generate concise AI-actionable self-repair diagnostics."""
    tips: list[str] = []
    if not grounded:
        tips.append("No part touches z=0. Call scene.ground(base_part) on your base component.")
    for name in floating:
        tips.append(
            f"Part '{name}' is floating (not connected to ground within 2mm). "
            f"Dock '{name}' to a grounded support part or call scene.ground({name})."
        )
    for col in collisions:
        tips.append(
            f"Parts '{col.part_a}' and '{col.part_b}' collide "
            f"({col.overlap_volume_cm3:.2f} cm³, ~{col.penetration_depth_mm:.1f}mm overlap). "
            "Adjust dock offset or use shape.subtract() if cut-out is intended."
        )
    if not is_stable:
        tips.append(
            f"Assembly is unstable (COM at XY=({com[0]:.3f}, {com[1]:.3f}), "
            f"margin={stability_margin_m * 1000:.1f}mm). "
            "Widen base footprint or shift mass toward center."
        )
    if fillet_warnings:
        tips.append(
            f"{len(fillet_warnings)} auto-fillet fallback(s) triggered; "
            "review fillet_warnings for details."
        )
    return tips


class AutoFinisher:
    """Runs auto-fillet, tessellation, shadow gaps, and stability diagnostics on a Scene."""

    def __init__(self, contact_tolerance_m: float = _CONTACT_TOLERANCE_M) -> None:
        self.contact_tolerance_m = contact_tolerance_m

    def run(self, scene: Scene) -> FinishResult:
        """Solve scene constraints, finish geometry, and return FinishedParts + CompileReport."""
        parts = scene.solve()
        finished_shapes: dict[str, Shape] = {}
        analysis_meshes: dict[str, trimesh.Trimesh] = {}
        render_meshes: dict[str, trimesh.Trimesh] = {}
        bboxes: dict[str, BoundingBox] = {}
        materials: dict[str, str] = {}
        fillet_warnings: list[FilletWarning] = []

        for name, part in parts.items():
            shape = part.active_shape
            do_fillet = scene.auto_fillet if part.auto_fillet is None else part.auto_fillet
            if do_fillet:
                target_r = (
                    part.fillet_radius
                    if part.fillet_radius is not None
                    else default_fillet_radius(part.material)
                )
                shape, warning = auto_fillet_shape(shape, target_r, part_name=name)
                if warning is not None:
                    fillet_warnings.append(warning)

            mesh = shape.to_trimesh()
            finished_shapes[name] = shape
            analysis_meshes[name] = mesh
            render_meshes[name] = mesh.copy()
            bboxes[name] = BoundingBox.from_trimesh(mesh)
            materials[name] = part.material

        # Physics & structural diagnostics on exact post-fillet geometry (strict 2mm tolerance)
        overall_bb = BoundingBox.merge(list(bboxes.values()))
        floating, grounded = _detect_floating_parts(
            analysis_meshes,
            bboxes,
            tolerance_m=self.contact_tolerance_m,
        )
        collisions = _detect_collisions(analysis_meshes, bboxes)
        com, total_mass, is_stable, margin, support_area = _analyze_stability(
            analysis_meshes,
            materials,
        )

        # Apply subtle shadow gaps on render meshes between touching differing-material parts
        shadow_gaps_applied = _apply_shadow_gaps(
            render_meshes,
            bboxes,
            materials,
            grounded,
            scene.shadow_gap,
        )

        part_summaries: dict[str, PartSummary] = {}
        for name in parts:
            mesh = analysis_meshes[name]
            vol = abs(float(mesh.volume))
            mass = vol * material_density(materials[name])
            bb = bboxes[name]
            part_summaries[name] = PartSummary(
                name=name,
                material=materials[name],
                bbox_m=bb.as_dict(),
                center_m=(
                    round(bb.center[0], 5),
                    round(bb.center[1], 5),
                    round(bb.center[2], 5),
                ),
                volume_cm3=round(vol * 1e6, 3),
                mass_kg=round(mass, 4),
                triangle_count=int(len(mesh.faces)),
                is_watertight=bool(mesh.is_watertight),
                is_grounded=name in grounded,
            )

        suggestions = _build_suggestions(
            floating,
            collisions,
            is_stable,
            margin,
            com,
            fillet_warnings,
            grounded,
        )

        report = CompileReport(
            scene_name=scene.name,
            overall_bbox_m=overall_bb.as_dict(),
            floating_parts=floating,
            unintended_collisions=collisions,
            center_of_mass=com,
            is_stable=is_stable,
            fillet_warnings=fillet_warnings,
            total_mass_kg=total_mass,
            stability_margin_m=margin,
            support_polygon_area_m2=support_area,
            shadow_gaps_applied=shadow_gaps_applied,
            part_summaries=part_summaries,
            suggestions=suggestions,
        )

        finished_parts = {
            name: FinishedPart(
                name=name,
                material=materials[name],
                shape=finished_shapes[name],
                mesh=render_meshes[name],
                analysis_mesh=analysis_meshes[name],
            )
            for name in parts
        }
        return FinishResult(parts=finished_parts, report=report)
