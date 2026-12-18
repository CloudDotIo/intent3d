"""Zero-UV procedural PBR material library, triplanar UVs, and assembly-wide Vertex-AO baker."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

PatternKind = Literal[
    "solid",
    "brushed",
    "wood",
    "stone",
    "leather",
    "fabric",
    "weave",
    "speckle",
]


@dataclass(frozen=True)
class MaterialPreset:
    """Physically-based rendering preset with procedural texture and auto-fillet metadata."""

    name: str
    category: str
    base_color: tuple[float, float, float, float]
    metallic: float
    roughness: float
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    uv_scale: float = 0.25
    pattern: PatternKind = "solid"
    pattern_contrast: float = 0.0
    roughness_variation: float = 0.0
    normal_strength: float = 0.0
    alpha_mode: Literal["OPAQUE", "BLEND"] = "OPAQUE"
    double_sided: bool = False


_BUILTIN_PRESETS: tuple[MaterialPreset, ...] = (
    # --- 15 Required Core Presets (REQ-MAT-01) ---
    MaterialPreset(
        name="brushed_steel",
        category="metal",
        base_color=(0.76, 0.79, 0.82, 1.0),
        metallic=0.94,
        roughness=0.26,
        uv_scale=0.14,
        pattern="brushed",
        pattern_contrast=0.07,
        roughness_variation=0.08,
        normal_strength=0.14,
    ),
    MaterialPreset(
        name="chrome",
        category="metal",
        base_color=(0.91, 0.93, 0.95, 1.0),
        metallic=1.0,
        roughness=0.06,
        uv_scale=0.20,
        pattern="solid",
    ),
    MaterialPreset(
        name="matte_black_metal",
        category="metal",
        base_color=(0.11, 0.12, 0.135, 1.0),
        metallic=0.58,
        roughness=0.44,
        uv_scale=0.12,
        pattern="speckle",
        pattern_contrast=0.05,
        roughness_variation=0.06,
        normal_strength=0.10,
    ),
    MaterialPreset(
        name="anodized_aluminum",
        category="metal",
        base_color=(0.80, 0.82, 0.85, 1.0),
        metallic=0.90,
        roughness=0.28,
        uv_scale=0.12,
        pattern="brushed",
        pattern_contrast=0.04,
        roughness_variation=0.05,
        normal_strength=0.08,
    ),
    MaterialPreset(
        name="oak_wood",
        category="wood",
        base_color=(0.70, 0.53, 0.34, 1.0),
        metallic=0.0,
        roughness=0.58,
        uv_scale=0.32,
        pattern="wood",
        pattern_contrast=0.18,
        roughness_variation=0.12,
        normal_strength=0.22,
    ),
    MaterialPreset(
        name="walnut_wood",
        category="wood",
        base_color=(0.34, 0.21, 0.13, 1.0),
        metallic=0.0,
        roughness=0.48,
        uv_scale=0.30,
        pattern="wood",
        pattern_contrast=0.22,
        roughness_variation=0.12,
        normal_strength=0.24,
    ),
    MaterialPreset(
        name="matte_plastic",
        category="plastic",
        base_color=(0.28, 0.30, 0.33, 1.0),
        metallic=0.0,
        roughness=0.56,
        uv_scale=0.15,
        pattern="speckle",
        pattern_contrast=0.03,
        roughness_variation=0.04,
        normal_strength=0.05,
    ),
    MaterialPreset(
        name="glossy_plastic",
        category="plastic",
        base_color=(0.86, 0.88, 0.90, 1.0),
        metallic=0.0,
        roughness=0.14,
        uv_scale=0.20,
        pattern="solid",
    ),
    MaterialPreset(
        name="ceramic_white",
        category="ceramic",
        base_color=(0.95, 0.94, 0.91, 1.0),
        metallic=0.0,
        roughness=0.14,
        uv_scale=0.20,
        pattern="solid",
    ),
    MaterialPreset(
        name="concrete",
        category="stone",
        base_color=(0.58, 0.59, 0.60, 1.0),
        metallic=0.0,
        roughness=0.84,
        uv_scale=0.40,
        pattern="stone",
        pattern_contrast=0.15,
        roughness_variation=0.10,
        normal_strength=0.30,
    ),
    MaterialPreset(
        name="glass",
        category="glass",
        base_color=(0.86, 0.94, 0.97, 0.34),
        metallic=0.05,
        roughness=0.06,
        uv_scale=0.25,
        pattern="solid",
        alpha_mode="BLEND",
        double_sided=True,
    ),
    MaterialPreset(
        name="leather_brown",
        category="leather",
        base_color=(0.42, 0.23, 0.13, 1.0),
        metallic=0.0,
        roughness=0.50,
        uv_scale=0.16,
        pattern="leather",
        pattern_contrast=0.12,
        roughness_variation=0.14,
        normal_strength=0.28,
    ),
    MaterialPreset(
        name="rubber_matte",
        category="rubber",
        base_color=(0.10, 0.105, 0.115, 1.0),
        metallic=0.0,
        roughness=0.88,
        uv_scale=0.10,
        pattern="speckle",
        pattern_contrast=0.04,
        roughness_variation=0.05,
        normal_strength=0.12,
    ),
    MaterialPreset(
        name="brass",
        category="metal",
        base_color=(0.82, 0.64, 0.28, 1.0),
        metallic=0.96,
        roughness=0.21,
        uv_scale=0.14,
        pattern="brushed",
        pattern_contrast=0.06,
        roughness_variation=0.07,
        normal_strength=0.12,
    ),
    MaterialPreset(
        name="fabric_gray",
        category="fabric",
        base_color=(0.43, 0.45, 0.48, 1.0),
        metallic=0.0,
        roughness=0.90,
        uv_scale=0.06,
        pattern="fabric",
        pattern_contrast=0.14,
        roughness_variation=0.08,
        normal_strength=0.32,
    ),
    # --- Curated Studio Bonus Presets (18 additional industrial design finishes) ---
    MaterialPreset(
        name="copper",
        category="metal",
        base_color=(0.84, 0.46, 0.32, 1.0),
        metallic=0.96,
        roughness=0.20,
        uv_scale=0.14,
        pattern="brushed",
        pattern_contrast=0.06,
        roughness_variation=0.07,
        normal_strength=0.12,
    ),
    MaterialPreset(
        name="gold_brushed",
        category="metal",
        base_color=(0.90, 0.72, 0.30, 1.0),
        metallic=0.98,
        roughness=0.18,
        uv_scale=0.12,
        pattern="brushed",
        pattern_contrast=0.05,
        roughness_variation=0.06,
        normal_strength=0.10,
    ),
    MaterialPreset(
        name="titanium",
        category="metal",
        base_color=(0.62, 0.61, 0.59, 1.0),
        metallic=0.92,
        roughness=0.30,
        uv_scale=0.14,
        pattern="brushed",
        pattern_contrast=0.05,
        roughness_variation=0.06,
        normal_strength=0.12,
    ),
    MaterialPreset(
        name="cast_iron",
        category="metal",
        base_color=(0.16, 0.165, 0.175, 1.0),
        metallic=0.78,
        roughness=0.58,
        uv_scale=0.10,
        pattern="stone",
        pattern_contrast=0.10,
        roughness_variation=0.10,
        normal_strength=0.28,
    ),
    MaterialPreset(
        name="ash_wood",
        category="wood",
        base_color=(0.82, 0.71, 0.55, 1.0),
        metallic=0.0,
        roughness=0.56,
        uv_scale=0.34,
        pattern="wood",
        pattern_contrast=0.16,
        roughness_variation=0.10,
        normal_strength=0.20,
    ),
    MaterialPreset(
        name="walnut_dark",
        category="wood",
        base_color=(0.22, 0.13, 0.08, 1.0),
        metallic=0.0,
        roughness=0.42,
        uv_scale=0.30,
        pattern="wood",
        pattern_contrast=0.20,
        roughness_variation=0.10,
        normal_strength=0.22,
    ),
    MaterialPreset(
        name="cork",
        category="wood",
        base_color=(0.64, 0.48, 0.32, 1.0),
        metallic=0.0,
        roughness=0.86,
        uv_scale=0.12,
        pattern="stone",
        pattern_contrast=0.18,
        roughness_variation=0.10,
        normal_strength=0.34,
    ),
    MaterialPreset(
        name="ceramic_espresso",
        category="ceramic",
        base_color=(0.18, 0.13, 0.10, 1.0),
        metallic=0.0,
        roughness=0.16,
        uv_scale=0.20,
        pattern="solid",
    ),
    MaterialPreset(
        name="terracotta",
        category="ceramic",
        base_color=(0.72, 0.36, 0.24, 1.0),
        metallic=0.0,
        roughness=0.78,
        uv_scale=0.24,
        pattern="stone",
        pattern_contrast=0.12,
        roughness_variation=0.08,
        normal_strength=0.24,
    ),
    MaterialPreset(
        name="marble_white",
        category="ceramic",
        base_color=(0.91, 0.90, 0.88, 1.0),
        metallic=0.0,
        roughness=0.18,
        uv_scale=0.45,
        pattern="stone",
        pattern_contrast=0.14,
        roughness_variation=0.05,
        normal_strength=0.06,
    ),
    MaterialPreset(
        name="frosted_glass",
        category="glass",
        base_color=(0.90, 0.93, 0.95, 0.62),
        metallic=0.0,
        roughness=0.34,
        uv_scale=0.15,
        pattern="speckle",
        pattern_contrast=0.04,
        roughness_variation=0.06,
        normal_strength=0.08,
        alpha_mode="BLEND",
        double_sided=True,
    ),
    MaterialPreset(
        name="leather_black",
        category="leather",
        base_color=(0.11, 0.11, 0.12, 1.0),
        metallic=0.0,
        roughness=0.46,
        uv_scale=0.16,
        pattern="leather",
        pattern_contrast=0.09,
        roughness_variation=0.14,
        normal_strength=0.26,
    ),
    MaterialPreset(
        name="boucle_cream",
        category="fabric",
        base_color=(0.88, 0.84, 0.77, 1.0),
        metallic=0.0,
        roughness=0.94,
        uv_scale=0.07,
        pattern="fabric",
        pattern_contrast=0.12,
        roughness_variation=0.06,
        normal_strength=0.38,
    ),
    MaterialPreset(
        name="sage_enamel",
        category="plastic",
        base_color=(0.41, 0.50, 0.44, 1.0),
        metallic=0.12,
        roughness=0.20,
        uv_scale=0.20,
        pattern="solid",
    ),
    MaterialPreset(
        name="carbon_fiber",
        category="plastic",
        base_color=(0.14, 0.145, 0.155, 1.0),
        metallic=0.35,
        roughness=0.28,
        uv_scale=0.05,
        pattern="weave",
        pattern_contrast=0.22,
        roughness_variation=0.14,
        normal_strength=0.24,
    ),
    MaterialPreset(
        name="emissive_warm",
        category="plastic",
        base_color=(1.0, 0.94, 0.80, 1.0),
        metallic=0.0,
        roughness=0.25,
        emissive=(1.0, 0.84, 0.55),
        pattern="solid",
    ),
    MaterialPreset(
        name="emissive_amber",
        category="plastic",
        base_color=(1.0, 0.72, 0.25, 1.0),
        metallic=0.0,
        roughness=0.25,
        emissive=(0.95, 0.55, 0.12),
        pattern="solid",
    ),
    MaterialPreset(
        name="emissive_cool",
        category="plastic",
        base_color=(0.85, 0.95, 1.0, 1.0),
        metallic=0.0,
        roughness=0.25,
        emissive=(0.65, 0.88, 1.0),
        pattern="solid",
    ),
)

MATERIAL_PRESETS: dict[str, MaterialPreset] = {p.name: p for p in _BUILTIN_PRESETS}


def register_material(preset: MaterialPreset) -> None:
    """Register or override a named PBR material preset."""
    MATERIAL_PRESETS[preset.name.strip().lower()] = preset


def get_material(name: str) -> MaterialPreset:
    """Look up a named MaterialPreset, raising KeyError with suggestions if unknown."""
    key = name.strip().lower()
    if key in MATERIAL_PRESETS:
        return MATERIAL_PRESETS[key]
    available = ", ".join(sorted(MATERIAL_PRESETS.keys()))
    raise KeyError(f"Unknown material preset '{name}'. Available presets: {available}")


def list_materials() -> list[str]:
    """Return sorted list of all available material preset names."""
    return sorted(MATERIAL_PRESETS.keys())


# ---------------------------------------------------------------------------
# Procedural Tileable PBR Texture Maps (Pure NumPy + Pillow, deterministic)
# ---------------------------------------------------------------------------


def _tileable_fbm(size: int, seed: int, octaves: int = 4) -> np.ndarray:
    """Generate a seamless tileable 2D FBM noise field in [0, 1] using periodic harmonics."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.0, 2.0 * np.pi, size, endpoint=False)
    uu, vv = np.meshgrid(grid, grid)
    acc = np.zeros((size, size), dtype=np.float64)
    amp = 1.0
    total_amp = 0.0
    for oct_idx in range(octaves):
        freq = 2**oct_idx
        for _ in range(3):
            kx = int(rng.integers(1, freq * 2 + 1))
            ky = int(rng.integers(1, freq * 2 + 1))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            acc += amp * np.sin(kx * uu + ky * vv + phase)
            total_amp += amp
        amp *= 0.55
    acc = (acc / max(total_amp, 1e-6)) * 0.5 + 0.5
    return np.clip(acc, 0.0, 1.0)


def _generate_height_field(pattern: PatternKind, size: int, seed: int) -> np.ndarray:
    """Synthesize a deterministic seamless [0, 1] procedural micro-height field."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0.0, 1.0, size, endpoint=False)
    x = np.linspace(0.0, 1.0, size, endpoint=False)
    xx, yy = np.meshgrid(x, y)

    if pattern == "brushed":
        # Anisotropic horizontal streaks + ultra-fine grain
        row_noise = rng.normal(0.0, 1.0, size=(size, 1))
        fine = rng.normal(0.0, 0.28, size=(size, size))
        # Blur slightly along X for crisp brushed streak lines
        streak = (
            row_noise * 0.65
            + 0.25 * np.roll(fine, 1, axis=1)
            + 0.25 * fine
            + 0.25 * np.roll(fine, -1, axis=1)
        )
        s_min = float(np.min(streak))
        s_max = float(np.max(streak))
        norm = (streak - s_min) / max(s_max - s_min, 1e-6)
        return np.asarray(np.clip(norm, 0.0, 1.0), dtype=np.float64)

    if pattern == "wood":
        fbm = _tileable_fbm(size, seed, octaves=4)
        # Fine elongated organic wood fibers + subtle growth rings (hand-oiled veneer look)
        fiber_y = rng.normal(0.0, 0.55, size=(size, 1))
        fine_streaks = 0.5 + 0.5 * np.tanh(
            fiber_y + 0.35 * np.sin(2.0 * np.pi * (yy * 13.0 + 0.45 * fbm))
        )
        rings = 0.5 + 0.5 * np.sin(
            2.0 * np.pi * (yy * 5.0 + 0.65 * fbm) + 0.35 * np.sin(2.0 * np.pi * xx)
        )
        pores = rng.normal(0.0, 0.06, size=(size, size))
        pores = 0.5 * (pores + np.roll(pores, 1, axis=1))
        field = 0.48 * fine_streaks + 0.32 * rings + 0.20 * fbm + pores
        return np.asarray(np.clip(field, 0.0, 1.0), dtype=np.float64)

    if pattern == "stone":
        coarse = _tileable_fbm(size, seed, octaves=5)
        grit = rng.uniform(0.0, 1.0, size=(size, size))
        return np.asarray(np.clip(0.78 * coarse + 0.22 * grit, 0.0, 1.0), dtype=np.float64)

    if pattern == "leather":
        # Organic isotropic full-grain leather (multi-octave FBM + fine pebble pores)
        coarse = _tileable_fbm(size, seed, octaves=4)
        fine = _tileable_fbm(size, seed + 17, octaves=5)
        pebble = np.abs(2.0 * fine - 1.0)
        pores = rng.normal(0.0, 0.06, size=(size, size))
        field = 0.55 * coarse + 0.45 * (1.0 - pebble) + pores
        return np.asarray(np.clip(field, 0.0, 1.0), dtype=np.float64)

    if pattern == "fabric":
        warp = 0.5 + 0.5 * np.sin(2.0 * np.pi * xx * 28.0)
        weft = 0.5 + 0.5 * np.sin(2.0 * np.pi * yy * 28.0)
        checker = ((np.floor(xx * 28.0) + np.floor(yy * 28.0)) % 2.0) * 0.25
        heather = _tileable_fbm(size, seed, octaves=3)
        return np.asarray(
            np.clip(0.45 * np.maximum(warp, weft) + 0.25 * checker + 0.30 * heather, 0.0, 1.0),
            dtype=np.float64,
        )

    if pattern == "weave":
        # 2x2 diagonal twill weave (carbon fiber)
        u_idx = np.floor(xx * 24.0).astype(np.int32)
        v_idx = np.floor(yy * 24.0).astype(np.int32)
        twill = (((u_idx + v_idx) % 4) < 2).astype(np.float64)
        sub_u = 0.5 + 0.5 * np.sin(2.0 * np.pi * xx * 24.0)
        sub_v = 0.5 + 0.5 * np.sin(2.0 * np.pi * yy * 24.0)
        fiber = np.where(twill > 0.5, sub_u, sub_v)
        return np.asarray(np.clip(0.55 * twill + 0.45 * fiber, 0.0, 1.0), dtype=np.float64)

    if pattern == "speckle":
        coarse = _tileable_fbm(size, seed, octaves=3)
        speck = rng.uniform(0.0, 1.0, size=(size, size))
        return np.asarray(np.clip(0.45 * coarse + 0.55 * speck, 0.0, 1.0), dtype=np.float64)

    return np.full((size, size), 0.5, dtype=np.float64)


def _height_to_normal_image(height: np.ndarray, strength: float) -> Image.Image:
    """Convert a tileable [0, 1] height map into an RGB tangent-space normal map."""
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength * 4.0
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength * 4.0
    nx = -gx
    ny = -gy
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack(
        [
            (nx * inv_len * 0.5 + 0.5) * 255.0,
            (ny * inv_len * 0.5 + 0.5) * 255.0,
            (nz * inv_len * 0.5 + 0.5) * 255.0,
        ],
        axis=-1,
    )
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


@lru_cache(maxsize=64)
def _build_pbr_material_cached(
    preset: MaterialPreset, tex_size: int = 256
) -> trimesh.visual.material.PBRMaterial:
    """Create and cache a trimesh PBRMaterial with procedural textures for a preset."""
    seed_bytes = hashlib.sha256(preset.name.encode("utf-8")).digest()
    seed = int.from_bytes(seed_bytes[:4], "little")

    if preset.pattern == "solid":
        return trimesh.visual.material.PBRMaterial(
            name=preset.name,
            baseColorFactor=list(preset.base_color),
            metallicFactor=preset.metallic,
            roughnessFactor=preset.roughness,
            emissiveFactor=list(preset.emissive) if any(v > 0.0 for v in preset.emissive) else None,
            alphaMode=preset.alpha_mode,
            doubleSided=preset.double_sided,
        )

    height = _generate_height_field(preset.pattern, tex_size, seed)
    centered = (height - 0.5) * 2.0  # [-1, 1]

    # Base color texture encodes pure albedo modulation around white (1.0) so baseColorFactor
    # remains accurate while providing rich micro-texture detail.
    mod = np.clip(1.0 + centered * preset.pattern_contrast, 0.55, 1.35)
    r = np.clip(preset.base_color[0] * mod, 0.0, 1.0)
    g = np.clip(preset.base_color[1] * mod, 0.0, 1.0)
    b = np.clip(preset.base_color[2] * mod, 0.0, 1.0)
    if preset.alpha_mode == "BLEND":
        a = np.full_like(r, preset.base_color[3])
        rgba = np.stack([r, g, b, a], axis=-1)
        base_img = Image.fromarray(np.clip(rgba * 255.0, 0, 255).astype(np.uint8), mode="RGBA")
    else:
        rgb = np.stack([r, g, b], axis=-1)
        base_img = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    # glTF 2.0 metallicRoughnessTexture: Green = roughness, Blue = metallic
    rough_map = np.clip(preset.roughness - centered * preset.roughness_variation, 0.04, 1.0)
    metal_map = np.full_like(rough_map, preset.metallic)
    mr_rgb = np.stack([np.zeros_like(rough_map), rough_map, metal_map], axis=-1)
    mr_img = Image.fromarray(np.clip(mr_rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    normal_img = (
        _height_to_normal_image(height, preset.normal_strength)
        if preset.normal_strength > 1e-4
        else None
    )

    return trimesh.visual.material.PBRMaterial(
        name=preset.name,
        baseColorFactor=[1.0, 1.0, 1.0, preset.base_color[3]],
        baseColorTexture=base_img,
        metallicFactor=1.0,
        roughnessFactor=1.0,
        metallicRoughnessTexture=mr_img,
        normalTexture=normal_img,
        emissiveFactor=list(preset.emissive) if any(v > 0.0 for v in preset.emissive) else None,
        alphaMode=preset.alpha_mode,
        doubleSided=preset.double_sided,
    )


# ---------------------------------------------------------------------------
# Zero-UV Triplanar Projection & Assembly-Wide Vertex AO / Curvature Baking
# ---------------------------------------------------------------------------


def _compute_welded_ao_and_curvature(
    mesh: trimesh.Trimesh,
    other_surface_points: np.ndarray | None,
    ao_radius: float = 0.045,
) -> np.ndarray:
    """Compute per-vertex shading in [0.58, 1.0] combining AO, ground contact, and curvature."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    n_verts = len(verts)
    if n_verts == 0:
        return np.ones(0, dtype=np.float64)

    # 1. Local geometric curvature via neighbor tangent-plane deviation
    # Positive deviation along vertex normal -> concave cavity (darken)
    # Negative deviation -> convex edge/fillet (subtle highlight)
    edges = mesh.edges_unique
    curv_sum = np.zeros(n_verts, dtype=np.float64)
    curv_cnt = np.zeros(n_verts, dtype=np.float64)
    if len(edges) > 0:
        u = edges[:, 0]
        v = edges[:, 1]
        diff = verts[v] - verts[u]
        lengths = np.linalg.norm(diff, axis=1)
        valid = lengths > 1e-9
        if np.any(valid):
            u_v = u[valid]
            v_v = v[valid]
            unit_dir = diff[valid] / lengths[valid, None]
            proj_u = np.sum(unit_dir * normals[u_v], axis=1)
            proj_v = np.sum((-unit_dir) * normals[v_v], axis=1)
            np.add.at(curv_sum, u_v, proj_u)
            np.add.at(curv_cnt, u_v, 1.0)
            np.add.at(curv_sum, v_v, proj_v)
            np.add.at(curv_cnt, v_v, 1.0)
    mean_curv = np.divide(curv_sum, np.maximum(curv_cnt, 1.0))
    # Concave vertices (mean_curv > 0) receive cavity darkening; convex vertices get gentle lift
    curv_shading = np.clip(
        1.0 - 0.34 * np.maximum(mean_curv, 0.0) + 0.04 * np.maximum(-mean_curv, 0.0), 0.72, 1.04
    )

    # 2. Ground-plane contact AO (softly anchors base and near-floor edges to z=0)
    z_height = np.maximum(verts[:, 2], 0.0)
    down_factor = np.clip(0.55 - 0.45 * normals[:, 2], 0.15, 1.0)
    ground_occ = np.clip(1.0 - z_height / 0.028, 0.0, 1.0) ** 2 * down_factor * 0.20

    # 3. Cross-part assembly proximity AO (darkens seams & contact joints between distinct parts)
    cross_occ = np.zeros(n_verts, dtype=np.float64)
    if other_surface_points is not None and len(other_surface_points) > 0:
        tree = cKDTree(other_surface_points)
        k = min(8, len(other_surface_points))
        dists, idxs = tree.query(verts, k=k, distance_upper_bound=ao_radius)
        if k == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        valid_mask = np.isfinite(dists) & (dists > 1e-5) & (dists < ao_radius)
        safe_idxs = np.where(valid_mask, idxs, 0)
        neighbor_pts = other_surface_points[safe_idxs]
        vecs = neighbor_pts - verts[:, None, :]
        safe_d = np.where(valid_mask, dists, 1.0)
        dirs = vecs / safe_d[:, :, None]
        cos_theta = np.sum(dirs * normals[:, None, :], axis=2)
        hemi = np.clip(cos_theta + 0.20, 0.0, 1.0)
        falloff = np.where(valid_mask, (1.0 - dists / ao_radius) ** 2, 0.0)
        cross_occ = np.clip(np.mean(hemi * falloff, axis=1) * 0.55, 0.0, 0.32)

    # 4. Self-cavity hemisphere AO (darkens hollow interiors like cup interior / lamp shade)
    self_occ = np.zeros(n_verts, dtype=np.float64)
    n_self = min(1024, max(256, len(mesh.faces)))
    self_pts, _ = trimesh.sample.sample_surface(mesh, n_self)
    if len(self_pts) > 8:
        stree = cKDTree(self_pts)
        ks = min(10, len(self_pts))
        sdists, sidxs = stree.query(verts, k=ks, distance_upper_bound=ao_radius * 1.4)
        valid_s = np.isfinite(sdists) & (sdists > 0.004) & (sdists < ao_radius * 1.4)
        safe_si = np.where(valid_s, sidxs, 0)
        svecs = self_pts[safe_si] - verts[:, None, :]
        safe_sd = np.where(valid_s, sdists, 1.0)
        sdirs = svecs / safe_sd[:, :, None]
        # Only count surfaces strictly in front of the vertex normal (true concave enclosures)
        front_cos = np.clip(np.sum(sdirs * normals[:, None, :], axis=2) - 0.15, 0.0, 1.0)
        sfall = np.where(valid_s, (1.0 - sdists / (ao_radius * 1.4)), 0.0)
        self_occ = np.clip(np.mean(front_cos * sfall, axis=1) * 0.45, 0.0, 0.24)

    shade = curv_shading * (1.0 - np.clip(ground_occ + cross_occ + self_occ, 0.0, 0.40))
    return np.clip(shade, 0.58, 1.0)


def _split_mesh_with_triplanar_uvs(
    mesh: trimesh.Trimesh,
    uv_scale: float,
    vertex_shade: np.ndarray,
    crease_angle_deg: float = 35.0,
) -> tuple[trimesh.Trimesh, np.ndarray, np.ndarray]:
    """Split mesh along sharp creases & triplanar axis seams, returning (mesh, uvs, rgba_uint8)."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    n_faces = len(faces)
    if n_faces == 0:
        empty_uv = np.zeros((0, 2), dtype=np.float32)
        empty_col = np.zeros((0, 4), dtype=np.uint8)
        return (mesh.copy(), empty_uv, empty_col)

    # Dominant axis per face: 0=X, 1=Y, 2=Z
    dom_axis = np.argmax(np.abs(face_normals), axis=1)

    # Group faces touching each original vertex by (dom_axis, smooth normal cluster)
    cos_thresh = float(np.cos(np.radians(crease_angle_deg)))
    vert_to_faces: list[list[int]] = [[] for _ in range(len(verts))]
    for f_idx, tri in enumerate(faces):
        vert_to_faces[int(tri[0])].append(f_idx)
        vert_to_faces[int(tri[1])].append(f_idx)
        vert_to_faces[int(tri[2])].append(f_idx)

    new_verts: list[np.ndarray] = []
    new_normals: list[np.ndarray] = []
    new_uvs: list[tuple[float, float]] = []
    new_shades: list[float] = []
    new_faces = np.empty_like(faces)

    inv_scale = 1.0 / max(uv_scale, 1e-4)

    def project_uv(pt: np.ndarray, ax: int) -> tuple[float, float]:
        if ax == 0:  # X-dominant face -> project (Y, Z)
            return (float(pt[1] * inv_scale), float(pt[2] * inv_scale))
        if ax == 1:  # Y-dominant face -> project (X, Z)
            return (float(pt[0] * inv_scale), float(pt[2] * inv_scale))
        return (float(pt[0] * inv_scale), float(pt[1] * inv_scale))

    # Map (orig_vert, face_idx) -> new_vert_idx
    corner_map: dict[tuple[int, int], int] = {}

    for v_idx, inc_faces in enumerate(vert_to_faces):
        if not inc_faces:
            continue
        pt = verts[v_idx]
        shade = float(vertex_shade[v_idx])
        # Partition incident faces by dominant triplanar axis + crease angle
        clusters: list[tuple[int, np.ndarray, list[int]]] = []
        for f_idx in inc_faces:
            ax = int(dom_axis[f_idx])
            fn = face_normals[f_idx]
            placed = False
            for c_ax, c_norm, c_faces in clusters:
                if c_ax == ax and float(np.dot(c_norm, fn)) >= cos_thresh:
                    c_faces.append(f_idx)
                    placed = True
                    break
            if not placed:
                clusters.append((ax, fn, [f_idx]))

        for c_ax, _, c_faces in clusters:
            avg_n = np.sum(face_normals[c_faces], axis=0)
            n_len = float(np.linalg.norm(avg_n))
            unit_n = avg_n / n_len if n_len > 1e-9 else face_normals[c_faces[0]]
            new_id = len(new_verts)
            new_verts.append(pt)
            new_normals.append(unit_n)
            new_uvs.append(project_uv(pt, c_ax))
            new_shades.append(shade)
            for f_idx in c_faces:
                corner_map[(v_idx, f_idx)] = new_id

    for f_idx, tri in enumerate(faces):
        new_faces[f_idx, 0] = corner_map[(int(tri[0]), f_idx)]
        new_faces[f_idx, 1] = corner_map[(int(tri[1]), f_idx)]
        new_faces[f_idx, 2] = corner_map[(int(tri[2]), f_idx)]

    out_verts = np.asarray(new_verts, dtype=np.float64)
    out_normals = np.asarray(new_normals, dtype=np.float64)
    out_uvs = np.asarray(new_uvs, dtype=np.float32)
    shade_arr = np.asarray(new_shades, dtype=np.float64)

    rgb_u8 = np.clip(np.round(shade_arr * 255.0), 0, 255).astype(np.uint8)
    alpha_u8 = np.full(len(rgb_u8), 255, dtype=np.uint8)
    rgba_u8 = np.stack([rgb_u8, rgb_u8, rgb_u8, alpha_u8], axis=-1)

    out_mesh = trimesh.Trimesh(
        vertices=out_verts,
        faces=new_faces,
        vertex_normals=out_normals,
        process=False,
    )
    return (out_mesh, out_uvs, rgba_u8)


def bake_part_mesh(
    mesh: trimesh.Trimesh,
    material_name: str,
    *,
    other_surface_points: np.ndarray | None = None,
) -> trimesh.Trimesh:
    """Bake Zero-UV Triplanar UVs, crease-aware normals, Vertex-AO/Curvature, and PBR material."""
    preset = get_material(material_name)
    vertex_shade = _compute_welded_ao_and_curvature(mesh, other_surface_points)
    baked, uvs, rgba_u8 = _split_mesh_with_triplanar_uvs(
        mesh,
        uv_scale=preset.uv_scale,
        vertex_shade=vertex_shade,
    )
    pbr_material = _build_pbr_material_cached(preset)
    visual = trimesh.visual.TextureVisuals(uv=uvs, material=pbr_material)
    # trimesh glTF exporter writes visual.vertex_attributes["color"] to standard glTF COLOR_0!
    visual.vertex_attributes["color"] = rgba_u8
    baked.visual = visual
    return baked


def bake_assembly(
    meshes: dict[str, trimesh.Trimesh],
    materials: dict[str, str],
) -> dict[str, trimesh.Trimesh]:
    """Bake PBR materials, Triplanar UVs, and cross-part Assembly AO for all parts."""
    # Pre-sample surface clouds for each part for fast cross-part contact occlusion
    clouds: dict[str, np.ndarray] = {}
    for name, mesh in meshes.items():
        if len(mesh.faces) > 0:
            n_pts = min(900, max(200, len(mesh.faces)))
            pts, _ = trimesh.sample.sample_surface(mesh, n_pts)
            clouds[name] = np.asarray(pts, dtype=np.float64)
        else:
            clouds[name] = np.zeros((0, 3), dtype=np.float64)

    baked_meshes: dict[str, trimesh.Trimesh] = {}
    for name, mesh in meshes.items():
        other_list = [pts for other, pts in clouds.items() if other != name and len(pts) > 0]
        other_pts = np.vstack(other_list) if other_list else None
        baked = bake_part_mesh(mesh, materials[name], other_surface_points=other_pts)
        baked.metadata["part_name"] = name
        baked.metadata["material"] = materials[name]
        baked_meshes[name] = baked
    return baked_meshes
