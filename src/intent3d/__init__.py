"""Intent3D: AI-native headless 3D compiler engine."""

from __future__ import annotations

from intent3d.constants import C, Constants
from intent3d.dsl import Part, Scene
from intent3d.exporter import CompileResult, compile_scene
from intent3d.finisher import (
    AutoFinisher,
    CollisionRecord,
    CompileReport,
    FilletWarning,
    PartSummary,
)
from intent3d.geometry_kernel import BoundingBox, GeometryError, Shape
from intent3d.materials import (
    MATERIAL_PRESETS,
    MaterialPreset,
    get_material,
    list_materials,
    register_material,
)
from intent3d.sockets import Socket
from intent3d.solver import (
    AlignConstraint,
    Constraint,
    ConstraintError,
    ConstraintSolver,
    CyclicConstraintError,
    DockConstraint,
    FitBetweenConstraint,
    GroundConstraint,
)

__all__ = [
    "MATERIAL_PRESETS",
    "AlignConstraint",
    "AutoFinisher",
    "BoundingBox",
    "C",
    "CollisionRecord",
    "CompileReport",
    "CompileResult",
    "Constants",
    "Constraint",
    "ConstraintError",
    "ConstraintSolver",
    "CyclicConstraintError",
    "DockConstraint",
    "FilletWarning",
    "FitBetweenConstraint",
    "GeometryError",
    "GroundConstraint",
    "MaterialPreset",
    "Part",
    "PartSummary",
    "Scene",
    "Shape",
    "Socket",
    "compile_scene",
    "get_material",
    "list_materials",
    "register_material",
]
