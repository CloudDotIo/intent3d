# Intent3D — AI-Native Headless 3D Compiler Engine

**Intent3D** is a headless Python 3D modeling and compilation engine built specifically for AI agents to produce **One-Shot, studio-grade 3D CAD & PBR assets** without manual world coordinates, UV unwrapping, or interactive 3D GUIs.

## Architecture Pipeline

1. **Declarative Python DSL (`intent3d.dsl`, `intent3d.constants`)** — High-level B-Rep shapes (`build123d`), structural array/mirror operators, 75+ real-world metric constants (`C`), and semantic sockets.
2. **Topological Constraint Solver (`intent3d.sockets`, `intent3d.solver`)** — Directed-graph resolution of `ground`, `dock`, `align`, `fit_between`, `place_on`, and `stack` with explicit `CyclicConstraintError` cycle extraction.
3. **Auto-Finisher & Physics Analyzer (`intent3d.finisher`)** — Crash-proof material-aware B-Rep auto-fillet with progressive radius/edge fallbacks, multi-material shadow gaps, ground-rooted floating-part BFS, `manifold3d` volumetric collision checks, and mass-weighted convex-hull stability analysis (`CompileReport`).
4. **Zero-UV Procedural Material Baker & Exporter (`intent3d.materials`, `intent3d.exporter`)** — 33 curated PBR presets with procedural tileable textures, crease-aware Triplanar UVs, assembly-wide Vertex-AO & Curvature shading (`COLOR_0`), exporting `.glb` (Y-up), watertight `.stl`, colored `.step` CAD assembly, and `<name>_report.json`.
5. **Zero-UI Studio Preview (`intent3d.preview`)** — Distraction-free FastAPI + WebSocket + Three.js (`RoomEnvironment`) live studio viewer with exactly 3 corner overlays (Live Status & Physics Badge, 10cm/1.75m Scale Toggle, GLB/STL/STEP Downloads).

## Windows Standalone App (No Python Needed)

Download **`Intent3D-Studio-Windows.exe`** from [GitHub Releases](https://github.com/CloudDotIo/intent3d/releases) and double-click it — the bundled CAD compiler (`build123d` / OpenCASCADE), starter projects (`espresso_machine`, `lounge_chair`, `architect_lamp`), and Three.js Studio open automatically in your browser.

## Developer Quickstart (Python 3.11+)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run the full verification suite
pytest -v
ruff check src tests examples
mypy src

# Build the One-Shot Showcases
python examples/espresso_machine.py
python examples/lounge_chair.py
python examples/architect_lamp.py

# Inspect catalog & physics diagnostics via CLI
intent3d catalog
intent3d inspect exports/espresso_machine_report.json

# Launch Zero-UI Studio Preview (http://127.0.0.1:8765)
uvicorn intent3d.preview.server:app --host 127.0.0.1 --port 8765
```

## AI Authoring Cheat Sheet

- **Units & Coordinate Frame**: Meters (`1.0 = 1m`), right-handed CAD **Z-up** (`+X` right, `-Y` front, `+Y` back, `+Z` top). Converted automatically to glTF Y-up (`Rx(-90°)`) on `.glb` export.
- **Shapes (`Shape.*`)**: `box`, `rounded_box`, `cylinder`, `sphere`, `cone`, `torus`, `capsule`, `tube`, `prism`, `stadium`, `extrude_polygon`, `revolve`, `loft`, `sweep`, `pipe`.
- **Modifiers**: `.shell(thickness, open_face)`, `.union`/`.subtract`/`.intersect` (`+`, `-`, `&`, with automatic `manifold3d` fallback), `.cut_hole(...)`, `.fillet(...)`, `.chamfer(...)`, `.mirror(axis)`, `.linear_array(count, spacing, axis)`, `.radial_array(count, radius, axis)`.
- **Sockets**: `center`, `top`, `bottom`, `front`, `back`, `left`, `right`, all 12 edge anchors (`top_back`, `bottom_front`, ...), all 8 corners, `part.bottom_corner(quadrant, inset)`, `part.top_corner(...)`, `part.surface(face, u, v, offset)`, and `part.add_socket(...)`.
- **Constraints**: `scene.ground(...)`, `scene.dock(src, dst, offset, align_normal=False)`, `scene.align(...)`, `scene.fit_between(part, sock_a, sock_b)`, `scene.place_on(...)`, `scene.stack(...)`, `scene.add_corner_legs(...)`.

## Antigravity Chat (Free-Kontingent, kein API-Key)

Im Studio öffnet der Button **Antigravity Chat** (Taste `C`) einen Agent-Chat. Du beschreibst ein Asset, der Agent schreibt Intent3D-Code, Studio kompiliert, zeigt und exportiert es (GLB/STL/STEP).

Einmalig einrichten:

1. `agy` installieren: `irm https://antigravity.google/cli/install.ps1 | iex` (Windows) bzw. `curl -fsSL https://antigravity.google/cli/install.sh | bash`
2. Im Chat auf "Mit Google anmelden" klicken (oder `agy login`).

Es wird dein persönliches Antigravity-Kontingent (Free-Plan) genutzt – keine Zusatzkäufe, kein API-Key. Python ist nicht nötig.
