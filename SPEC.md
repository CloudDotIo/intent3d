# SPEC.md — Intent3D: KI-native Headless 3D-Compiler-Engine

> **Arbeitsmodus für den Coding-Agent:** Behandle dieses Dokument als verbindliche Single Source of Truth. Implementiere die Architektur streng in den definierten Phasen (Abschnitt 8). Gehe erst zur nächsten Phase über, wenn das jeweilige Verification Gate grün durchläuft. Markiere echte Blockaden mit `[NEEDS CLARIFICATION: ...]`, statt stillschweigend Architekturentscheidungen zu ändern.

---

## 1. Projektziel & Scope

### Ziel (Outcome)
Entwickle **Intent3D**, eine headless 3D-Modelling- und Compiler-Engine in Python, die ausschließlich von KI-Agents über eine kompakte, deklarative Python-DSL bedient wird. Ziel ist **One-Shot-Qualität**: Eine modellierende KI beschreibt Design-Absicht, High-Level-Formen, semantische Relationen (Sockets/Constraints) und Material-Tags – die Engine übernimmt Raum-Mathematik, Kantenveredelung (Auto-Fillet), Physik-Prüfung und Zero-UV-Material-Baking deterministisch im Hintergrund.

### In-Scope
- Deklarative Python-DSL für High-Level-B-Rep-Geometrie (`build123d`), Struktur-Operatoren und semantische Material-Tags.
- Topologischer Socket- & Constraint-Solver (keine absoluten Weltkoordinaten für die KI nötig).
- Real-World-Ergonomie- und Maß-Konstantenbibliothek (in Metern).
- Deterministischer Auto-Finishing-Compiler (kontextabhängige Auto-Fillets mit sicherem Fallback, optionale Material-Fugen, Schwerpunkt-/Kollisions-Check).
- Zero-UV PBR-Material-Baker (Triplanar-UVs + Vertex-AO/Curvature) mit Export nach `.glb`, `.stl` und `.step`.
- Minimalistische Zero-UI-Studio-Vorschau im Browser (FastAPI + WebSocket + Three.js) ausschließlich für den Menschen zum Betrachten und Exportieren.

### Out-of-Scope (Explizit NICHT bauen)
- Keine 3D-Bearbeitungs-GUI, keine Gizmos, keine Timeline, keine Layer-Verwaltung, keine Material-Slider im Browser.
- Kein Vertex-/Edge-/Face-Editing in der KI-DSL.
- Keine User-Accounts, keine Datenbank, kein Cloud-Deployment.
- Kein Blender-Wrapper (`bpy`).

---

## 2. Ausführbare Kommandos (Commands)

Verwende diese Kommandos durchgehend für Setup, Tests und Verifikation:

```bash
# Virtuelle Umgebung & Abhängigkeiten installieren
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Komplette Test-Suite ausführen
pytest -v

# Einzelne Phase gezielt testen
pytest -v tests/test_solver.py

# Linting & Typprüfung
ruff check src tests
mypy src

# Referenz-Showcase bauen & validieren (erzeugt exports/espresso_machine.glb + report.json)
python examples/espresso_machine.py

# Zero-UI Studio-Preview starten (http://127.0.0.1:8765)
uvicorn intent3d.preview.server:app --host 127.0.0.1 --port 8765
```

---

## 3. Fixierte Entscheidungen & Tech-Stack

Diese Entscheidungen sind gesetzt und dürfen nicht eigenmächtig ausgetauscht werden:

| Bereich | Festgelegte Technologie | Begründung / Vorgabe |
|---|---|---|
| **Sprache** | Python 3.11+ | Strikte Type Hints (`from __future__ import annotations`), `dataclasses` / `pydantic` v2 |
| **Primärer Geometrie-Kern** | `build123d` (OpenCASCADE B-Rep) | Präzise `revolve`, `loft`, `sweep`, `shell`, echte Fillets & `.step`-Export |
| **Mesh, Analyse & GLB-Export** | `trimesh`, `numpy`, `scipy` | Tesselierung, Bounding-Box-/Kollisions-/Schwerpunkt-Analyse, Triplanar-UVs, `.glb`/`.stl` |
| **Optionaler Organic-Modus** | `manifold3d` (Fallback/Boolean-Safety) | Robuste Mesh-Booleans, falls B-Rep-Boolean bei komplexen Schnitten fehlschlägt |
| **Preview-Server** | `fastapi`, `uvicorn[standard]`, `websockets` | Leichtgewichtiger lokaler Server + Live-Reload-Push bei neuem Build |
| **Preview-Frontend** | Single-File `viewer.html` mit Three.js (ES-Module CDN) | Zero-Build-Frontend (kein npm/Webpack nötig) |
| **Qualitätssicherung** | `pytest`, `ruff`, `mypy` | Automatische Verifikation pro Modul |

---

## 4. Exakte Projektstruktur

```text
intent3d/
├── pyproject.toml
├── SPEC.md
├── src/
│   └── intent3d/
│       ├── __init__.py              # Öffentliche DSL-Exports (Scene, Part, C, Constraints)
│       ├── constants.py             # Real-World-Maße (Ergonomie, Möbel, Architektur) in Metern
│       ├── dsl.py                   # Kompakte deklarative KI-API (Scene-Builder)
│       ├── geometry_kernel.py       # build123d Wrapper: Primitives, revolve, loft, sweep, shell, arrays
│       ├── sockets.py               # Automatische & benutzerdefinierte Sockets (Position + Normale)
│       ├── solver.py                # Topologischer Constraint-Solver (dock, ground, align, fit_between)
│       ├── finisher.py              # Auto-Fillet mit Fallback, Shadow Gaps, Physik-/Stabilitäts-Report
│       ├── materials.py             # 15+ PBR-Presets, Triplanar-UVs, Vertex-AO/Curvature -> GLB-Baker
│       ├── exporter.py              # Export-Pipeline (.glb, .stl, .step) + JSON-Diagnose-Report
│       └── preview/
│           ├── __init__.py
│           ├── server.py            # FastAPI + WebSocket Live-Reload + Download-Endpoints
│           └── static/
│               └── viewer.html      # Minimalistisches Three.js Studio (HDRI, Shadow, Scale-Toggle)
├── examples/
│   ├── lounge_chair.py              # Referenzbeispiel 1
│   └── espresso_machine.py          # Haupt-Showcase-Test (One-Shot-Beweis)
└── tests/
    ├── test_geometry_kernel.py
    ├── test_solver.py
    ├── test_finisher.py
    ├── test_materials_export.py
    └── test_preview_server.py
```

---

## 5. Ziel-API & Code-Stil-Referenz (Gold-Standard)

Die öffentliche Python-DSL muss exakt so sauber, kompakt und selbsterklärend bedienbar sein wie in diesem Beispiel. **Ein vollständiges Designer-Objekt muss ohne eine einzige manuelle Weltkoordinate auskommen:**

```python
from intent3d import Scene, Shape, C

scene = Scene(name="espresso_machine", auto_fillet=True, shadow_gap=0.0015)

# 1. Teile über High-Level-Formen + reale Konstanten definieren
base = scene.add(
    "drip_tray",
    Shape.box(width=0.26, depth=0.30, height=0.045),
    material="brushed_steel",
)
body = scene.add(
    "main_body",
    Shape.box(width=0.26, depth=0.20, height=0.32),
    material="matte_black_metal",
)
group_head = scene.add(
    "group_head",
    Shape.revolve(profile=[(0.0, 0.0), (0.042, 0.0), (0.045, 0.02), (0.038, 0.06), (0.0, 0.06)]),
    material="chrome",
)
mug = scene.add(
    "cup",
    Shape.cylinder(radius=0.036, height=0.085).shell(thickness=C.CUP_WALL_THICKNESS, open_face="top"),
    material="ceramic_white",
)

# 2. Semantische Constraints statt XYZ-Koordinaten
scene.ground(base)
scene.dock(body.socket("bottom_back"), base.socket("top_back"))
scene.dock(group_head.socket("back"), body.socket("front"), offset=(0.0, 0.0, 0.06))
scene.dock(mug.socket("bottom"), base.socket("top_front"), offset=(0.0, 0.02, 0.0))

# 3. Kompilieren, prüfen, exportieren & live in die Studio-Preview pushen
result = scene.compile(output_dir="exports")
assert result.report.is_stable is True
assert result.report.floating_parts == []
```

**Stilregeln:**
- Einheiten sind durchgängig **Meter** (1.0 = 1m). Koordinatensystem: **Z ist oben** (CAD-Standard); beim GLB-Export wird sauber ins glTF-System (Y-up) konvertiert.
- Keine Magic Numbers im Kerncode; klare Dataclasses für `Socket`, `Constraint`, `CompileReport`, `MaterialPreset`.
- Jede öffentliche Funktion hat vollständige Type Hints und einen knappen 1-Zeilen-Docstring.

---

## 6. Funktionale Anforderungen (EARS-Format)

### 6.1 Geometrie-Kern (`geometry_kernel.py`)
- **REQ-GEO-01:** WENN ein Teil über `Shape.box`, `Shape.cylinder`, `Shape.sphere`, `Shape.cone`, `Shape.revolve`, `Shape.loft` oder `Shape.sweep` erzeugt wird, DANN MUSS der Kern ein gültiges, geschlossenes (manifold) `build123d.Solid` zurückgeben.
- **REQ-GEO-02:** WENN `.shell(thickness, open_face)` auf einem Solid aufgerufen wird, DANN MUSS das Volumen exakt um `thickness` ausgehöhlt werden, mit der angegebenen Fläche geöffnet.
- **REQ-GEO-03:** WENN `union`, `subtract` oder `intersect` aufgerufen wird, DANN MUSS das Ergebnis gültig bleiben; schlägt eine B-Rep-Operation fehl, MUSS eine aussagekräftige `GeometryError`-Exception mit Bauteilnamen geworfen werden.
- **REQ-GEO-04:** Struktur-Operatoren `mirror(axis)`, `linear_array(count, spacing, axis)` und `radial_array(count, radius, axis)` MÜSSEN zusammengesetzte Bauteile erzeugen, ohne dass die KI Schleifen schreiben muss.

### 6.2 Sockets & Constraint-Solver (`sockets.py`, `solver.py`)
- **REQ-SOL-01:** Jedes registrierte Bauteil MUSS automatisch Standard-Sockets aus seiner lokalen Bounding Box generieren: `center`, `top`, `bottom`, `front`, `back`, `left`, `right`, sowie kombinierte Kanten-/Ecken-Anker (`top_front`, `top_back`, `bottom_back`, `bottom_front`, `bottom_corner(quadrant, inset)`).
- **REQ-SOL-02:** WENN `scene.dock(src_socket, dst_socket, offset)` definiert wird, DANN MUSS der Solver `src` so verschieben (und optional an der Normale ausrichten), dass `src_socket` exakt auf `dst_socket + offset` liegt.
- **REQ-SOL-03:** WENN `scene.ground(part)` definiert wird, DANN MUSS `part.bbox.min_z` exakt `0.0` betragen.
- **REQ-SOL-04:** WENN `scene.fit_between(part, socket_a, socket_b)` definiert wird, DANN MUSS der Solver das Bauteil entlang der Verbindungsachse exakt auf die Distanz zwischen `socket_a` und `socket_b` skalieren/positionieren.
- **REQ-SOL-05:** Der Solver MUSS Abhängigkeiten als gerichteten Graphen topologisch auflösen. WENN ein Zirkelbezug (Cycle) existiert, DANN MUSS sofort ein `CyclicConstraintError` mit den beteiligten Bauteilnamen geworfen werden.

### 6.3 Ergonomie- & Proportions-Konstanten (`constants.py`)
- **REQ-CON-01:** Das Modul `C` MUSS mindestens 25 praxisrelevante Standardmaße in Metern bereitstellen (u. a. `CHAIR_SEAT_HEIGHT=0.45`, `TABLE_HEIGHT=0.75`, `DOOR_HEIGHT=2.10`, `DOOR_WIDTH=0.90`, `HUMAN_GRIP_DIAMETER=0.032`, `CUP_WALL_THICKNESS=0.004`, `SHEET_METAL_THICKNESS=0.002`).

### 6.4 Auto-Finishing-Compiler (`finisher.py`)
- **REQ-FIN-01 (Absturzsicheres Auto-Fillet):** WENN `auto_fillet=True` aktiv ist, DANN MUSS der Compiler vor der Tesselierung scharfe B-Rep-Kanten materialabhängig verrunden (`metal`: 0.0008m, `wood`: 0.0025m, `plastic`: 0.0015m, `ceramic`: 0.002m).
- **REQ-FIN-02 (Fallback-Garantie):** WENN OpenCASCADE ein Fillet mit dem Zielradius ablehnt, DANN MUSS der Finisher den Radius automatisch stufenweise reduzieren (z. B. 50 %, 25 %, 10 %) oder problematische Einzelkanten überspringen – **ein Auto-Fillet darf niemals den Build abbrechen**.
- **REQ-FIN-03 (Shadow Gaps):** WENN `shadow_gap` größer als `0` ist und zwei angrenzende Bauteile unterschiedliche Materialien haben, DANN MUSS ein minimaler Fugen-Versatz berücksichtigt werden, sodass Kanten im Rendering klar getrennt wirken.
- **REQ-FIN-04 (Physik- & Diagnose-Report):** Jeder Compile-Lauf MUSS ein `CompileReport` (JSON-serialisierbar) liefern mit:
  - `overall_bbox_m` (Breite, Tiefe, Höhe)
  - `floating_parts` (Teile ohne Kontakt zu Boden oder anderen Teilen, Toleranz 2mm)
  - `unintended_collisions` (Paare mit echtem Volumen-Überlapp über Toleranz)
  - `center_of_mass` und `is_stable` (liegt der XY-Schwerpunkt innerhalb der konvexen Hülle der Bodenkontaktfläche?)
  - `fillet_warnings` (falls Fallbacks gegriffen haben)

### 6.5 Zero-UV Procedural Material Baker (`materials.py`, `exporter.py`)
- **REQ-MAT-01:** Mindestens 15 benannte PBR-Presets MÜSSEN verfügbar sein (`brushed_steel`, `chrome`, `matte_black_metal`, `anodized_aluminum`, `oak_wood`, `walnut_wood`, `matte_plastic`, `glossy_plastic`, `ceramic_white`, `concrete`, `glass`, `leather_brown`, `rubber_matte`, `brass`, `fabric_gray`).
- **REQ-MAT-02:** Für jedes tesselierte Mesh MÜSSEN automatisch Triplanar-UVs (basierend auf Face-Normalen und realer Welt-Skalierung) sowie eine approximierte Vertex-AO- und Curvature-Schattierung berechnet werden (via `numpy`/`trimesh`), damit Kanten und Fugen plastisch wirken – ohne manuelles UV-Unwrapping.
- **REQ-EXP-01:** `scene.compile()` MUSS fehlerfrei exportieren nach:
  - `<name>.glb` (mit PBR-Materialien, Vertex-Colors/AO, Y-up-Konvertierung)
  - `<name>.stl` (wasserdichtes Gesamt-Mesh)
  - `<name>.step` (B-Rep CAD-Assembly)
  - `<name>_report.json` (Diagnose-Report)

### 6.6 Zero-UI Studio-Preview (`preview/server.py`, `viewer.html`)
- **REQ-UI-01:** Der lokale FastAPI-Server MUSS `viewer.html` unter `/` ausliefern, den neuesten Export unter `/api/model/latest.glb` (sowie `.stl`, `.step`, `report.json`) bereitstellen und über WebSocket `/ws` bei jedem neuen `scene.compile()` (oder HTTP-POST `/api/notify`) ein Reload-Event pushen.
- **REQ-UI-02:** `viewer.html` MUSS ein ablenkungsfreies Studio zeigen:
  - Neutrale Studio-Umgebung (`RoomEnvironment` in Three.js für realistische Metall-/Keramik-Reflexionen), weicher Bodenschatten, flüssige `OrbitControls`, automatisches Camera-Framing auf die Bounding Box des Modells.
  - Exakt 3 diskrete Overlay-Elemente in einer Ecke: (1) Live-Status + Maße/Stabilitäts-Badge aus `report.json`, (2) Maßstabs-Toggle (10cm-Bodenraster + 1,75m-Referenzsilhouette ein/aus), (3) Download-Buttons (`.glb`, `.stl`, `.step`).
  - **Keine** Bearbeitungswerkzeuge, Szenen-Bäume oder Parameter-Slider.

---

## 7. Grenzen (Three-Tier Boundaries)

### ALWAYS DO (Autonom ausführen)
- Nach jeder abgeschlossenen Implementierungsphase die zugehörigen `pytest`-Tests schreiben und ausführen.
- Bei Geometrie-Fehlern oder Fillet-Fehlschlägen deterministische Fallbacks + strukturierte Warnungen im `CompileReport` einbauen.
- Alle Exporte im Test wirklich auf Disk schreiben und mit `trimesh.load()` rückprüfen (Validierung von Vertices, Faces, Materialien, Dateigröße größer 0).
- `ruff check` sauber halten.

### ASK FIRST (Stoppen und Rückfrage stellen)
- Bevor ein zusätzliches schwergewichtiges Python-Paket installiert wird, das nicht in Abschnitt 3 steht.
- Falls `build123d` in der lokalen Python-Umgebung System-Abhängigkeiten vermisst und ein alternativer B-Rep-Pfad nötig wäre.

### NEVER DO (Harte Verbote)
- Niemals eine fehlgeschlagene Assertion oder einen Test löschen/auskommentieren, um „grün“ zu werden.
- Niemals `bpy` (Blender) oder eine GUI-Bibliothek wie PyQt/Tkinter einbinden.
- Niemals harte absolute Dateipfade (wie `/Users/...`) in Quellcode oder Tests committen.
- Niemals stille `except Exception: pass`-Blöcke ohne Logging oder Report-Eintrag schreiben.

---

## 8. Gated Execution Plan (Selbst-prüfender Ablauf)

Arbeite diese 5 Phasen streng nacheinander ab. Dokumentiere nach jedem Gate kurz das Testergebnis.

1. **Phase 1 — Fundament & Geometrie-Kern:**
   - `pyproject.toml`, `constants.py`, `geometry_kernel.py`.
   - **Gate 1:** `pytest -v tests/test_geometry_kernel.py` — testet Primitives, `revolve`, `loft`, `sweep`, `shell`, Booleans und `radial_array`/`linear_array`/`mirror` auf geschlossene Solids.
2. **Phase 2 — Sockets, Solver & DSL:**
   - `sockets.py`, `solver.py`, `dsl.py`, `__init__.py`.
   - **Gate 2:** `pytest -v tests/test_solver.py` — testet `ground`, verkettetes `dock`, `fit_between` und `CyclicConstraintError`.
3. **Phase 3 — Auto-Finisher & Physik-Analyse:**
   - `finisher.py`.
   - **Gate 3:** `pytest -v tests/test_finisher.py` — testet Auto-Fillet inkl. erzwungenem Radius-Fallback (bewusst zu großer Radius darf nicht crashen), Erkennung eines absichtlich schwebenden Teils und Stabilitäts-Check (kippendes vs. stabiles Objekt).
4. **Phase 4 — Zero-UV Material Baker & Exporter:**
   - `materials.py`, `exporter.py`.
   - **Gate 4:** `pytest -v tests/test_materials_export.py` — exportiert ein Multi-Material-Objekt nach `.glb`, `.stl`, `.step`, lädt das `.glb` mit `trimesh` neu und verifiziert UVs, Materialien und Y-up-Orientierung.
5. **Phase 5 — Zero-UI Studio-Preview & One-Shot-Showcase:**
   - `preview/server.py`, `preview/static/viewer.html`, `examples/espresso_machine.py`, `examples/lounge_chair.py`.
   - **Gate 5:** `pytest -v` (alle Tests grün), `ruff check src tests` fehlerfrei, und `python examples/espresso_machine.py` erzeugt valide `.glb`/`.stl`/`.step`/`report.json`-Dateien mit `is_stable == True` und `floating_parts == []`.