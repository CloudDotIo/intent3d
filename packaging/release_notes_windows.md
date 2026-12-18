## Intent3D Studio — Windows Standalone App

Einfach herunterladen und per **Doppelklick** starten — **kein Python und kein Terminal nötig**.

### So startest du
1. Lade **`Intent3D-Studio-Windows.exe`** unten unter *Assets* herunter.
2. Mache einen **Doppelklick** auf die Datei *(bei Windows SmartScreen ggf. „Weitere Informationen“ → „Trotzdem ausführen“ wählen, da die Exe noch nicht kostenpflichtig code-signiert ist)*.
3. Das Konsolenfenster startet den lokalen Server und öffnet **Intent3D Studio** automatisch in deinem Browser.
4. Zum Beenden einfach das Konsolenfenster schließen.

### Enthaltene Funktionen
- **3 fertige Starter-Projekte** direkt beim ersten Start: `espresso_machine`, `lounge_chair`, `architect_lamp` (gespeichert in `Dokumente\Intent3D`).
- **Projekt-Galerie** oben links zum Durchklicken (oder Pfeiltasten `←` / `→`).
- **Import per Button oder Drag & Drop** für `.glb`, `.stl`, `.step`/`.stp` und Intent3D-`.py`-Szenenskripte (kompletter `build123d` / OpenCASCADE CAD-Kern ist eingebaut).
- **Export** jedes Projekts als **`.GLB`**, **`.STL`** und **`.STEP`**.
- **Kamera-Navigation** (`3/4`, `Front`, `Side`, `Top`, `Orbit`-Drehteller) und **Maßstabs-Toggle** (`10cm`-Raster + `1,75m`-Mensch-Silhouette).

## v0.2.0
- Neu: Antigravity Chat im Studio (nutzt `agy` CLI mit deinem Google-Free-Kontingent), inkl. Auto-Reparatur bei Physik-/Kompilierfehlern.

## v0.2.1
- Chat zeigt angemeldetes Google-Konto (falls agy die E-Mail ausgibt) und die in dieser Sitzung verbrauchten Tokens.
