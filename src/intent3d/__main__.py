"""Allow running Intent3D CLI via `python -m intent3d`."""

from __future__ import annotations

from intent3d.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
