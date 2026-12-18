"""Pre-compile the 3 showcase projects into packaging/starter_exports/ for standalone builds."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.architect_lamp import build_architect_lamp  # noqa: E402
from examples.espresso_machine import build_espresso_machine  # noqa: E402
from examples.lounge_chair import build_lounge_chair  # noqa: E402


def main() -> None:
    """Compile all 3 starter projects cleanly with espresso_machine set as initial active model."""
    out_dir = ROOT / "packaging" / "starter_exports"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for builder in (build_architect_lamp, build_lounge_chair, build_espresso_machine):
        scene = builder()
        res = scene.compile(output_dir=out_dir, notify_preview=False)
        assert res.report.is_stable is True, f"{scene.name} unstable"
        assert res.report.floating_parts == [], f"{scene.name} has floating parts"
        assert res.report.unintended_collisions == [], f"{scene.name} has collisions"
        print(f"Bundled starter: {res.scene_name} -> {res.glb_path}")


if __name__ == "__main__":
    main()
