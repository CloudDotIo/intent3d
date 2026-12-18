# ruff: noqa: E501
"""Official Antigravity CLI (agy) bridge enabling Free-Quota Agent Chat inside Intent3D Studio.

Uses the user's local Antigravity CLI (`agy`) authenticated with their personal Google Account
(Antigravity Free Starter Quota — no paid API keys or extra token purchases required).
Generated Intent3D Python scripts are compiled locally inside Intent3D Studio (including
frozen Windows .exe builds) with automatic physics & syntax self-repair.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from intent3d.constants import C
from intent3d.materials import list_materials
from intent3d.preview.importer import ImportAssetError, _sanitize_slug, import_asset_bytes

logger = logging.getLogger(__name__)

WINDOWS_INSTALL_PS = "irm https://antigravity.google/cli/install.ps1 | iex"
WINDOWS_INSTALL_CMD = (
    "curl -fsSL https://antigravity.google/cli/install.cmd -o install.cmd"
    " && install.cmd && del install.cmd"
)
UNIX_INSTALL_SH = "curl -fsSL https://antigravity.google/cli/install.sh | bash"

MAX_AUTO_REPAIRS = 2
DEFAULT_AGY_TIMEOUT_S = 240.0


class AgentBridgeError(RuntimeError):
    """Raised when the Antigravity CLI bridge encounters an operational or auth error."""

    def __init__(self, message: str, *, code: str = "agent_error", status_code: int = 500) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class AgentTurnResult:
    """Result returned by a single Antigravity CLI turn."""

    response: str
    conversation_id: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    duration_seconds: float | None = None


@dataclass
class AgentChatOutcome:
    """Complete outcome of a user chat request (including optional CAD compilation & repairs)."""

    reply: str
    conversation_id: str | None
    code: str | None = None
    slug: str | None = None
    scene_name: str | None = None
    manifest: dict[str, Any] | None = None
    report: dict[str, Any] | None = None
    repair_attempts: int = 0
    compile_error: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)


ProgressCallback = Callable[[str, str], None]


class AgySession(Protocol):
    """Protocol for a multi-turn Antigravity CLI session (mockable for deterministic tests)."""

    def ask(
        self,
        prompt: str,
        *,
        on_delta: Callable[[str], None] | None = None,
    ) -> AgentTurnResult: ...

    def close(self) -> None: ...


SessionFactory = Callable[[str, str | None, str | None], AgySession]


def _subprocess_creation_flags() -> int:
    """Suppress transient console windows when spawning helper commands on Windows."""
    if os.name == "nt":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    return 0


def _platform_name() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return "windows"
    if sys_name == "darwin":
        return "macos"
    return "linux"


def find_agy_executable() -> str | None:
    """Locate the official Antigravity CLI (`agy`) binary across PATH and standard install dirs."""
    override = os.environ.get("INTENT3D_AGY_BIN", "").strip()
    if override and Path(override).is_file():
        return str(Path(override).resolve())

    for cand in ("agy", "agy.exe"):
        found = shutil.which(cand)
        if found:
            return found

    home = Path.home()
    candidates: list[Path] = []
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            candidates.append(Path(local_app_data) / "agy" / "bin" / "agy.exe")
            candidates.append(Path(local_app_data) / "Programs" / "antigravity-cli" / "agy.exe")
        candidates.append(home / "AppData" / "Local" / "agy" / "bin" / "agy.exe")
        candidates.append(home / ".local" / "bin" / "agy.exe")
    else:
        candidates.extend(
            [
                home / ".local" / "bin" / "agy",
                Path("/usr/local/bin/agy"),
                Path("/opt/homebrew/bin/agy"),
            ]
        )

    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def _run_quick_cmd(args: list[str], *, timeout: float = 8.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        creationflags=_subprocess_creation_flags(),
    )


def build_intent3d_system_prompt() -> str:
    """Build a compact, high-precision Intent3D CAD system prompt for Antigravity."""
    materials_csv = ", ".join(list_materials())
    key_constants = [
        "CHAIR_SEAT_HEIGHT",
        "CHAIR_SEAT_WIDTH",
        "CHAIR_SEAT_DEPTH",
        "LOUNGE_SEAT_HEIGHT",
        "TABLE_HEIGHT",
        "DESK_HEIGHT",
        "COFFEE_TABLE_HEIGHT",
        "SIDE_TABLE_HEIGHT",
        "TABLETOP_THICKNESS",
        "DESK_LAMP_HEIGHT",
        "LAMP_SHADE_DIAMETER",
        "COFFEE_MUG_RADIUS",
        "COFFEE_MUG_HEIGHT",
        "ESPRESSO_CUP_RADIUS",
        "ESPRESSO_CUP_HEIGHT",
        "BOTTLE_DIAMETER",
        "BOTTLE_HEIGHT",
        "WOOD_PLANK_THICKNESS",
        "TUBE_FURNITURE_DIAMETER",
        "SHADOW_GAP_FINE",
        "SHADOW_GAP_STANDARD",
    ]
    const_lines = ", ".join(f"C.{k}={getattr(C, k)}" for k in key_constants if hasattr(C, k))

    return f"""Du bist der eingebettete 3D-CAD-Konstruktions-Agent von **Intent3D Studio**.
Der Nutzer beschreibt im Chat ein 3D-Objekt oder eine Änderung. Du entwirfst dafür ein vollständiges, sofort kompilierbares Intent3D-Python-Skript.

KRITISCHE REGELN FÜR DIE AUSFÜHRUNG:
1. Rufe KEINE Tools, KEINE Shell-Befehle, KEINE Datei-Lese- oder Datei-Schreib-Tools auf. Intent3D Studio kompiliert deinen Code automatisch selbst im integrierten CAD-Kernel.
2. Wenn der Nutzer ein 3D-Modell anfordert oder das aktuelle Modell ändern will, antworte mit:
   - 1–2 kurzen, freundlichen Sätzen in der Sprache des Nutzers, was du konstruiert hast.
   - GENAU EINEM vollständigen ```python ... ``` Codeblock mit dem kompletten Intent3D-Skript.
3. Wenn der Nutzer nur eine reine Verständnisfrage stellt (z. B. "Welche Materialien gibt es?"), antworte kurz ohne Codeblock.

INTENT3D KONSTRUKTIONS-GESETZE (SI-Meter: 1.0 = 1m, Z-Achse = oben):
- **ZERO WORLD COORDINATES**: Positioniere getrennte Bauteile NIEMALS mit `Shape.translate()` im Weltkoordinatensystem! Nutze ausschließlich semantische Constraints:
  - `scene.ground(*parts, elevation=0.0)` (stellt Teile exakt auf den Boden Z=0)
  - `scene.dock(src_socket, dst_socket, offset=(0, 0, 0), align_normal=False, rotation_deg=0.0)`
  - `scene.place_on(part, target, face="top", u=0.5, v=0.5, offset=0.0, src_socket=None)`
  - `scene.stack(p1, p2, p3, gap=0.0)`
  - `scene.align(part, target, axes="xy", mode="center", offset=(0, 0, 0))`
  - `scene.fit_between(part, socket_a, socket_b, inset=0.0)` (spannt Streben/Arme exakt zwischen zwei Sockets!)
  - `scene.add_corner_legs("leg", target_part, leg_shape, inset=0.04, material="oak_wood", splay_deg=4.0)`
- **SOCKETS** auf jedem `Part`:
  - `part.socket("top" | "bottom" | "front" | "back" | "left" | "right" | "center" | "top_front" | "bottom_back" | ...)`
  - `part.surface(face, u=0.5, v=0.5, offset=0.0)` (u, v in 0..1 auf jeder Fläche)
  - `part.bottom_corner("fl" | "fr" | "bl" | "br", inset=0.04)` / `part.top_corner(...)`
  - `part.add_socket(name, position=(x, y, z), normal=(nx, ny, nz))`
- **SHAPE PRIMITIVE & OPERATIONEN** (`from intent3d import C, Scene, Shape`):
  - `Shape.box(width, depth, height)` | `Shape.rounded_box(width, depth, height, radius=0.005)`
  - `Shape.cylinder(radius, height)` | `Shape.tube(outer_radius, inner_radius, height)` | `Shape.cone(bottom_radius, top_radius, height)`
  - `Shape.sphere(radius)` | `Shape.capsule(radius, length, axis="Z")` | `Shape.torus(major_radius, minor_radius)`
  - `Shape.prism(sides, radius, height)` | `Shape.stadium(width, depth, height)`
  - `Shape.extrude_polygon([(x, y), ...], height, fillet_2d=0.0)`
  - `Shape.revolve([(r, z), ...], axis="Z", angle=360.0)` (Profil mit r >= 0, Anfang & Ende idealerweise bei r=0 für geschlossene Rotationskörper!)
  - `Shape.loft([{{"shape": "circle", "radius": ..., "z": ...}}, ...])` (auch `shape="rect"` mit `width`, `depth`, `corner_radius`)
  - `Shape.pipe([(x, y, z), ...], radius, inner_radius=0.0, smooth=True)`
  - Operationen (immutable, verketten!): `.shell(thickness, open_face="top")`, `.fillet(r)`, `.chamfer(s)`, `.cut_hole(diameter, depth, face="top", offset=(0, 0))`, `.union(other)`, `.subtract(other)`, `.rotate("X"|"Y"|"Z", angle_deg)`, `.scale(factor)`, `.mirror("X"|"Y"|"Z")`, `.linear_array(count, spacing, axis="X")`, `.radial_array(count, radius, axis="Z")`
- **PHYSIK & DESIGN-QUALITÄT**:
  - Jedes Modell muss stabil stehen (`is_stable=True`), darf KEINE schwebenden Teile (`floating_parts=[]`) und KEINE ungewollten Kollisionen (`unintended_collisions=[]`) haben.
  - Nutze realistische Proportionen (z. B. `C.mm(12)`, `C.cm(25)`, {const_lines}).
  - Konstruiere detailreich aus mehreren kontrastierenden Bauteilen & Materialien (z. B. Sockel, Korpus, Akzente, Bedienelemente, Gummifüße) statt nur eines einzelnen primitiven Blocks!
  - Gib der Scene einen klaren englischen `snake_case` Namen: `Scene(name="scandi_desk_lamp", auto_fillet=True, shadow_gap=C.SHADOW_GAP_FINE)`.
  - Rufe `scene.compile()` NICHT auf oberster Ebene auf — definiere einfach `def build_scene() -> Scene:` oder `scene = Scene(...)`.
- **VERFÜGBARE MATERIALIEN (nur exakt diese Namen nutzen!)**:
  {materials_csv}

KURZES GOLD-STANDARD BEISPIEL:
```python
from intent3d import C, Scene, Shape

def build_scene() -> Scene:
    scene = Scene(name="oak_brass_lamp", auto_fillet=True, shadow_gap=C.SHADOW_GAP_FINE)
    base = scene.add("base", Shape.cylinder(0.085, 0.024), material="oak_wood")
    collar = scene.add("collar", Shape.cylinder(0.022, 0.016), material="brass")
    stem = scene.add("stem", Shape.cylinder(0.010, 0.28), material="brass")
    shade = scene.add(
        "shade",
        Shape.cone(0.11, 0.032, 0.13).shell(0.003, open_face="bottom"),
        material="ceramic_white",
    )
    bulb = scene.add("bulb", Shape.sphere(0.022), material="emissive_warm")

    scene.ground(base)
    scene.stack(base, collar, stem)
    scene.dock(shade.socket("top"), stem.socket("top"), offset=(0.0, 0.0, 0.035))
    scene.dock(bulb.socket("top"), stem.socket("top"), offset=(0.0, 0.0, 0.02))
    return scene
```"""


_CODE_FENCE_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def extract_email(text: str | None) -> str | None:
    """Pull a Google account e-mail out of `agy login --status` output, if it prints one."""
    m = _EMAIL_RE.search(text or "")
    return m.group(0) if m else None


def extract_python_code(text: str) -> str | None:
    """Extract the primary Intent3D Python script from a fenced Markdown response."""
    matches = [m.group(1).strip() for m in _CODE_FENCE_RE.finditer(text) if m.group(1).strip()]
    if not matches:
        return None
    intent_matches = [
        blk for blk in matches if ("intent3d" in blk or "Scene(" in blk or "Shape." in blk)
    ]
    candidates = intent_matches or matches
    return max(candidates, key=len)


def strip_code_blocks(text: str) -> str:
    """Return the human-readable prose outside fenced Python code blocks."""
    cleaned = _CODE_FENCE_RE.sub("", text).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


_SCENE_NAME_RE = re.compile(
    r"""Scene\(\s*(?:name\s*=\s*)?["']([A-Za-z0-9_\-\s]{2,48})["']""",
)


def infer_scene_slug(code: str, fallback_prompt: str) -> str:
    """Infer a safe snake_case project slug from the Scene(...) name or prompt."""
    match = _SCENE_NAME_RE.search(code)
    if match:
        return _sanitize_slug(match.group(1))
    words = re.findall(r"[a-zA-Z0-9]+", fallback_prompt.lower())[:4]
    if words:
        return _sanitize_slug("_".join(words))
    return "agent_asset"


class StreamingAgySession:
    """Drives a persistent `agy --input-format stream-json --output-format stream-json` process."""

    def __init__(
        self,
        agy_path: str,
        *,
        conversation_id: str | None = None,
        model: str | None = None,
        timeout_s: float = DEFAULT_AGY_TIMEOUT_S,
    ) -> None:
        self._agy_path = agy_path
        self._timeout_s = timeout_s
        self._temp_dir = tempfile.TemporaryDirectory(prefix="intent3d_agy_")
        cmd = [
            agy_path,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--print-timeout",
            f"{max(30, int(timeout_s))}s",
        ]
        if conversation_id:
            cmd.extend(["--conversation", conversation_id])
        if model:
            cmd.extend(["--model", model])

        self._stderr_lines: list[str] = []
        self._proc = subprocess.Popen(
            cmd,
            cwd=self._temp_dir.name,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=_subprocess_creation_flags(),
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        self._conversation_id: str | None = conversation_id

    def _drain_stderr(self) -> None:
        if self._proc.stderr is None:
            return
        for line in self._proc.stderr:
            stripped = line.strip()
            if stripped:
                self._stderr_lines.append(stripped)
                if len(self._stderr_lines) > 40:
                    self._stderr_lines = self._stderr_lines[-40:]

    def ask(
        self,
        prompt: str,
        *,
        on_delta: Callable[[str], None] | None = None,
    ) -> AgentTurnResult:
        """Send one prompt message on stdin and read NDJSON events until the turn's result."""
        if self._proc.stdin is None or self._proc.stdout is None:
            raise AgentBridgeError("Antigravity CLI pipes are unavailable.")

        payload = json.dumps({"event": "user", "message": {"content": prompt}}, ensure_ascii=False)
        try:
            self._proc.stdin.write(payload + "\n")
            self._proc.stdin.flush()
        except OSError as exc:
            stderr_tail = " | ".join(self._stderr_lines[-4:])
            raise AgentBridgeError(
                f"Verbindung zu Antigravity CLI unterbrochen: {stderr_tail or exc}",
                code="agy_pipe_error",
                status_code=502,
            ) from exc

        result_holder: list[AgentTurnResult] = []
        error_holder: list[Exception] = []

        def _read_turn() -> None:
            assert self._proc.stdout is not None
            try:
                for raw_line in self._proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue

                    ev_type = event.get("event")
                    if ev_type == "init":
                        cid = event.get("conversation_id")
                        if isinstance(cid, str) and cid:
                            self._conversation_id = cid
                    elif ev_type == "step_update":
                        step = event.get("step_update")
                        if isinstance(step, dict):
                            cid = step.get("conversation_id")
                            if isinstance(cid, str) and cid:
                                self._conversation_id = cid
                            delta = step.get("text_delta")
                            if isinstance(delta, str) and delta and on_delta is not None:
                                on_delta(delta)
                    elif ev_type == "result":
                        res = event.get("result")
                        if not isinstance(res, dict):
                            res = event
                        status = str(res.get("status", "")).upper()
                        cid = res.get("conversation_id") or self._conversation_id
                        if isinstance(cid, str) and cid:
                            self._conversation_id = cid
                        if status and status != "SUCCESS":
                            err_msg = str(res.get("error") or f"Antigravity status: {status}")
                            code = (
                                "auth_required"
                                if any(
                                    k in err_msg.lower()
                                    for k in ("auth", "login", "sign in", "credential")
                                )
                                else "agy_error"
                            )
                            http_status = 401 if code == "auth_required" else 502
                            error_holder.append(
                                AgentBridgeError(err_msg, code=code, status_code=http_status)
                            )
                            return
                        raw_usage = res.get("usage")
                        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
                        dur = res.get("duration_seconds")
                        result_holder.append(
                            AgentTurnResult(
                                response=str(res.get("response") or ""),
                                conversation_id=self._conversation_id,
                                usage=usage,
                                duration_seconds=float(dur)
                                if isinstance(dur, (int, float))
                                else None,
                            )
                        )
                        return
            except Exception as exc:
                error_holder.append(exc)

        reader = threading.Thread(target=_read_turn, daemon=True)
        reader.start()
        reader.join(timeout=self._timeout_s)

        if reader.is_alive():
            self.close()
            raise AgentBridgeError(
                f"Antigravity CLI hat nach {int(self._timeout_s)}s nicht geantwortet (Timeout).",
                code="agy_timeout",
                status_code=504,
            )

        if error_holder:
            err = error_holder[0]
            if isinstance(err, AgentBridgeError):
                raise err
            raise AgentBridgeError(str(err), code="agy_error", status_code=502) from err

        if not result_holder:
            stderr_tail = " | ".join(self._stderr_lines[-4:])
            lower = stderr_tail.lower()
            if any(k in lower for k in ("auth", "login", "sign in", "not authenticated")):
                raise AgentBridgeError(
                    "Bitte melde dich zuerst mit deinem Google-Konto bei Antigravity an.",
                    code="auth_required",
                    status_code=401,
                )
            raise AgentBridgeError(
                f"Antigravity CLI wurde unerwartet beendet. {stderr_tail}".strip(),
                code="agy_exited",
                status_code=502,
            )

        return result_holder[0]

    def close(self) -> None:
        """Gracefully close stdin and terminate the agy subprocess if needed."""
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=5.0)
        except Exception:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
        with contextlib.suppress(Exception):
            self._temp_dir.cleanup()


def _default_session_factory(
    agy_path: str,
    conversation_id: str | None,
    model: str | None,
) -> AgySession:
    return StreamingAgySession(agy_path, conversation_id=conversation_id, model=model)


class AgentBridge:
    """Manages Antigravity CLI detection, Google OAuth login, chat state, and CAD auto-repair."""

    def __init__(
        self,
        export_dir: Path,
        *,
        agy_finder: Callable[[], str | None] | None = None,
        status_checker: Callable[[str], tuple[bool, str]] | None = None,
        version_checker: Callable[[str], str | None] | None = None,
        session_factory: SessionFactory | None = None,
        login_launcher: Callable[[str], None] | None = None,
        installer: Callable[[], tuple[bool, str]] | None = None,
        max_repairs: int = MAX_AUTO_REPAIRS,
    ) -> None:
        self.export_dir = Path(export_dir)
        self._agy_finder = agy_finder or find_agy_executable
        self._status_checker = status_checker or self._default_check_login
        self._version_checker = version_checker or self._default_check_version
        self._session_factory = session_factory or _default_session_factory
        self._login_launcher = login_launcher or self._default_launch_login
        self._installer = installer or self._default_install_agy
        self._max_repairs = max(0, int(max_repairs))

        self._lock = threading.Lock()
        self._chat_lock = threading.Lock()
        self._cached_version: tuple[str, str | None] | None = None
        self._login_proc: subprocess.Popen[str] | None = None

        # Active studio chat session memory (supports follow-up refinement turns)
        self.conversation_id: str | None = None
        self.last_script: str | None = None
        self.last_slug: str | None = None
        self.last_scene_name: str | None = None
        self.messages: list[dict[str, Any]] = []
        # Tokens consumed by this Studio process (remaining quota is not exposed by agy headless)
        self.session_usage: dict[str, int] = {}
        self.session_requests: int = 0

    @staticmethod
    def _default_check_login(agy_path: str) -> tuple[bool, str]:
        try:
            proc = _run_quick_cmd([agy_path, "login", "--status"], timeout=8.0)
        except Exception as exc:
            return False, f"Statusprüfung fehlgeschlagen: {exc}"
        combined = (proc.stdout or proc.stderr or "").strip()
        if proc.returncode == 0:
            return True, combined or "Angemeldet (Antigravity Google-Konto)"
        return False, combined or "Nicht bei Antigravity angemeldet."

    @staticmethod
    def _default_check_version(agy_path: str) -> str | None:
        try:
            proc = _run_quick_cmd([agy_path, "--version"], timeout=5.0)
            if proc.returncode == 0:
                line = (proc.stdout or proc.stderr or "").strip().splitlines()
                return line[0].strip() if line else None
        except Exception:
            pass
        return None

    def _default_launch_login(self, agy_path: str) -> None:
        if self._login_proc is not None and self._login_proc.poll() is None:
            return
        self._login_proc = subprocess.Popen(
            [agy_path, "login"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            creationflags=_subprocess_creation_flags(),
        )

    @staticmethod
    def _default_install_agy() -> tuple[bool, str]:
        if os.name == "nt":
            cmd = [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                WINDOWS_INSTALL_PS,
            ]
        else:
            cmd = ["bash", "-lc", UNIX_INSTALL_SH]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
                creationflags=_subprocess_creation_flags(),
            )
        except Exception as exc:
            return False, f"Installer konnte nicht gestartet werden: {exc}"
        tail = "\n".join((proc.stdout or proc.stderr or "").strip().splitlines()[-8:])
        return proc.returncode == 0, tail

    def check_status(self) -> dict[str, Any]:
        """Inspect whether `agy` CLI is installed and authenticated with the user's Google account."""
        plat = _platform_name()
        install_cmd = WINDOWS_INSTALL_PS if plat == "windows" else UNIX_INSTALL_SH
        agy_path = self._agy_finder()
        if not agy_path:
            return {
                "installed": False,
                "logged_in": False,
                "ready": False,
                "agy_path": None,
                "version": None,
                "platform": plat,
                "install_command": install_cmd,
                "install_command_cmd": WINDOWS_INSTALL_CMD,
                "auth_detail": "Antigravity CLI (agy) ist noch nicht installiert.",
                "account_email": None,
                "session_usage": self._usage_summary(),
                "quota_remaining": None,
                "quota_note": (
                    "Nutzt dein kostenloses persönliches Antigravity-Konto "
                    "(wöchentliches Free-Kontingent, kein API-Key nötig)."
                ),
                "conversation_id": self.conversation_id,
                "has_active_script": self.last_script is not None,
            }

        logged_in, detail = self._status_checker(agy_path)
        if self._cached_version and self._cached_version[0] == agy_path:
            version = self._cached_version[1]
        else:
            version = self._version_checker(agy_path)
            self._cached_version = (agy_path, version)

        return {
            "installed": True,
            "logged_in": logged_in,
            "ready": logged_in,
            "agy_path": agy_path,
            "version": version,
            "platform": plat,
            "install_command": install_cmd,
            "install_command_cmd": WINDOWS_INSTALL_CMD,
            "auth_detail": detail,
            "account_email": extract_email(detail) if logged_in else None,
            "session_usage": self._usage_summary(),
            "quota_remaining": None,
            "quota_note": (
                "Verbunden mit deinem Antigravity Free-Kontingent "
                "(persönliches Google-Konto, ohne Zusatzkosten)."
                if logged_in
                else "Melde dich einmalig mit deinem kostenlosen Google-Konto an."
            ),
            "conversation_id": self.conversation_id,
            "has_active_script": self.last_script is not None,
        }

    def trigger_login(self) -> dict[str, Any]:
        """Launch the official `agy login` browser OAuth flow for the user's Google Account."""
        agy_path = self._agy_finder()
        if not agy_path:
            raise AgentBridgeError(
                "Antigravity CLI (agy) ist noch nicht installiert. "
                "Installiere sie zuerst mit einem Klick.",
                code="agy_not_installed",
                status_code=400,
            )
        logged_in, _ = self._status_checker(agy_path)
        if logged_in:
            return {"status": "already_logged_in", "agent": self.check_status()}

        self._login_launcher(agy_path)
        return {
            "status": "login_started",
            "message": (
                "Anmeldung im Browser gestartet. Wähle dein persönliches Google-Konto "
                "(Free-Plan) aus — Intent3D Studio verbindet sich danach automatisch."
            ),
            "agent": self.check_status(),
        }

    def install_cli(self) -> dict[str, Any]:
        """Run the official Antigravity CLI installer when explicitly requested by the user."""
        ok, output_tail = self._installer()
        status = self.check_status()
        if not status["installed"]:
            raise AgentBridgeError(
                f"Installation der Antigravity CLI konnte nicht abgeschlossen werden. "
                f"Bitte führe den Befehl manuell aus.\n{output_tail}".strip(),
                code="install_failed",
                status_code=500,
            )
        return {
            "status": "installed" if ok else "installed_with_warnings",
            "output": output_tail,
            "agent": status,
        }

    def reset_session(self) -> dict[str, Any]:
        """Clear the active conversation thread so the next prompt starts fresh."""
        with self._lock:
            self.conversation_id = None
            self.last_script = None
            self.last_slug = None
            self.last_scene_name = None
            self.messages.clear()
        return {"status": "ok", "conversation_id": None}

    def _compose_first_turn_prompt(
        self,
        user_message: str,
        *,
        active_project_slug: str | None,
        resuming_conversation: bool,
    ) -> str:
        """Build the prompt sent to Antigravity for either a fresh or follow-up turn."""
        if resuming_conversation:
            context_bits: list[str] = []
            if active_project_slug and active_project_slug != self.last_slug:
                context_bits.append(
                    f"Aktuell angezeigtes Projekt im Viewer: '{active_project_slug}'."
                )
            if self.last_script:
                context_bits.append(
                    "Falls sich die Anfrage auf das bisherige Modell bezieht, gib bitte wieder "
                    "den kompletten, aktualisierten ```python ... ``` Codeblock aus (ohne Tools aufzurufen)."
                )
            prefix = "\n".join(context_bits)
            return f"{prefix}\n\nNutzeranfrage: {user_message}".strip()

        system_prompt = build_intent3d_system_prompt()
        extra = ""
        if self.last_script:
            extra = (
                f"\n\nBISHERIGES MODELL ('{self.last_scene_name or self.last_slug}'):\n"
                f"```python\n{self.last_script}\n```\n"
                "Falls der Nutzer dieses Modell anpassen möchte, modifiziere es entsprechend; "
                "falls er ein komplett neues Objekt wünscht, baue eine neue Scene."
            )
        elif active_project_slug:
            extra = (
                f"\n\nHinweis: Im Studio-Viewer ist aktuell das Projekt "
                f"'{active_project_slug}' geöffnet."
            )

        return f"{system_prompt}{extra}\n\nNUTZERANFRAGE:\n{user_message}"

    @staticmethod
    def _format_physics_issues(report: dict[str, Any]) -> list[str]:
        issues: list[str] = []
        if report.get("is_stable") is False:
            issues.append(
                f"- Modell ist instabil (is_stable=False, stability_margin_m="
                f"{report.get('stability_margin_m')}). Schwerpunkt über die Standfläche bringen "
                "oder Basis/Beine verbreitern."
            )
        floating = report.get("floating_parts") or []
        if floating:
            issues.append(
                f"- Schwebende Bauteile erkannt: {floating}. Alle Teile müssen per "
                "`scene.ground(...)` oder `scene.dock(...)`/`scene.place_on(...)` verbunden sein."
            )
        collisions = report.get("unintended_collisions") or []
        if collisions:
            preview = collisions[:4]
            issues.append(
                f"- Ungewollte Kollisionen erkannt: {preview}. Nutze saubere Sockets, "
                "Offsets oder `inset`, damit Teile nicht ineinander ragen."
            )
        suggestions = report.get("suggestions") or []
        if suggestions:
            issues.append(f"- Diagnose-Hinweise: {suggestions[:4]}")
        return issues

    def _compile_code(self, code: str, slug: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """Compile generated Intent3D Python code into export_dir and load its CompileReport."""
        manifest = import_asset_bytes(self.export_dir, f"{slug}.py", code.encode("utf-8"))
        actual_slug = str(manifest.get("slug") or slug)
        # Preserve generated source script alongside GLB/STL/STEP for human inspection/re-import
        (self.export_dir / f"{actual_slug}.py").write_text(code, encoding="utf-8")

        report: dict[str, Any] = {}
        report_name = manifest.get("report")
        if isinstance(report_name, str) and (self.export_dir / report_name).is_file():
            report = json.loads((self.export_dir / report_name).read_text(encoding="utf-8"))
        return manifest, report

    def chat(
        self,
        message: str,
        *,
        active_project_slug: str | None = None,
        model: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> AgentChatOutcome:
        """Send a request to Antigravity CLI and track token usage of this Studio session."""
        outcome = self._chat_impl(
            message,
            active_project_slug=active_project_slug,
            model=model,
            on_progress=on_progress,
        )
        self._record_usage(outcome.usage)
        return outcome

    def _record_usage(self, usage: dict[str, Any] | None) -> None:
        if not usage:
            return
        with self._lock:
            self.session_requests += 1
            for key in ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens"):
                val = usage.get(key)
                if isinstance(val, (int, float)):
                    self.session_usage[key] = self.session_usage.get(key, 0) + int(val)

    def _usage_summary(self) -> dict[str, Any]:
        with self._lock:
            return {**self.session_usage, "requests": self.session_requests}

    def _chat_impl(
        self,
        message: str,
        *,
        active_project_slug: str | None = None,
        model: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> AgentChatOutcome:
        """Send a natural-language asset request to Antigravity CLI, compile CAD, and auto-repair."""
        cleaned_msg = message.strip()
        if not cleaned_msg:
            raise AgentBridgeError(
                "Nachricht darf nicht leer sein.", code="empty_message", status_code=400
            )

        agy_path = self._agy_finder()
        if not agy_path:
            raise AgentBridgeError(
                "Antigravity CLI (agy) ist nicht installiert. "
                "Klicke im Chat-Panel auf 'Antigravity CLI installieren'.",
                code="agy_not_installed",
                status_code=400,
            )

        logged_in, _ = self._status_checker(agy_path)
        if not logged_in:
            raise AgentBridgeError(
                "Du bist noch nicht bei Antigravity angemeldet. "
                "Klicke auf 'Mit Google anmelden', um dein kostenloses Free-Kontingent zu nutzen.",
                code="auth_required",
                status_code=401,
            )

        def emit(phase: str, detail: str) -> None:
            if on_progress is not None:
                with contextlib.suppress(Exception):
                    on_progress(phase, detail)

        with self._chat_lock:
            resuming = self.conversation_id is not None
            prompt = self._compose_first_turn_prompt(
                cleaned_msg,
                active_project_slug=active_project_slug,
                resuming_conversation=resuming,
            )

            emit("thinking", "Antigravity entwirft dein 3D-Modell…")

            session = self._session_factory(agy_path, self.conversation_id, model)
            try:
                try:
                    turn = self._ask_with_progress(session, prompt, emit)
                except AgentBridgeError as exc:
                    # If resuming an expired/invalid conversation ID failed, retry cleanly once
                    if resuming and exc.code not in ("auth_required", "agy_timeout"):
                        logger.warning(
                            "Resuming conversation %s failed (%s); retrying with fresh session.",
                            self.conversation_id,
                            exc,
                        )
                        session.close()
                        self.conversation_id = None
                        prompt = self._compose_first_turn_prompt(
                            cleaned_msg,
                            active_project_slug=active_project_slug,
                            resuming_conversation=False,
                        )
                        session = self._session_factory(agy_path, None, model)
                        turn = self._ask_with_progress(session, prompt, emit)
                    else:
                        raise

                conv_id = turn.conversation_id or self.conversation_id
                final_response = turn.response
                usage = dict(turn.usage)
                code = extract_python_code(final_response)

                if code is None:
                    # Conversational reply without 3D code
                    self.conversation_id = conv_id
                    reply_text = final_response.strip() or "Verstanden!"
                    emit("done", "Antwort erhalten.")
                    return AgentChatOutcome(
                        reply=reply_text,
                        conversation_id=conv_id,
                        usage=usage,
                    )

                # Compile + Auto-Repair Loop
                repair_attempts = 0
                best_code: str | None = None
                best_manifest: dict[str, Any] | None = None
                best_report: dict[str, Any] | None = None
                last_compile_error: str | None = None

                current_code = code
                for attempt in range(self._max_repairs + 1):
                    slug = infer_scene_slug(current_code, cleaned_msg)
                    emit(
                        "compiling",
                        f"Kompiliere B-Rep CAD & prüfe Physik ({slug})…"
                        if attempt == 0
                        else f"Kompiliere korrigierte Version ({attempt}/{self._max_repairs})…",
                    )
                    try:
                        manifest, report = self._compile_code(current_code, slug)
                        best_code = current_code
                        best_manifest = manifest
                        best_report = report
                        last_compile_error = None
                    except ImportAssetError as exc:
                        last_compile_error = str(exc)
                        if attempt >= self._max_repairs:
                            break
                        repair_attempts += 1
                        emit(
                            "repairing",
                            f"Auto-Repair {repair_attempts}/{self._max_repairs}: Behebe CAD-Fehler…",
                        )
                        repair_prompt = (
                            "Dein Intent3D-Skript konnte nicht kompiliert werden:\n"
                            f"{last_compile_error}\n\n"
                            "Bitte behebe den Fehler und antworte OHNE Tool-Aufrufe mit dem "
                            "kompletten korrigierten ```python ... ``` Skript."
                        )
                        repair_turn = self._ask_with_progress(session, repair_prompt, emit)
                        if repair_turn.conversation_id:
                            conv_id = repair_turn.conversation_id
                        if repair_turn.usage:
                            usage = dict(repair_turn.usage)
                        next_code = extract_python_code(repair_turn.response)
                        if next_code:
                            current_code = next_code
                            final_response = repair_turn.response
                        else:
                            break
                        continue

                    # Compiled successfully! Verify physics & geometry diagnostics.
                    issues = self._format_physics_issues(report)
                    if not issues or attempt >= self._max_repairs:
                        break

                    repair_attempts += 1
                    emit(
                        "repairing",
                        f"Auto-Repair {repair_attempts}/{self._max_repairs}: "
                        "Optimiere Stabilität & Kontakte…",
                    )
                    repair_prompt = (
                        "Das Modell wurde kompiliert, aber die Intent3D Physik-Prüfung hat "
                        "Probleme gefunden:\n"
                        + "\n".join(issues)
                        + "\n\nBitte korrigiere die Constraints/Proportionen so, dass `is_stable=True`, "
                        "`floating_parts=[]` und `unintended_collisions=[]` gelten. "
                        "Antworte OHNE Tool-Aufrufe mit dem kompletten korrigierten ```python ... ``` Skript."
                    )
                    repair_turn = self._ask_with_progress(session, repair_prompt, emit)
                    if repair_turn.conversation_id:
                        conv_id = repair_turn.conversation_id
                    if repair_turn.usage:
                        usage = dict(repair_turn.usage)
                    next_code = extract_python_code(repair_turn.response)
                    if next_code:
                        current_code = next_code
                        final_response = repair_turn.response
                    else:
                        break

                self.conversation_id = conv_id
                prose = strip_code_blocks(final_response)

                if best_manifest is not None and best_code is not None:
                    actual_slug = str(
                        best_manifest.get("slug") or infer_scene_slug(best_code, cleaned_msg)
                    )
                    scene_name = str(best_manifest.get("scene_name") or actual_slug)
                    self.last_script = best_code
                    self.last_slug = actual_slug
                    self.last_scene_name = scene_name
                    if not prose:
                        prose = f"Fertig! Dein 3D-Modell **{scene_name}** wurde erstellt und im Viewer geladen."
                    emit("done", f"Modell '{scene_name}' bereit!")
                    return AgentChatOutcome(
                        reply=prose,
                        conversation_id=conv_id,
                        code=best_code,
                        slug=actual_slug,
                        scene_name=scene_name,
                        manifest=best_manifest,
                        report=best_report,
                        repair_attempts=repair_attempts,
                        usage=usage,
                    )

                emit("error", "Kompilierung fehlgeschlagen.")
                return AgentChatOutcome(
                    reply=(
                        prose
                        or "Antigravity hat ein Skript erstellt, aber es ließ sich nicht fehlerfrei kompilieren."
                    ),
                    conversation_id=conv_id,
                    code=current_code,
                    repair_attempts=repair_attempts,
                    compile_error=last_compile_error or "Unbekannter Kompilierungsfehler",
                    usage=usage,
                )
            finally:
                session.close()

    @staticmethod
    def _ask_with_progress(
        session: AgySession,
        prompt: str,
        emit: ProgressCallback,
    ) -> AgentTurnResult:
        received_chars = 0

        def _on_delta(chunk: str) -> None:
            nonlocal received_chars
            prev_bucket = received_chars // 400
            received_chars += len(chunk)
            if received_chars // 400 > prev_bucket or prev_bucket == 0:
                emit("generating", f"Antigravity schreibt CAD-Code ({received_chars} Zeichen)…")

        return session.ask(prompt, on_delta=_on_delta)
