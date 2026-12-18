"""Minimalist FastAPI + WebSocket Zero-UI Studio Preview server with project gallery & import."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from intent3d.preview.agent_bridge import AgentBridge, AgentBridgeError
from intent3d.preview.importer import ImportAssetError, import_asset_bytes

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_VIEWER_HTML = _STATIC_DIR / "viewer.html"
_NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
}


def _resolve_viewer_html() -> Path:
    """Resolve viewer.html both in normal Python installs and PyInstaller bundles."""
    if _VIEWER_HTML.is_file():
        return _VIEWER_HTML
    meipass = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, str) and meipass:
        bundled = Path(meipass) / "intent3d" / "preview" / "static" / "viewer.html"
        if bundled.is_file():
            return bundled
    return _VIEWER_HTML


class ConnectionManager:
    """Tracks active WebSocket studio clients and broadcasts build reload events."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket) -> None:
        """Accept and register a new studio viewer WebSocket connection."""
        await websocket.accept()
        self._connections.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        """Remove a closed WebSocket connection."""
        self._connections.discard(websocket)

    @property
    def client_count(self) -> int:
        """Return the number of active WebSocket clients."""
        return len(self._connections)

    async def broadcast(self, message: dict[str, Any]) -> int:
        """Send a JSON event to all connected clients, pruning dead sockets."""
        dead: list[WebSocket] = []
        sent = 0
        for ws in list(self._connections):
            try:
                await ws.send_json(message)
                sent += 1
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._connections.discard(ws)
        return sent


def _validate_slug(slug: str) -> str:
    """Ensure slug is a safe single path segment without traversal characters."""
    cleaned = Path(slug).name
    if not cleaned or cleaned != slug or "/" in slug or "\\" in slug or ".." in slug:
        raise HTTPException(status_code=400, detail=f"Invalid project identifier '{slug}'.")
    return cleaned


def _resolve_latest_manifest(export_dir: Path) -> dict[str, Any] | None:
    """Read latest.json or infer the newest compiled asset bundle in export_dir."""
    if not export_dir.exists():
        return None

    manifest_path = export_dir / "latest.json"
    if manifest_path.is_file():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", manifest_path, exc)

    glb_files = sorted(
        export_dir.glob("*.glb"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not glb_files:
        return None
    newest = glb_files[0]
    slug = newest.stem
    return {
        "scene_name": slug,
        "slug": slug,
        "timestamp": datetime.fromtimestamp(newest.stat().st_mtime, tz=UTC).isoformat(),
        "glb": newest.name,
        "stl": f"{slug}.stl" if (export_dir / f"{slug}.stl").is_file() else None,
        "step": f"{slug}.step" if (export_dir / f"{slug}.step").is_file() else None,
        "report": (
            f"{slug}_report.json" if (export_dir / f"{slug}_report.json").is_file() else None
        ),
    }


def _resolve_asset_file(export_dir: Path, kind: str) -> Path:
    """Resolve the path for latest glb/stl/step/report asset or raise HTTP 404."""
    manifest = _resolve_latest_manifest(export_dir)
    if manifest is None:
        raise HTTPException(
            status_code=404,
            detail="No compiled Intent3D model found yet. Run a scene.compile() build first.",
        )
    filename = manifest.get(kind)
    if not isinstance(filename, str) or not filename:
        raise HTTPException(status_code=404, detail=f"Latest model has no '{kind}' export.")
    safe_path = (export_dir / Path(filename).name).resolve()
    if not safe_path.is_file() or safe_path.parent != export_dir.resolve():
        raise HTTPException(status_code=404, detail=f"Asset file '{filename}' not found on disk.")
    return safe_path


def _resolve_project_file(export_dir: Path, slug: str, kind: str) -> Path:
    """Resolve a specific project's glb/stl/step/report file safely or raise HTTP 404."""
    safe_slug = _validate_slug(slug)
    suffix_map = {
        "glb": f"{safe_slug}.glb",
        "stl": f"{safe_slug}.stl",
        "step": f"{safe_slug}.step",
        "report": f"{safe_slug}_report.json",
    }
    if kind not in suffix_map:
        raise HTTPException(status_code=400, detail=f"Unknown asset kind '{kind}'.")
    target = (export_dir / suffix_map[kind]).resolve()
    if not export_dir.exists() or target.parent != export_dir.resolve() or not target.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Project '{safe_slug}' has no '{kind}' file.",
        )
    return target


def _describe_project(export_dir: Path, glb_path: Path) -> dict[str, Any]:
    """Build a lightweight gallery metadata card for one compiled/imported project."""
    slug = glb_path.stem
    stl_path = export_dir / f"{slug}.stl"
    step_path = export_dir / f"{slug}.step"
    report_path = export_dir / f"{slug}_report.json"

    scene_name = slug
    is_stable: bool | None = None
    overall_bbox_m: dict[str, float] | None = None
    total_mass_kg: float | None = None
    part_count = 0
    floating_count = 0
    collision_count = 0
    source = "compiled"

    if report_path.is_file():
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(rep, dict):
                scene_name = str(rep.get("scene_name") or slug)
                is_stable = bool(rep.get("is_stable", True))
                bb = rep.get("overall_bbox_m")
                if isinstance(bb, dict):
                    overall_bbox_m = bb
                mass = rep.get("total_mass_kg")
                if isinstance(mass, (int, float)):
                    total_mass_kg = float(mass)
                parts = rep.get("part_summaries")
                if isinstance(parts, dict):
                    part_count = len(parts)
                floating = rep.get("floating_parts")
                if isinstance(floating, list):
                    floating_count = len(floating)
                collisions = rep.get("unintended_collisions")
                if isinstance(collisions, list):
                    collision_count = len(collisions)
                if isinstance(rep.get("source"), str):
                    source = rep["source"]
        except Exception as exc:
            logger.warning("Could not parse report %s: %s", report_path, exc)

    stat = glb_path.stat()
    return {
        "slug": slug,
        "scene_name": scene_name,
        "timestamp": datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
        "size_kb": round(stat.st_size / 1024.0, 1),
        "has_glb": True,
        "has_stl": stl_path.is_file(),
        "has_step": step_path.is_file(),
        "has_report": report_path.is_file(),
        "is_stable": is_stable,
        "overall_bbox_m": overall_bbox_m,
        "total_mass_kg": total_mass_kg,
        "part_count": part_count,
        "floating_count": floating_count,
        "collision_count": collision_count,
        "source": source,
    }


def _list_projects(export_dir: Path) -> list[dict[str, Any]]:
    """Return all available Studio projects sorted newest-first."""
    if not export_dir.exists():
        return []
    glbs = sorted(export_dir.glob("*.glb"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [_describe_project(export_dir, p) for p in glbs]


def create_app(
    export_dir: Path | str | None = None,
    *,
    agent_bridge: AgentBridge | None = None,
) -> FastAPI:
    """Create the FastAPI application serving Studio Preview, Gallery, and Antigravity Chat."""
    resolved_dir = Path(
        export_dir if export_dir is not None else os.environ.get("INTENT3D_EXPORT_DIR", "exports")
    )
    manager = ConnectionManager()
    bridge = agent_bridge if agent_bridge is not None else AgentBridge(resolved_dir)

    studio = FastAPI(
        title="Intent3D Studio Preview",
        description=(
            "Distraction-free studio viewer, project gallery, import/export, "
            "and Antigravity Agent Chat."
        ),
        version="0.3.0",
    )
    studio.state.export_dir = resolved_dir
    studio.state.ws_manager = manager
    studio.state.agent_bridge = bridge

    @studio.get("/", response_class=HTMLResponse)
    async def serve_viewer() -> HTMLResponse:
        """Serve the single-file Three.js Studio Preview & Project Gallery."""
        viewer_path = _resolve_viewer_html()
        if not viewer_path.is_file():
            raise HTTPException(status_code=500, detail="viewer.html not found in package.")
        return HTMLResponse(
            content=viewer_path.read_text(encoding="utf-8"),
            headers=_NO_CACHE_HEADERS,
        )

    # ------------------------------------------------------------------
    # Latest-model endpoints (REQ-UI-01, preserved for full compatibility)
    # ------------------------------------------------------------------

    @studio.get("/api/model/latest.glb")
    async def get_latest_glb(download: bool = Query(default=False)) -> FileResponse:
        """Serve the newest compiled GLB model."""
        path = _resolve_asset_file(resolved_dir, "glb")
        return FileResponse(
            path=path,
            media_type="model/gltf-binary",
            filename=path.name if download else None,
            headers=_NO_CACHE_HEADERS,
        )

    @studio.get("/api/model/latest.stl")
    async def get_latest_stl(download: bool = Query(default=True)) -> FileResponse:
        """Serve the newest compiled watertight STL mesh."""
        path = _resolve_asset_file(resolved_dir, "stl")
        return FileResponse(
            path=path,
            media_type="model/stl",
            filename=path.name if download else None,
            headers=_NO_CACHE_HEADERS,
        )

    @studio.get("/api/model/latest.step")
    async def get_latest_step(download: bool = Query(default=True)) -> FileResponse:
        """Serve the newest compiled B-Rep STEP CAD assembly."""
        path = _resolve_asset_file(resolved_dir, "step")
        return FileResponse(
            path=path,
            media_type="application/step",
            filename=path.name if download else None,
            headers=_NO_CACHE_HEADERS,
        )

    @studio.get("/api/model/report.json")
    async def get_latest_report() -> JSONResponse:
        """Serve the newest compilation and physics diagnostic report JSON."""
        path = _resolve_asset_file(resolved_dir, "report")
        data = json.loads(path.read_text(encoding="utf-8"))
        manifest = _resolve_latest_manifest(resolved_dir)
        if manifest and "timestamp" in manifest:
            data["compiled_at"] = manifest["timestamp"]
        return JSONResponse(content=data, headers=_NO_CACHE_HEADERS)

    @studio.get("/api/models")
    async def list_compiled_models() -> JSONResponse:
        """List all compiled GLB builds currently present in the export directory."""
        if not resolved_dir.exists():
            return JSONResponse(content={"latest": None, "models": []}, headers=_NO_CACHE_HEADERS)
        manifest = _resolve_latest_manifest(resolved_dir)
        models = sorted(p.stem for p in resolved_dir.glob("*.glb"))
        return JSONResponse(
            content={
                "latest": manifest.get("slug") if manifest else None,
                "models": models,
            },
            headers=_NO_CACHE_HEADERS,
        )

    # ------------------------------------------------------------------
    # Multi-project browsing, per-project export, and asset import APIs
    # ------------------------------------------------------------------

    @studio.get("/api/projects")
    async def list_projects() -> JSONResponse:
        """Return rich metadata for all compiled and imported projects in export_dir."""
        manifest = _resolve_latest_manifest(resolved_dir)
        projects = _list_projects(resolved_dir)
        return JSONResponse(
            content={
                "latest": manifest.get("slug") if manifest else None,
                "projects": projects,
            },
            headers=_NO_CACHE_HEADERS,
        )

    @studio.get("/api/projects/{slug}/model.glb")
    async def get_project_glb(slug: str, download: bool = Query(default=False)) -> FileResponse:
        """Serve a specific project's GLB model."""
        path = _resolve_project_file(resolved_dir, slug, "glb")
        return FileResponse(
            path=path,
            media_type="model/gltf-binary",
            filename=path.name if download else None,
            headers=_NO_CACHE_HEADERS,
        )

    @studio.get("/api/projects/{slug}/model.stl")
    async def get_project_stl(slug: str, download: bool = Query(default=True)) -> FileResponse:
        """Serve a specific project's watertight STL mesh."""
        path = _resolve_project_file(resolved_dir, slug, "stl")
        return FileResponse(
            path=path,
            media_type="model/stl",
            filename=path.name if download else None,
            headers=_NO_CACHE_HEADERS,
        )

    @studio.get("/api/projects/{slug}/model.step")
    async def get_project_step(slug: str, download: bool = Query(default=True)) -> FileResponse:
        """Serve a specific project's B-Rep STEP CAD assembly."""
        path = _resolve_project_file(resolved_dir, slug, "step")
        return FileResponse(
            path=path,
            media_type="application/step",
            filename=path.name if download else None,
            headers=_NO_CACHE_HEADERS,
        )

    @studio.get("/api/projects/{slug}/report.json")
    async def get_project_report(slug: str) -> JSONResponse:
        """Serve a specific project's compilation/physics diagnostic report JSON."""
        path = _resolve_project_file(resolved_dir, slug, "report")
        data = json.loads(path.read_text(encoding="utf-8"))
        glb_path = resolved_dir / f"{_validate_slug(slug)}.glb"
        if glb_path.is_file():
            data["compiled_at"] = datetime.fromtimestamp(
                glb_path.stat().st_mtime,
                tz=UTC,
            ).isoformat()
        return JSONResponse(content=data, headers=_NO_CACHE_HEADERS)

    @studio.post("/api/projects/import")
    async def import_project(
        request: Request,
        filename: str = Query(..., min_length=1, description="Original filename with extension"),
    ) -> JSONResponse:
        """Import a .glb, .stl, .step/.stp, or Intent3D .py scene script into Studio."""
        raw_bytes = await request.body()
        try:
            manifest = import_asset_bytes(resolved_dir, filename, raw_bytes)
        except ImportAssetError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected error importing '%s'", filename)
            raise HTTPException(status_code=500, detail=f"Import failed: {exc}") from exc

        slug = str(manifest["slug"])
        event: dict[str, Any] = {
            "event": "reload",
            "scene_name": manifest.get("scene_name", slug),
            "slug": slug,
            "timestamp": manifest.get("timestamp", datetime.now(UTC).isoformat()),
            "source": manifest.get("source", "imported"),
        }
        await manager.broadcast(event)
        project_info = _describe_project(resolved_dir, resolved_dir / f"{slug}.glb")
        return JSONResponse(
            content={"status": "ok", "project": project_info, "manifest": manifest},
            headers=_NO_CACHE_HEADERS,
        )

    # ------------------------------------------------------------------
    # Antigravity Agent Chat (Free personal Google Account via `agy` CLI)
    # ------------------------------------------------------------------

    @studio.get("/api/agent/status")
    async def agent_status() -> JSONResponse:
        """Report Antigravity CLI installation & Google Account login status."""
        status_info = await asyncio.to_thread(bridge.check_status)
        return JSONResponse(content=status_info, headers=_NO_CACHE_HEADERS)

    @studio.post("/api/agent/login")
    async def agent_login() -> JSONResponse:
        """Trigger the official `agy login` browser OAuth flow for Free Google Account quota."""
        try:
            payload = await asyncio.to_thread(bridge.trigger_login)
        except AgentBridgeError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"message": str(exc), "code": exc.code},
            ) from exc
        return JSONResponse(content=payload, headers=_NO_CACHE_HEADERS)

    @studio.post("/api/agent/install")
    async def agent_install() -> JSONResponse:
        """Install the official Antigravity CLI (`agy`) when explicitly triggered by the user."""
        try:
            payload = await asyncio.to_thread(bridge.install_cli)
        except AgentBridgeError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"message": str(exc), "code": exc.code},
            ) from exc
        return JSONResponse(content=payload, headers=_NO_CACHE_HEADERS)

    @studio.post("/api/agent/reset")
    async def agent_reset() -> JSONResponse:
        """Start a fresh Antigravity chat conversation thread."""
        payload = bridge.reset_session()
        return JSONResponse(content=payload, headers=_NO_CACHE_HEADERS)

    @studio.post("/api/agent/chat")
    async def agent_chat(payload: dict[str, Any]) -> JSONResponse:
        """Send an asset request to Antigravity, compile 3D CAD, auto-repair, and broadcast live."""
        raw_message = payload.get("message")
        if not isinstance(raw_message, str) or not raw_message.strip():
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "Bitte gib eine Beschreibung für dein 3D-Modell ein.",
                    "code": "empty_message",
                },
            )
        active_slug = payload.get("active_project_slug")
        active_slug_str = str(active_slug) if isinstance(active_slug, str) and active_slug else None
        model = payload.get("model")
        model_str = str(model).strip() if isinstance(model, str) and model.strip() else None

        loop = asyncio.get_running_loop()

        def _push_progress(phase: str, detail: str) -> None:
            asyncio.run_coroutine_threadsafe(
                manager.broadcast(
                    {
                        "event": "agent_progress",
                        "phase": phase,
                        "detail": detail,
                        "timestamp": datetime.now(UTC).isoformat(),
                    }
                ),
                loop,
            )

        try:
            outcome = await asyncio.to_thread(
                bridge.chat,
                raw_message,
                active_project_slug=active_slug_str,
                model=model_str,
                on_progress=_push_progress,
            )
        except AgentBridgeError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"message": str(exc), "code": exc.code},
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error during /api/agent/chat")
            raise HTTPException(
                status_code=500,
                detail={
                    "message": f"Unerwarteter Fehler im Agent-Chat: {exc}",
                    "code": "internal_error",
                },
            ) from exc

        project_info: dict[str, Any] | None = None
        if outcome.slug and (resolved_dir / f"{outcome.slug}.glb").is_file():
            project_info = _describe_project(resolved_dir, resolved_dir / f"{outcome.slug}.glb")
            reload_event: dict[str, Any] = {
                "event": "reload",
                "scene_name": outcome.scene_name or outcome.slug,
                "slug": outcome.slug,
                "timestamp": (
                    outcome.manifest.get("timestamp")
                    if isinstance(outcome.manifest, dict)
                    else None
                )
                or datetime.now(UTC).isoformat(),
                "source": "antigravity_agent",
            }
            await manager.broadcast(reload_event)

        return JSONResponse(
            content={
                "status": "ok",
                "conversation_id": outcome.conversation_id,
                "reply": outcome.reply,
                "code": outcome.code,
                "project": project_info,
                "report": outcome.report,
                "repair_attempts": outcome.repair_attempts,
                "compile_error": outcome.compile_error,
                "usage": outcome.usage,
            },
            headers=_NO_CACHE_HEADERS,
        )

    # ------------------------------------------------------------------
    # Live-reload notification & WebSocket channel
    # ------------------------------------------------------------------

    @studio.post("/api/notify")
    async def notify_build(payload: dict[str, Any] | None = None) -> JSONResponse:
        """Broadcast a live reload event to all connected studio viewers."""
        manifest = _resolve_latest_manifest(resolved_dir) or {}
        event: dict[str, Any] = {
            "event": "reload",
            "scene_name": (payload or {}).get("scene_name") or manifest.get("scene_name", "model"),
            "slug": (payload or {}).get("slug") or manifest.get("slug", "model"),
            "timestamp": (payload or {}).get("timestamp") or datetime.now(UTC).isoformat(),
        }
        notified = await manager.broadcast(event)
        return JSONResponse(content={"status": "ok", "notified_clients": notified, "event": event})

    @studio.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        """Maintain live-reload WebSocket channel for connected viewers."""
        await manager.connect(websocket)
        try:
            manifest = _resolve_latest_manifest(resolved_dir)
            await websocket.send_json(
                {
                    "event": "connected",
                    "has_model": manifest is not None,
                    "scene_name": manifest.get("scene_name") if manifest else None,
                    "slug": manifest.get("slug") if manifest else None,
                    "timestamp": manifest.get("timestamp") if manifest else None,
                }
            )
            while True:
                msg = await websocket.receive_text()
                if msg.strip().lower() == "ping":
                    await websocket.send_json({"event": "pong"})
        except WebSocketDisconnect:
            manager.disconnect(websocket)
        except Exception:
            manager.disconnect(websocket)

    return studio


app = create_app()
