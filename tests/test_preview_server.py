"""Phase 5 tests: Studio Preview, Project Gallery, Asset Import, and WebSocket live reload."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from intent3d import Scene, Shape
from intent3d.preview.server import create_app


class TestPreviewServer:
    """Verify REQ-UI-01/02 preview server, project gallery browsing, and multi-format import."""

    def test_empty_export_dir_serves_viewer_and_returns_404_for_missing_model(
        self,
        tmp_path: Path,
    ) -> None:
        app = create_app(export_dir=tmp_path)
        client = TestClient(app)

        res_html = client.get("/")
        assert res_html.status_code == 200
        html = res_html.text
        assert "RoomEnvironment" in html
        assert "OrbitControls" in html
        assert "GLTFLoader" in html
        assert "/api/model/latest.glb" in html
        assert "/api/model/latest.stl" in html
        assert "/api/model/latest.step" in html
        assert "/api/projects/import" in html
        assert "scale-toggle" in html
        assert "project-switcher" in html

        assert client.get("/api/model/latest.glb").status_code == 404
        assert client.get("/api/model/report.json").status_code == 404
        assert client.get("/api/models").json() == {"latest": None, "models": []}
        assert client.get("/api/projects").json() == {"latest": None, "projects": []}

    def test_compiled_model_served_and_websocket_receives_reload_event(
        self,
        tmp_path: Path,
    ) -> None:
        scene = Scene("preview_cube", auto_fillet=True, shadow_gap=0.001)
        base = scene.add("base", Shape.box(0.20, 0.20, 0.05), material="brushed_steel")
        top = scene.add("top", Shape.cylinder(0.05, 0.12), material="oak_wood")
        scene.ground(base)
        scene.dock(top.socket("bottom"), base.socket("top"))
        scene.compile(output_dir=tmp_path, notify_preview=False)

        app = create_app(export_dir=tmp_path)
        client = TestClient(app)

        glb_res = client.get("/api/model/latest.glb")
        assert glb_res.status_code == 200
        assert glb_res.content[:4] == b"glTF"

        stl_res = client.get("/api/model/latest.stl")
        assert stl_res.status_code == 200
        assert len(stl_res.content) > 500

        step_res = client.get("/api/model/latest.step")
        assert step_res.status_code == 200
        assert "ISO-10303-21;" in step_res.text

        rep_res = client.get("/api/model/report.json")
        assert rep_res.status_code == 200
        rep = rep_res.json()
        assert rep["scene_name"] == "preview_cube"
        assert rep["is_stable"] is True
        assert rep["floating_parts"] == []

        models_res = client.get("/api/models")
        assert models_res.status_code == 200
        assert models_res.json()["latest"] == "preview_cube"

        # Verify WebSocket connects and receives live reload event on POST /api/notify
        with client.websocket_connect("/ws") as ws:
            welcome = ws.receive_json()
            assert welcome["event"] == "connected"
            assert welcome["has_model"] is True

            notify_res = client.post(
                "/api/notify",
                json={"scene_name": "preview_cube", "slug": "preview_cube"},
            )
            assert notify_res.status_code == 200
            assert notify_res.json()["notified_clients"] == 1

            reload_msg = ws.receive_json()
            assert reload_msg["event"] == "reload"
            assert reload_msg["scene_name"] == "preview_cube"

    def test_multi_project_gallery_listing_and_per_project_downloads(
        self,
        tmp_path: Path,
    ) -> None:
        for name, mat in (("alpha_block", "brushed_steel"), ("beta_tower", "oak_wood")):
            sc = Scene(name, auto_fillet=False, shadow_gap=0.0)
            p = sc.add("body", Shape.box(0.18, 0.18, 0.10), material=mat)
            sc.ground(p)
            sc.compile(output_dir=tmp_path, notify_preview=False)

        app = create_app(export_dir=tmp_path)
        client = TestClient(app)

        listing = client.get("/api/projects")
        assert listing.status_code == 200
        payload = listing.json()
        assert payload["latest"] == "beta_tower"
        slugs = {p["slug"] for p in payload["projects"]}
        assert slugs == {"alpha_block", "beta_tower"}

        for slug in ("alpha_block", "beta_tower"):
            assert client.get(f"/api/projects/{slug}/model.glb").content[:4] == b"glTF"
            assert client.get(f"/api/projects/{slug}/model.stl").status_code == 200
            assert "ISO-10303-21;" in client.get(f"/api/projects/{slug}/model.step").text
            rep = client.get(f"/api/projects/{slug}/report.json").json()
            assert rep["scene_name"] == slug
            assert rep["is_stable"] is True

        # Non-existent project returns 404
        assert client.get("/api/projects/does_not_exist/model.glb").status_code == 404

    def test_import_glb_stl_step_and_python_scene(self, tmp_path: Path) -> None:
        # Build a source scene in a separate scratch folder to obtain valid GLB, STL, STEP bytes
        src_dir = tmp_path / "source_assets"
        studio_dir = tmp_path / "studio_exports"
        sc = Scene("donor_part", auto_fillet=False, shadow_gap=0.0)
        sc.ground(sc.add("block", Shape.box(0.16, 0.14, 0.08), material="ceramic_white"))
        compiled = sc.compile(output_dir=src_dir, notify_preview=False)
        assert compiled.glb_path and compiled.stl_path and compiled.step_path

        app = create_app(export_dir=studio_dir)
        client = TestClient(app)

        # 1. Import .glb (and verify WebSocket reload broadcast)
        with client.websocket_connect("/ws") as ws:
            _ = ws.receive_json()
            res_glb = client.post(
                "/api/projects/import",
                params={"filename": "custom_widget.glb"},
                content=compiled.glb_path.read_bytes(),
            )
            assert res_glb.status_code == 200
            assert res_glb.json()["project"]["slug"] == "custom_widget"
            assert res_glb.json()["project"]["has_stl"] is True
            ws_msg = ws.receive_json()
            assert ws_msg["event"] == "reload"
            assert ws_msg["slug"] == "custom_widget"

        # 2. Import .stl (auto-bakes GLB preview + report)
        res_stl = client.post(
            "/api/projects/import",
            params={"filename": "printed_bracket.stl"},
            content=compiled.stl_path.read_bytes(),
        )
        assert res_stl.status_code == 200
        assert res_stl.json()["project"]["has_glb"] is True
        assert client.get("/api/projects/printed_bracket/model.glb").content[:4] == b"glTF"

        # 3. Import .step (auto-tessellates & bakes GLB + STL + report)
        res_step = client.post(
            "/api/projects/import",
            params={"filename": "cad_housing.step"},
            content=compiled.step_path.read_bytes(),
        )
        assert res_step.status_code == 200
        proj_step = res_step.json()["project"]
        assert proj_step["has_glb"] is True
        assert proj_step["has_stl"] is True
        assert proj_step["has_step"] is True

        # 4. Import Intent3D .py scene script
        py_script = (
            b"from intent3d import Scene, Shape\n"
            b"scene = Scene('scripted_pedestal', auto_fillet=False, shadow_gap=0.0)\n"
            b"base = scene.add('base', Shape.cylinder(0.08, 0.12), material='brass')\n"
            b"scene.ground(base)\n"
        )
        res_py = client.post(
            "/api/projects/import",
            params={"filename": "scripted_pedestal.py"},
            content=py_script,
        )
        assert res_py.status_code == 200
        assert res_py.json()["project"]["slug"] == "scripted_pedestal"

        # 5. Reject unsupported file formats and invalid payloads cleanly
        bad_ext = client.post(
            "/api/projects/import",
            params={"filename": "notes.txt"},
            content=b"hello",
        )
        assert bad_ext.status_code == 400

        bad_glb = client.post(
            "/api/projects/import",
            params={"filename": "corrupt.glb"},
            content=b"not a valid glb",
        )
        assert bad_glb.status_code == 400

        # Verify all 4 imported projects appear in gallery
        gallery = client.get("/api/projects").json()["projects"]
        assert {p["slug"] for p in gallery} == {
            "custom_widget",
            "printed_bracket",
            "cad_housing",
            "scripted_pedestal",
        }


class _FakeAgySession:
    """Deterministic multi-turn mock of StreamingAgySession for unit tests."""

    def __init__(self, turns: list[str], conversation_id: str = "conv-test-001") -> None:
        self._turns = list(turns)
        self._conv_id = conversation_id
        self.prompts_received: list[str] = []
        self.closed = False

    def ask(self, prompt: str, *, on_delta: object | None = None) -> object:
        from intent3d.preview.agent_bridge import AgentTurnResult

        self.prompts_received.append(prompt)
        reply = self._turns.pop(0) if self._turns else "Done."
        if callable(on_delta):
            on_delta(reply[:60])
        return AgentTurnResult(
            response=reply,
            conversation_id=self._conv_id,
            usage={"input_tokens": 320, "output_tokens": 180, "total_tokens": 500},
            duration_seconds=0.42,
        )

    def close(self) -> None:
        self.closed = True


class TestAntigravityAgentBridge:
    """Verify Antigravity CLI Free-Quota chat bridge, auth states, auto-repair, and stream-json."""

    def test_viewer_contains_agent_chat_drawer_and_endpoints(self, tmp_path: Path) -> None:
        app = create_app(export_dir=tmp_path)
        client = TestClient(app)
        html = client.get("/").text
        assert "agent-drawer" in html
        assert "/api/agent/status" in html
        assert "/api/agent/chat" in html
        assert "/api/agent/login" in html
        assert "/api/agent/install" in html

    def test_status_login_and_install_lifecycle(self, tmp_path: Path) -> None:
        from intent3d.preview.agent_bridge import AgentBridge

        state = {"installed": False, "logged_in": False, "login_started": False}

        def fake_finder() -> str | None:
            return "/fake/bin/agy" if state["installed"] else None

        def fake_status(_path: str) -> tuple[bool, str]:
            return (
                (True, "Signed in as free@example.com")
                if state["logged_in"]
                else (False, "Not logged in")
            )

        def fake_installer() -> tuple[bool, str]:
            state["installed"] = True
            return True, "Installed agy v1.6.0"

        def fake_login(_path: str) -> None:
            state["login_started"] = True

        bridge = AgentBridge(
            tmp_path,
            agy_finder=fake_finder,
            status_checker=fake_status,
            version_checker=lambda _: "agy 1.6.0",
            installer=fake_installer,
            login_launcher=fake_login,
        )
        client = TestClient(create_app(export_dir=tmp_path, agent_bridge=bridge))

        # 1. Not installed yet
        s0 = client.get("/api/agent/status").json()
        assert s0["installed"] is False
        assert s0["ready"] is False
        assert client.post("/api/agent/chat", json={"message": "Bau eine Lampe"}).status_code == 400

        # 2. One-click install
        inst = client.post("/api/agent/install")
        assert inst.status_code == 200
        assert inst.json()["agent"]["installed"] is True
        assert inst.json()["agent"]["logged_in"] is False

        # 3. Attempting chat before Google login returns 401 auth_required
        unauth = client.post("/api/agent/chat", json={"message": "Bau eine Lampe"})
        assert unauth.status_code == 401
        assert unauth.json()["detail"]["code"] == "auth_required"

        # 4. Trigger browser Google OAuth login
        login_res = client.post("/api/agent/login")
        assert login_res.status_code == 200
        assert login_res.json()["status"] == "login_started"
        assert state["login_started"] is True

        # 5. Once Google OAuth completes, status turns ready!
        state["logged_in"] = True
        s_ready = client.get("/api/agent/status").json()
        assert s_ready["ready"] is True
        assert s_ready["version"] == "agy 1.6.0"

    def test_chat_generates_compiles_broadcasts_and_continues_conversation(
        self,
        tmp_path: Path,
    ) -> None:
        from intent3d.preview.agent_bridge import AgentBridge

        lamp_reply = (
            "Ich habe eine skandinavische Tischlampe aus Eiche und Messing konstruiert.\n\n"
            "```python\n"
            "from intent3d import C, Scene, Shape\n\n"
            "def build_scene() -> Scene:\n"
            "    scene = Scene(name='scandi_lamp', auto_fillet=False, shadow_gap=0.0)\n"
            "    base = scene.add('base', Shape.cylinder(0.08, 0.025), material='oak_wood')\n"
            "    stem = scene.add('stem', Shape.cylinder(0.012, 0.24), material='brass')\n"
            "    shade = scene.add(\n"
            "        'shade', Shape.cone(0.09, 0.03, 0.11), material='ceramic_white'\n"
            "    )\n"
            "    scene.ground(base)\n"
            "    scene.stack(base, stem, shade)\n"
            "    return scene\n"
            "```\n"
        )
        followup_reply = (
            "Du kannst zwischen 33 Materialien wählen, z. B. `oak_wood`, `brass` und `sage_enamel`."
        )

        sessions_created: list[tuple[str | None, _FakeAgySession]] = []
        turn_batches = [[lamp_reply], [followup_reply]]

        def factory(_path: str, conv_id: str | None, _model: str | None) -> _FakeAgySession:
            sess = _FakeAgySession(turn_batches.pop(0), conversation_id="conv-scandi-42")
            sessions_created.append((conv_id, sess))
            return sess

        bridge = AgentBridge(
            tmp_path,
            agy_finder=lambda: "/fake/bin/agy",
            status_checker=lambda _: (True, "ok"),
            version_checker=lambda _: "agy 1.6.0",
            session_factory=factory,
        )
        client = TestClient(create_app(export_dir=tmp_path, agent_bridge=bridge))

        with client.websocket_connect("/ws") as ws:
            _ = ws.receive_json()  # connected
            res = client.post(
                "/api/agent/chat",
                json={"message": "Bau eine skandinavische Tischlampe"},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["conversation_id"] == "conv-scandi-42"
            assert data["repair_attempts"] == 0
            assert data["project"]["slug"] == "scandi_lamp"
            assert data["project"]["has_glb"] is True
            assert data["project"]["has_stl"] is True
            assert data["project"]["has_step"] is True
            assert data["report"]["is_stable"] is True
            assert (tmp_path / "scandi_lamp.py").is_file()
            assert "```python" not in data["reply"]

            # Drain any agent_progress events until reload arrives
            received_events: list[dict[str, object]] = []
            for _ in range(10):
                ev = ws.receive_json()
                received_events.append(ev)
                if ev.get("event") == "reload":
                    break
            assert any(
                e.get("event") == "reload" and e.get("slug") == "scandi_lamp"
                for e in received_events
            )

        # Follow-up conversational turn resumes conversation_id
        res2 = client.post(
            "/api/agent/chat",
            json={"message": "Welche Materialien gibt es?"},
        )
        assert res2.status_code == 200
        assert res2.json()["project"] is None
        assert "sage_enamel" in res2.json()["reply"]
        assert sessions_created[0][0] is None
        assert sessions_created[1][0] == "conv-scandi-42"
        assert all(s.closed for _, s in sessions_created)

        # Reset clears conversation context
        reset = client.post("/api/agent/reset")
        assert reset.status_code == 200
        assert bridge.conversation_id is None
        assert bridge.last_script is None

    def test_auto_repair_fixes_compile_and_physics_errors(self, tmp_path: Path) -> None:
        from intent3d.preview.agent_bridge import AgentBridge

        # Turn 1: floating part (not docked!) -> Turn 2: properly stacked & stable!
        floating_script = (
            "Erster Entwurf:\n```python\n"
            "from intent3d import Scene, Shape\n"
            "scene = Scene('repair_tower', auto_fillet=False, shadow_gap=0.0)\n"
            "base = scene.add('base', Shape.box(0.20, 0.20, 0.05), material='brushed_steel')\n"
            "orb = scene.add('orb', Shape.sphere(0.04).translate(0, 0, 0.35), material='brass')\n"
            "scene.ground(base)\n"
            "```\n"
        )
        fixed_script = (
            "Korrigiert — die Kugel sitzt jetzt sauber auf dem Sockel:\n```python\n"
            "from intent3d import Scene, Shape\n"
            "scene = Scene('repair_tower', auto_fillet=False, shadow_gap=0.0)\n"
            "base = scene.add('base', Shape.box(0.20, 0.20, 0.05), material='brushed_steel')\n"
            "orb = scene.add('orb', Shape.sphere(0.04), material='brass')\n"
            "scene.ground(base)\n"
            "scene.dock(orb.socket('bottom'), base.socket('top'))\n"
            "```\n"
        )

        fake_sess = _FakeAgySession([floating_script, fixed_script], conversation_id="conv-fix-1")
        bridge = AgentBridge(
            tmp_path,
            agy_finder=lambda: "/fake/bin/agy",
            status_checker=lambda _: (True, "ok"),
            session_factory=lambda _p, _c, _m: fake_sess,
            max_repairs=2,
        )
        client = TestClient(create_app(export_dir=tmp_path, agent_bridge=bridge))

        res = client.post("/api/agent/chat", json={"message": "Bau eine Kugel auf einem Sockel"})
        assert res.status_code == 200
        data = res.json()
        assert data["repair_attempts"] == 1
        assert data["report"]["is_stable"] is True
        assert data["report"]["floating_parts"] == []
        assert len(fake_sess.prompts_received) == 2
        assert "orb" in fake_sess.prompts_received[1]

    def test_streaming_agy_session_ndjson_protocol(self, tmp_path: Path) -> None:
        import sys

        from intent3d.preview.agent_bridge import StreamingAgySession

        # Tiny mock `agy` executable script implementing official stream-json NDJSON protocol
        mock_agy = tmp_path / "mock_agy.py"
        mock_agy.write_text(
            "\n".join(
                [
                    "import json, sys",
                    "def emit(o): print(json.dumps(o), flush=True)",
                    "emit({'event': 'init', 'conversation_id': 'ndjson-99'})",
                    "for line in sys.stdin:",
                    "    text = json.loads(line)['message']['content']",
                    "    step = {'step_type': 'agent_response', 'text_delta': 'Chunk:'}",
                    "    emit({'event': 'step_update', 'step_update': step})",
                    "    res = {'conversation_id': 'ndjson-99', 'status': 'SUCCESS',",
                    "           'response': 'Echo:' + text, 'usage': {'total_tokens': 42}}",
                    "    emit({'event': 'result', 'result': res})",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        wrapper = tmp_path / "agy_shim.sh"
        wrapper.write_text(
            f"#!/usr/bin/env bash\nexec '{sys.executable}' '{mock_agy}' \"$@\"\n", encoding="utf-8"
        )
        wrapper.chmod(0o755)

        deltas: list[str] = []
        sess = StreamingAgySession(str(wrapper), timeout_s=15.0)
        try:
            r1 = sess.ask("Hallo 1", on_delta=deltas.append)
            r2 = sess.ask("Hallo 2", on_delta=deltas.append)
        finally:
            sess.close()

        assert r1.conversation_id == "ndjson-99"
        assert r1.response == "Echo:Hallo 1"
        assert r2.response == "Echo:Hallo 2"
        assert r1.usage["total_tokens"] == 42
        assert len(deltas) == 2


def test_agent_account_email_and_session_usage(tmp_path: Path) -> None:
    from intent3d.preview.agent_bridge import AgentBridge, extract_email

    assert extract_email("Signed in as jane.doe@gmail.com (Free)") == "jane.doe@gmail.com"
    assert extract_email("Angemeldet") is None

    bridge = AgentBridge(
        tmp_path,
        agy_finder=lambda: "/fake/agy",
        status_checker=lambda _p: (True, "Logged in as jane.doe@gmail.com"),
        version_checker=lambda _p: "agy 1.0",
    )
    st = bridge.check_status()
    assert st["account_email"] == "jane.doe@gmail.com"
    assert st["session_usage"]["requests"] == 0
    bridge._record_usage({"total_tokens": 500, "input_tokens": 320, "output_tokens": 180})
    bridge._record_usage({"total_tokens": 100})
    usage = bridge.check_status()["session_usage"]
    assert usage["total_tokens"] == 600
    assert usage["requests"] == 2
    assert bridge.check_status()["quota_remaining"] is None
