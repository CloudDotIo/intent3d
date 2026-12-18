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
