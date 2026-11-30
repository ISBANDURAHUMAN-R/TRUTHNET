import io
import os
import tempfile
import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.main import app


def test_api_health_capabilities_ui_and_demo(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(settings, "reports_root", tmp)
        client = TestClient(app)

        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "TRUTHNET" in r_home.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_caps = client.get("/api/system/capabilities")
        assert r_caps.status_code == 200
        assert "implemented_phases" in r_caps.json()

        r_empty = client.post("/api/analyze/multimodal")
        assert r_empty.status_code == 400

        r_demo = client.post("/api/analyze/demo")
        assert r_demo.status_code == 200
        demo_data = r_demo.json()
        assert demo_data["modality_availability"]["image"] == "available"
        assert demo_data["modality_availability"]["audio"] == "available"
        assert "report_sha256" in demo_data["integrity"]

        run_id = demo_data["web_run"]["run_id"]
        r_list = client.get("/api/reports")
        assert r_list.status_code == 200
        assert any(item["run_id"] == run_id for item in r_list.json()["reports"])

        # Upload a synthetic PNG directly
        ok, buf = cv2.imencode(".png", np.full((64, 64, 3), 120, dtype=np.uint8))
        assert ok
        r_up = client.post(
            "/api/analyze/multimodal",
            files={"image": ("test_face.png", io.BytesIO(buf.tobytes()), "image/png")},
        )
        assert r_up.status_code == 200
        assert r_up.json()["modality_availability"]["image"] == "available"
