"""One-link demo (Dockerfile.demo): with CREDITSENSE_UI_DIR set, the API also serves the built UI from the same origin, and
every API route still answers as before. Without it the service stays API-only."""
import importlib, os
from fastapi.testclient import TestClient


def _app(monkeypatch, ui_dir):
    if ui_dir: monkeypatch.setenv("CREDITSENSE_UI_DIR", str(ui_dir))
    else: monkeypatch.delenv("CREDITSENSE_UI_DIR", raising=False)
    import creditsense.api as api
    return importlib.reload(api).app


def test_ui_served_and_api_routes_win(monkeypatch, tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html><title>CreditSense</title>")
    c = TestClient(_app(monkeypatch, tmp_path))
    assert "CreditSense" in c.get("/").text
    assert c.get("/health").json()["model_version"] == "2.0.0"
    assert c.get("/openapi.json").status_code == 200


def test_api_only_without_ui(monkeypatch):
    c = TestClient(_app(monkeypatch, None))
    assert c.get("/").status_code == 404 and c.get("/health").status_code == 200


def test_demo_dockerfile_builds_ui_for_same_origin():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "Dockerfile.demo")).read()
    assert 'VITE_API_BASE_URL=""' in text and "CREDITSENSE_UI_DIR=/app/ui" in text and "creditsense_bundle_v2.0.0.joblib" in text
