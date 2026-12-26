"""Deployment, readiness, CORS, security, rate-limit, and Vercel build tests."""

import json
import os
import subprocess
from pathlib import Path
from unittest import mock

import pytest

APP_DIR = Path(__file__).resolve().parents[1]
VERCEL_ORIGIN = "https://derma-ai-skin-cancer-classification.vercel.app"


def test_env_configuration_and_thresholds_preserved():
    import config

    assert config.CONVNEXT_THRESHOLD == 0.525
    assert config.MOBILENET_THRESHOLD == 0.22
    assert VERCEL_ORIGIN in config.DEFAULT_CORS_ORIGINS
    assert "*" not in config.DEFAULT_CORS_ORIGINS


def test_health_and_ready_endpoints_when_ready():
    import app as app_mod

    client = app_mod.app.test_client()
    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.get_json()
    assert h["status"] == "ok"
    assert h["active_model"] == app_mod.active_model
    assert "model_status" in h
    assert "domain_reference_ready" in h

    r_ready = client.get("/ready")
    body = r_ready.get_json()
    assert r_ready.status_code in (200, 503)
    assert body["ready"] is (r_ready.status_code == 200)
    assert "model_status" in body
    assert "domain_reference_ready" in body
    # Ensure no absolute server paths leak publicly
    assert "C:\\" not in json.dumps(body)
    assert "/app/" not in json.dumps(body)


def test_ready_reports_missing_checkpoint_without_leaking_paths(monkeypatch):
    import app as app_mod
    import config

    monkeypatch.setattr(app_mod, "model_pt", None)
    monkeypatch.setattr(app_mod, "model_load_status", "missing_checkpoint")
    monkeypatch.setattr(app_mod, "model_load_error", "Configured model checkpoint is missing on the server.")
    monkeypatch.setattr(config, "CONVNEXT_CKPT", "/nonexistent/primary.pt")
    monkeypatch.setattr(config, "CONVNEXT_BEST", "/nonexistent/fallback.pt")

    client = app_mod.app.test_client()
    with mock.patch("inference.is_model_loaded", return_value=False):
        resp = client.get("/ready")
    assert resp.status_code == 503
    body = resp.get_json()
    assert body["ready"] is False
    assert body["model_status"] == "missing_checkpoint"
    assert "/nonexistent" not in json.dumps(body)


def test_ready_reports_initialization_failure(monkeypatch):
    import app as app_mod

    monkeypatch.setattr(app_mod, "model_pt", None)
    monkeypatch.setattr(app_mod, "model_load_status", "failed")
    monkeypatch.setattr(app_mod, "model_load_error", "Model initialization failed on the server.")

    client = app_mod.app.test_client()
    with mock.patch("inference.is_model_loaded", return_value=False):
        resp = client.get("/ready")
    assert resp.status_code == 503
    body = resp.get_json()
    assert body["ready"] is False
    assert body["model_status"] in ("failed", "missing_checkpoint")


def test_ready_reports_domain_unavailable(monkeypatch):
    import app as app_mod
    import config
    import domain

    monkeypatch.setattr(app_mod, "model_pt", object())
    monkeypatch.setattr(config, "DOMAIN_GATE_ENABLED", True)
    monkeypatch.setattr(domain, "is_available", lambda: False)

    client = app_mod.app.test_client()
    with mock.patch("inference.is_model_loaded", return_value=True):
        resp = client.get("/ready")
    assert resp.status_code == 503
    body = resp.get_json()
    assert body["ready"] is False
    assert body["model_status"] == "domain_unavailable"
    assert body["domain_reference_ready"] is False


def test_cors_preflight_allows_vercel_and_blocks_rogue_origin():
    import app as app_mod

    client = app_mod.app.test_client()
    ok = client.options(
        "/predict",
        headers={
            "Origin": VERCEL_ORIGIN,
            "Access-Control-Request-Method": "POST",
        },
    )
    assert ok.headers.get("Access-Control-Allow-Origin") == VERCEL_ORIGIN
    assert ok.headers.get("X-Content-Type-Options") == "nosniff"
    assert ok.headers.get("X-Frame-Options") == "DENY"
    assert ok.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"

    bad = client.options(
        "/predict",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert bad.headers.get("Access-Control-Allow-Origin") is None


def test_rate_limiter_blocks_excess_requests(monkeypatch):
    import app as app_mod
    import config

    app_mod._rate_hits.clear()
    monkeypatch.setattr(config, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(config, "RATE_LIMIT_PREDICT_PER_MIN", 2)
    monkeypatch.setitem(app_mod.app.config, "TESTING", False)

    client = app_mod.app.test_client()
    # First 2 requests pass rate check (fail with 400 missing file, not 429)
    assert client.post("/predict").status_code != 429
    assert client.post("/predict").status_code != 429
    # 3rd request hits rate limit
    r3 = client.post("/predict")
    assert r3.status_code == 429
    assert r3.get_json()["success"] is False
    app_mod._rate_hits.clear()


def test_vercel_build_injects_api_url_and_strips_jinja():
    test_url = "https://dermai-backend-example-as1.a.run.app"
    env = os.environ.copy()
    env["DERMAAI_API_BASE_URL"] = test_url
    completed = subprocess.run(
        ["node", "scripts/build_vercel_frontend.mjs"],
        cwd=str(APP_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert "Zero leftover Jinja syntax" in completed.stdout

    dist = APP_DIR / "vercel-dist"
    api_cfg = (dist / "api-config.js").read_text(encoding="utf-8")
    index_html = (dist / "index.html").read_text(encoding="utf-8")
    assert test_url in api_cfg
    assert "{{" not in index_html and "{%" not in index_html
    assert 'src="api-config.js"' in index_html
    assert 'id="retryHealthBtn"' in index_html
    assert "Cloudflare Tunnel" not in index_html
    assert "laptop-hosted Flask backend" not in index_html


def test_frontend_js_handles_cold_start_retry_and_states():
    js = (APP_DIR / "static" / "js" / "app.js").read_text(encoding="utf-8")
    for required in [
        "Checking backend…",
        "Waking up backend…",
        "Model initializing…",
        "Model ready",
        "Backend temporarily unavailable",
        "Request timed out",
        "Analysis failed",
        "apiUrl('/ready')",
        "apiUrl('/health')",
        "apiUrl('/predict')",
        "isAnalyzing",
        "PREDICT_TIMEOUT_MS",
        "retryHealthBtn",
    ]:
        assert required in js, f"Missing frontend state/guard: {required}"


def test_docker_and_cloudrun_artifacts_present():
    dockerfile = (APP_DIR / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (APP_DIR / ".dockerignore").read_text(encoding="utf-8")
    reqs = (APP_DIR / "requirements-cloudrun.txt").read_text(encoding="utf-8")

    assert "scripts/download_model.py" in dockerfile
    assert "gunicorn app:app" in dockerfile
    assert "--workers 1" in dockerfile
    assert "PORT:-8080" in dockerfile
    assert "USER appuser" in dockerfile
    assert "!results/convnext_tiny/domain_reference.npy" in dockerignore
    assert "!model/threshold.txt" in dockerignore
    assert "--index-url https://download.pytorch.org/whl/cpu torch torchvision" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "--extra-index-url" not in reqs
    assert "gunicorn" in reqs
