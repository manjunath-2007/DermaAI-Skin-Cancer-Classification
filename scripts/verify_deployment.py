"""Verify a deployed DermaAI Cloud Run backend and Vercel frontend over HTTPS.

Usage:
  python scripts/verify_deployment.py \
    --backend https://YOUR-CLOUD-RUN-URL.a.run.app \
    --frontend https://derma-ai-skin-cancer-classification.vercel.app \
    [--image test-images/cancer-melanoma.jpg]
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def request(url: str, method: str = "GET", body: bytes | None = None, headers: dict | None = None, timeout: int = 120):
    hdrs = {"User-Agent": "DermaAI-Deploy-Verifier/1.0"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, time.perf_counter() - t0, r.read().decode("utf-8", errors="replace"), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, time.perf_counter() - t0, e.read().decode("utf-8", errors="replace"), dict(e.headers)


def multipart_file(field: str, filename: str, content_type: str, data: bytes):
    boundary = "----DermaAIDeployVerifyBoundary"
    parts = [
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'.encode(),
        f"Content-Type: {content_type}\r\n\r\n".encode(),
        data,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True, help="Cloud Run service base URL")
    parser.add_argument("--frontend", default="https://derma-ai-skin-cancer-classification.vercel.app")
    parser.add_argument("--image", default="", help="Optional path to a JPG/PNG image to test /predict")
    args = parser.parse_args()

    backend = args.backend.rstrip("/")
    frontend = args.frontend.rstrip("/")
    failed = False

    def check(label: str, ok: bool, detail: str):
        nonlocal failed
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: {detail}")
        if not ok:
            failed = True

    # 1. Backend /health
    st, dt, raw, hdrs = request(f"{backend}/health", headers={"Origin": frontend}, timeout=120)
    check("GET /health", st == 200, f"HTTP {st} ({dt:.2f}s) ACAO={hdrs.get('Access-Control-Allow-Origin')} body={raw[:160]}")

    # 2. Backend /ready
    st, dt, raw, hdrs = request(f"{backend}/ready", headers={"Origin": frontend}, timeout=120)
    try:
        ready_json = json.loads(raw)
    except Exception:
        ready_json = {}
    check("GET /ready", st == 200 and ready_json.get("ready") is True, f"HTTP {st} ({dt:.2f}s) body={raw[:200]}")

    # 3. CORS blocks rogue origin
    _, _, _, bad_hdrs = request(f"{backend}/health", headers={"Origin": "https://evil.example.com"}, timeout=30)
    check("CORS blocks rogue origin", bad_hdrs.get("Access-Control-Allow-Origin") is None, f"ACAO={bad_hdrs.get('Access-Control-Allow-Origin')}")

    # 4. Invalid upload returns 400
    body, ct = multipart_file("file", "bad.txt", "text/plain", b"not-an-image")
    st, dt, raw, _ = request(f"{backend}/predict", "POST", body, {"Content-Type": ct, "Origin": frontend}, timeout=60)
    check("POST /predict (invalid .txt)", st == 400, f"HTTP {st} ({dt*1000:.0f}ms) body={raw[:140]}")

    # 5. Optional real image prediction
    if args.image:
        p = Path(args.image)
        if not p.exists():
            check("POST /predict (sample image)", False, f"Image not found: {p}")
        else:
            mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
            body, ct = multipart_file("file", p.name, mime, p.read_bytes())
            st, dt, raw, _ = request(f"{backend}/predict", "POST", body, {"Content-Type": ct, "Origin": frontend}, timeout=180)
            try:
                pj = json.loads(raw)
            except Exception:
                pj = {}
            check(
                f"POST /predict ({p.name})",
                st == 200 and pj.get("success") is True,
                f"HTTP {st} ({dt:.2f}s) verdict={pj.get('verdict')} prob={pj.get('cancer_probability')} analysable={pj.get('analysable')} heatmap={bool(pj.get('heatmap'))}",
            )

    # 6. Frontend api-config.js check
    st, dt, raw, _ = request(f"{frontend}/api-config.js", timeout=30)
    check("Frontend /api-config.js", st == 200 and backend in raw, f"HTTP {st} ({dt*1000:.0f}ms) content={raw.strip()}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
