"""Download and verify the primary ConvNeXt-Tiny checkpoint from GitHub Releases.

Reads configuration from environment variables:
  CONVNEXT_MODEL_URL    (optional, defaults to the published GitHub Release URL)
  CONVNEXT_SHA256       (optional, defaults to the published SHA-256 digest)
  SKIP_MODEL_LOAD_CHECK (optional, "true" to skip torch.load integrity check)

Never substitutes the fallback checkpoint (stage2_epoch13.pt).
Exits non-zero on any failure so deployment builds fail clearly.
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
TARGET_PATH = BASE_DIR / "results" / "convnext_tiny" / "convnext_tiny_best.pt"
DOMAIN_REF_PATH = BASE_DIR / "results" / "convnext_tiny" / "domain_reference.npy"
MOBILENET_PATH = BASE_DIR / "model" / "skin_cancer_mobilenetv2.h5"

DEFAULT_MODEL_URL = (
    "https://github.com/manjunath-2007/DermaAI-Skin-Cancer-Classification"
    "/releases/download/v1.0.0-icsacs2026/convnext_tiny_best.pt"
)
PUBLISHED_SHA256 = "7ba76f6e54b0082c7602d3a411717545c16faae979b14cdf05c5ec49f5ed16ac"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_required_assets() -> None:
    missing = []
    for label, p in [
        ("domain_reference.npy", DOMAIN_REF_PATH),
        ("skin_cancer_mobilenetv2.h5", MOBILENET_PATH),
    ]:
        if not p.exists() or p.stat().st_size == 0:
            missing.append(f"{label} ({p})")
    if missing:
        raise RuntimeError(f"Required runtime asset(s) missing or empty: {', '.join(missing)}")
    print(f"[OK] domain_reference.npy ({DOMAIN_REF_PATH.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"[OK] skin_cancer_mobilenetv2.h5 ({MOBILENET_PATH.stat().st_size / (1024 * 1024):.2f} MB)")


def verify_checkpoint(path: Path, expected_sha256: str) -> None:
    if not path.exists():
        raise RuntimeError(f"Checkpoint not found at {path}")
    size = path.stat().st_size
    if size <= 0:
        raise RuntimeError(f"Checkpoint file is empty: {path}")
    print(f"[OK] Checkpoint present: {path} ({size / (1024 * 1024):.2f} MB)")

    if expected_sha256:
        actual = sha256_file(path)
        if actual != expected_sha256.lower():
            raise RuntimeError(
                f"SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}"
            )
        print(f"[OK] SHA-256 verified: {actual}")

    if os.environ.get("SKIP_MODEL_LOAD_CHECK", "").lower() != "true":
        import torch

        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and ("model_state_dict" in ckpt or "model" in ckpt):
            print(f"[OK] torch.load succeeded (keys={list(ckpt.keys())[:6]})")
        else:
            print(f"[OK] torch.load succeeded (type={type(ckpt).__name__})")


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_suffix(dst.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    req = urllib.request.Request(url, headers={"User-Agent": "DermaAI-Model-Downloader/1.0"})
    downloaded = 0
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp_path, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
        if downloaded == 0:
            raise RuntimeError(f"Downloaded 0 bytes from {url}")
        if total and downloaded != total:
            raise RuntimeError(
                f"Incomplete download from {url}: got {downloaded} bytes, expected {total}"
            )
        os.replace(tmp_path, dst)
        print(f"[OK] Downloaded {downloaded / (1024 * 1024):.2f} MB from {url}")
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def main() -> int:
    model_url = os.environ.get("CONVNEXT_MODEL_URL", DEFAULT_MODEL_URL).strip() or DEFAULT_MODEL_URL
    expected_sha256 = os.environ.get("CONVNEXT_SHA256", PUBLISHED_SHA256).strip()

    try:
        verify_required_assets()

        if TARGET_PATH.exists() and TARGET_PATH.stat().st_size > 0:
            print(f"[INFO] Checkpoint already exists at {TARGET_PATH}; verifying without re-downloading.")
            verify_checkpoint(TARGET_PATH, expected_sha256)
            return 0

        print(f"[INFO] Downloading primary ConvNeXt-Tiny checkpoint from {model_url}...")
        download_file(model_url, TARGET_PATH)
        verify_checkpoint(TARGET_PATH, expected_sha256)
        print("[SUCCESS] Primary ConvNeXt-Tiny checkpoint ready for Gunicorn startup.")
        return 0
    except Exception as exc:
        print(f"[ERROR] Model download/verification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
