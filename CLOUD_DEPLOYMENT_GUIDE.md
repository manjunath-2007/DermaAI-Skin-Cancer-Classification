# DermaAI Cloud Deployment Guide (Google Cloud Run + Vercel)

Deploy DermaAI permanently so anyone can open the website from a phone, tablet, or computer and run experimental skin-lesion analysis **without your laptop, VS Code, ngrok, or Cloudflare Quick Tunnel**.

---

## 1. Architecture Diagram

```mermaid
flowchart LR
    U["Public Browser\n(Phone / Desktop)"] --> V["Vercel Static Frontend\n(vercel-dist/)"]
    V -->|"HTTPS GET /health, /ready\nPOST /predict, /predict_batch"| CR["Google Cloud Run\nasia-south1 (Mumbai)\n1 vCPU · 2 GiB · min=0 max=1"]
    CR --> G["Gunicorn (1 worker, 2 threads, 300s timeout)"]
    G --> F["Flask App (app.py)\nCORS + Rate Limit + Security Headers"]
    F --> Q["quality.py (OpenCV)"]
    F --> D["domain.py (768-d kNN Gate)"]
    F --> C["ConvNeXt-Tiny (PyTorch CPU, τ=0.525)\n+ Thread-safe Grad-CAM"]
    F --> M["MobileNetV2 (Keras CPU, τ=0.22)"]
    V --> P["Client-Side jsPDF 2.5.1\nMulti-Page PDF Report"]
```

**No laptop required:** Once deployed, Cloud Run scales to zero when idle and automatically starts a container when a visitor opens the Vercel site.

---

## 2. Cloud Run Prerequisites

- A Google Cloud account with billing enabled (Cloud Run includes a monthly free tier; `min-instances=0` prevents idle instance charges, though billing must be active to deploy).
- **Google Cloud CLI (`gcloud`)** installed: https://cloud.google.com/sdk/docs/install
- Source repo cloned locally (`manjunath-2007/DermaAI-Skin-Cancer-Classification`).
- GitHub Release asset accessible at:
  `https://github.com/manjunath-2007/DermaAI-Skin-Cancer-Classification/releases/download/v1.0.0-icsacs2026/convnext_tiny_best.pt`
  (SHA-256: `7ba76f6e54b0082c7602d3a411717545c16faae979b14cdf05c5ec49f5ed16ac`)

---

## 3. Google Cloud Account & Project Setup

```powershell
# Log in and select or create a project
gcloud auth login
gcloud projects list
# Optional: create a dedicated project
# gcloud projects create dermai-prod --name="DermaAI"
gcloud config set project YOUR_PROJECT_ID
gcloud config set run/region asia-south1
```

Link a billing account in the Google Cloud Console: **Billing → Link a billing account**.

---

## 4. Enable Required APIs

```powershell
gcloud services enable `
  run.googleapis.com `
  cloudbuild.googleapis.com `
  artifactregistry.googleapis.com
```

---

## 5. Exact Cloud Run Deployment Command

Run from inside `skin-cancer-app-simple/skin-cancer-app/` (where `Dockerfile` lives). Cloud Build builds the image in the cloud — **no local Docker installation required**:

```powershell
gcloud run deploy dermai-backend `
  --source . `
  --region asia-south1 `
  --platform managed `
  --allow-unauthenticated `
  --cpu 1 `
  --memory 2Gi `
  --min-instances 0 `
  --max-instances 1 `
  --concurrency 1 `
  --timeout 300 `
  --port 8080 `
  --cpu-throttling `
  --set-env-vars "DERMA_ACTIVE_MODEL=convnext_tiny,CONVNEXT_DEVICE=cpu,DERMA_DEBUG=false,CORS_ORIGINS=https://derma-ai-skin-cancer-classification.vercel.app,OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1,MKL_NUM_THREADS=1,TF_ENABLE_ONEDNN_OPTS=0,TF_CPP_MIN_LOG_LEVEL=3,RATE_LIMIT_ENABLED=true,RATE_LIMIT_PREDICT_PER_MIN=60"
```

After deployment succeeds, Cloud Run prints your permanent HTTPS URL, e.g.:
```text
https://dermai-backend-XXXXXXXXXX-el.a.run.app
```

---

## 6. Environment Variables

| Variable | Value | Purpose |
|---|---|---|
| `DERMA_ACTIVE_MODEL` | `convnext_tiny` | Active backend model (`convnext_tiny` or `mobilenetv2`) |
| `CONVNEXT_DEVICE` | `cpu` | Forces CPU inference on Cloud Run |
| `DERMA_DEBUG` | `false` | Disables Flask debug mode |
| `CORS_ORIGINS` | `https://derma-ai-skin-cancer-classification.vercel.app` | Exact allowed browser origins (no wildcard in prod) |
| `PORT` | `8080` | Automatically set by Cloud Run |
| `RATE_LIMIT_ENABLED` | `true` | Enables per-IP sliding-window protection |
| `RATE_LIMIT_PREDICT_PER_MIN` | `60` | Max inference requests per IP per minute |
| `CONVNEXT_MODEL_URL` | GitHub Release URL | Used at Docker build time by `scripts/download_model.py` |
| `CONVNEXT_SHA256` | `7ba76f6e…ed16ac` | Build-time checkpoint integrity check |
| `OPENBLAS_NUM_THREADS` / `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | `1` | Prevents thread/memory spikes |
| `TF_ENABLE_ONEDNN_OPTS` / `TF_CPP_MIN_LOG_LEVEL` | `0` / `3` | Quiets TensorFlow startup logs |

*(See `.env.example` for the full reference list.)*

---

## 7. Model Asset Download Procedure

During `docker build`, the `Dockerfile` reuses `scripts/download_model.py` to:
1. Verify `results/convnext_tiny/domain_reference.npy` and `model/skin_cancer_mobilenetv2.h5` are present.
2. Download `convnext_tiny_best.pt` from `CONVNEXT_MODEL_URL`.
3. Verify nonzero size, `Content-Length`, exact SHA-256 (`7ba76f6e54b0082c7602d3a411717545c16faae979b14cdf05c5ec49f5ed16ac`), and `torch.load(...)` integrity.
4. Fail the build immediately if any check fails (never falls back to `stage2_epoch13.pt`).

Baking the verified checkpoint into the container keeps scale-to-zero cold starts fast and independent of GitHub Release availability at runtime.

---

## 8. Health & Readiness Endpoint Verification

```powershell
python scripts/verify_deployment.py `
  --backend https://YOUR-CLOUD-RUN-URL.a.run.app `
  --frontend https://derma-ai-skin-cancer-classification.vercel.app `
  --image test-images/cancer-melanoma.jpg
```

Manually:
- `GET https://YOUR-CLOUD-RUN-URL.a.run.app/health` → `200` (`status: "ok"`, `model_status: "ready"`, `threshold: 0.525`)
- `GET https://YOUR-CLOUD-RUN-URL.a.run.app/ready` → `200` (`ready: true`, `domain_reference_ready: true`), or `503` if the model or domain reference is unavailable.

---

## 9. Vercel Environment Variable Configuration

1. Open **Vercel Dashboard → Project (`DermaAI-Skin-Cancer-Classification`) → Settings → Environment Variables**.
2. Set or update:
   - **Key:** `DERMAAI_API_BASE_URL`
   - **Value:** `https://YOUR-CLOUD-RUN-URL.a.run.app` *(exact Cloud Run URL, no trailing slash)*
   - **Environments:** Production (and Preview if desired)
3. Delete any old `trycloudflare.com` value.

`scripts/build_vercel_frontend.mjs` reads `DERMAAI_API_BASE_URL` at build time and writes `vercel-dist/api-config.js` — no backend URL is hardcoded in `app.js`.

---

## 10. Vercel Redeployment Procedure

After saving `DERMAAI_API_BASE_URL`:
1. Go to **Vercel → Deployments**.
2. Open the menu (`…`) on the latest deployment → **Redeploy** (leave **Use existing Build Cache** unchecked so `api-config.js` regenerates cleanly).
3. Verify `https://derma-ai-skin-cancer-classification.vercel.app/api-config.js` prints your new Cloud Run URL.

---

## 11. Testing From a Different Device (Laptop Off)

1. Shut down your laptop (or stop local Flask + tunnel).
2. Open `https://derma-ai-skin-cancer-classification.vercel.app/` on a phone (mobile data) or another computer.
3. Confirm status transitions cleanly: `Checking backend…` → `Waking up backend…` (on cold start) → `ConvNeXt-Tiny (PyTorch) · Model ready`.
4. Upload a dermoscopic image → verify prediction, confidence, quality notice, side-by-side Grad-CAM, and **Download PDF Report**.
5. Upload an ordinary non-lesion photo → verify `Not Analysable` (no probability, no confidence, no Grad-CAM).

---

## 12. Updating the Backend

Push your changes to GitHub, then re-run the `gcloud run deploy dermai-backend --source . ...` command above. Cloud Run creates a new immutable revision and shifts 100% of traffic only once startup succeeds.

---

## 13. Monitoring Logs

```powershell
# Stream recent backend logs
gcloud run services logs read dermai-backend --region asia-south1 --limit 100

# Inspect service configuration & latest revision status
gcloud run services describe dermai-backend --region asia-south1
```

Look for startup lines:
- `DermaAI application starting (active_model=convnext_tiny, debug=False)`
- `Model successfully loaded: ConvNeXt-Tiny device=cpu`
- `Required assets verified — server ready`

---

## 14. Rollback Procedure

```powershell
# List revisions
gcloud run revisions list --service dermai-backend --region asia-south1

# Route 100% of traffic back to a previous healthy revision
gcloud run services update-traffic dermai-backend `
  --region asia-south1 `
  --to-revisions PREVIOUS_REVISION_NAME=100
```

---

## 15. Cost Control & Budget Alerts

- **Keep `--min-instances 0` and `--cpu-throttling`** (request-based billing): zero idle instance cost when nobody is using the site.
- **Keep `--max-instances 1` and `--concurrency 1`**: caps peak billable usage and protects against memory spikes.
- **Set a budget alert** in Google Cloud Console: **Billing → Budgets & alerts → Create budget** (e.g. ₹100–₹500 / \$5 monthly threshold with alerts at 50%, 90%, and 100%).
- **Cleanup unused Artifact Registry images** periodically to avoid storage accumulation.

> **Disclaimer:** DermaAI is an experimental research and educational prototype, not a clinically validated diagnostic system. All predictions are uncalibrated model outputs.
