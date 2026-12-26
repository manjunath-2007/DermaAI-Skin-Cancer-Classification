# DermaAI — Skin Cancer Classification with Deep Learning & Grad-CAM

A Flask-based dermoscopic image-classification research prototype benchmarking **MobileNetV2**, **EfficientNetB2**, and **ConvNeXt-Tiny** on a **lesion-disjoint HAM10000 split** (`70/15/15`, seed `42`), serving separately trained **PyTorch ConvNeXt-Tiny** and **TensorFlow/Keras MobileNetV2** models with Grad-CAM visual explanations, OpenCV image-quality screening, input-domain out-of-distribution (OOD) gating, EXIF orientation handling, batch prediction, and client-side multi-page PDF reporting.

- **GitHub Repository:** https://github.com/manjunath-2007/DermaAI-Skin-Cancer-Classification
- **Live Frontend Demo (Vercel):** https://derma-ai-skin-cancer-classification.vercel.app/
- **Authoritative Paper Reference:** *DermaAI: Lesion-Level Benchmarking of Pretrained CNNs for Cancer versus Non-Cancer Skin Lesion Classification with Grad-CAM Explanations* (`ICSACS-614`; authors: Manjunath J Khatwate, Renuka Sagar, Kavyasree K, Asha Jyothi Panchala [AIML, BITM], and Chidananda H [CSE, BITM]. Accepted submission cited as `ICSACS-614(9).docx`; workspace copy verified at `ICSACS-614.docx`).

> **Hosting Notice:** Vercel hosts the static frontend only. The Flask inference backend is containerized for permanent, laptop-free deployment on **Google Cloud Run** (`us-central1`, Always Free Tier 1 region, 1 vCPU, 2 GiB RAM, scale-to-zero) or any Docker host (e.g. Hugging Face Spaces Docker `CPU Basic` with `PORT=7860`) — see [CLOUD_DEPLOYMENT_GUIDE.md](CLOUD_DEPLOYMENT_GUIDE.md). *(Until the backend is deployed and `DERMAAI_API_BASE_URL` is updated in Vercel, live analysis remains unavailable when the owner's laptop/tunnel is off.)*

> **Medical & Privacy Disclaimer:** DermaAI is an educational and experimental research prototype — **not** a medical device, not FDA-cleared/CE-marked, and not clinically validated. Its outputs cannot confirm or rule out skin cancer and must never replace examination by a qualified dermatologist. Uploaded images are transmitted over HTTPS to the hosted Flask backend for in-memory processing and are not intentionally saved to disk by the application; however, hosting platform logs and retention policies may still apply.

---

## 1. Project Overview

DermaAI pairs a reproducible lesion-level HAM10000 binary classification benchmark (cancer vs. non-cancer) with a browser-based Flask demonstrator. To preserve scientific integrity, this README keeps a strict separation between:

1. **Accepted research paper results** (`ICSACS-614.docx`, inspected at historical commit `b38ed89`).
2. **Current GitHub implementation features** (including post-paper engineering additions such as the input-domain gate, EXIF orientation correction, thread-safe Grad-CAM, multi-page PDF pagination, and deployment configuration).
3. **Software testing results** (distinguishing historical Table IX counts from current repository suites).

## 2. Problem Statement

Malignant and benign pigmented skin lesions share subtle visual features, and public dermoscopy datasets such as HAM10000 contain multiple photographs of the same lesion. Random image-level splits can place images of one lesion in both training and test partitions, inflating reported metrics. Class imbalance (~4:1 non-cancer to cancer) also makes headline accuracy misleading when melanoma misses are the costliest error.

## 3. Research Objectives

From the accepted `ICSACS-614` manuscript:
1. Compare **MobileNetV2**, **EfficientNetB2**, and **ConvNeXt-Tiny** on one fixed lesion-level split of HAM10000.
2. Group all seven diagnostic categories identically into cancer vs. non-cancer.
3. Select every binary decision threshold on the validation subset only, keeping the test set out of threshold choice.
4. Report accuracy, precision, sensitivity, specificity, F1-score, and ROC-AUC per image, with 95% bootstrap confidence intervals.
5. Describe the DermaAI Flask application, report the metrics of its two separately trained deployed models, and summarize automated software tests.
6. State methodological and clinical limitations plainly.

## 4. Dataset & Lesion-Disjoint Split (HAM10000)

All experiments use the 10,015 dermoscopic images of **HAM10000** representing **7,470 unique lesions**, split strictly by `lesion_id` (`70/15/15` stratified, seed `42`, **zero lesion overlap** between partitions):

| Subset | Images | Unique Lesions | Non-Cancer (`nv`, `bkl`, `vasc`, `df`) | Cancer (`mel`, `bcc`, `akiec`) |
|---|---:|---:|---:|---:|
| Training | 7,010 | 5,229 | 5,641 | 1,369 |
| Validation | 1,500 | 1,120 | 1,203 | 297 |
| Test | 1,505 | 1,121 | 1,217 | 288 |
| **Total** | **10,015** | **7,470** | **8,061 (80.5%)** | **1,954 (19.5%)** |

Diagnostic class totals: `NV` (6,705), `MEL` (1,113), `BKL` (1,099), `BCC` (514), `AKIEC` (327), `VASC` (142), `DF` (115). Note: HAM10000 has no patient identifiers in project artifacts, so patient-level separation cannot be checked beyond zero lesion overlap.

## 5. Accepted Research Paper Results (`ICSACS-614`)

> **Do not merge or rank these two groups against each other.** The exploratory notebook networks and the deployed Flask models were trained separately with different architectures, heads, sampling, augmentation, and evaluation protocols.

### A. Exploratory Notebook Benchmark (Table IV — Image-Level Metrics, Reused Test Set)

> **Important disclosure:** These notebook figures are **exploratory**. Later ConvNeXt-Tiny checkpoints were selected with earlier test-set results in view, so ConvNeXt-Tiny's numbers may be optimistic. Checkpoints for the notebook MobileNetV2 and EfficientNetB2 runs were not preserved intact.

| Model | Threshold (τ) | Accuracy (%) | Precision (%) | Sensitivity (%) | Specificity (%) | F1-Score (%) | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV2 | `0.58` | 76.01 (73.82–78.27) | 42.01 (37.78–46.67) | 66.67 (61.32–72.02) | 78.23 (75.80–80.57) | 51.54 (47.28–55.99) | 0.8091 |
| EfficientNetB2 | `0.33` | 82.33 (80.47–84.32) | 52.84 (47.81–57.96) | 71.18 (65.83–76.17) | 84.96 (82.96–87.08) | 60.65 (56.17–64.95) | 0.8908 |
| ConvNeXt-Tiny | `0.545` | **90.43** (88.90–91.89) | 74.83 (70.21–79.75) | 75.35 (70.04–80.42) | 94.00 (92.69–95.25) | 75.09 (70.88–78.96) | **0.9437** |

*(Parentheses show 95% image-level unpaired bootstrap CIs, 2,000 draws, seed `42`.)*

### B. Separately Trained Deployed Flask Models (Table VIII — Lesion-Level CIs)

| Model | Framework | Checkpoint | Threshold (τ) | Accuracy (%) | Precision (%) | Sensitivity (%) | Specificity (%) | F1-Score (%) | ROC-AUC | TN / FP / FN / TP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **ConvNeXt-Tiny** (default) | PyTorch | `results/convnext_tiny/convnext_tiny_best.pt` | `0.525` | **86.05** (83.81–88.25) | 63.93 (55.98–71.48) | 62.15 (55.15–69.15) | 91.70 (89.72–93.71) | 63.03 (56.63–68.81) | **0.8924** | 1,116 / 101 / 109 / 179 |
| **MobileNetV2** (alternative) | Keras / TF | `model/skin_cancer_mobilenetv2.h5` | `0.22` | 79.80 (77.15–82.40) | 48.20 (42.03–54.23) | **74.31** (67.41–80.51) | 81.10 (78.41–83.84) | 58.47 (52.84–63.74) | 0.8624 | 987 / 230 / 74 / 214 |

*(Parentheses show 95% lesion-level bootstrap CIs across 1,121 unique test lesions, 2,000 resamples, seed `42`. Deployed ConvNeXt-Tiny detects **90/164 melanoma images (54.9%)**, **60/83 BCC (72.3%)**, and **29/41 AKIEC (70.7%)**; both deployed models output uncalibrated sigmoid probabilities, `T = 1`.)*

## 6. Architecture & Current Implementation Features

```mermaid
flowchart LR
    U["User Browser"] --> V["Vercel Static Frontend\n(index.html, app.js, style.css)"]
    V -->|"HTTPS /health, /predict"| T["Cloudflare Quick Tunnel\n(Temporary Laptop Demo)"]
    T --> F["Flask API (app.py)\nCORS + Security Headers"]
    F --> E["EXIF Orientation\n(post-paper addition)"]
    E --> Q["Image-Quality Screening\n(quality.py / OpenCV)"]
    E --> D["Input-Domain OOD Gate\n(domain.py / post-paper addition)"]
    D --> C["ConvNeXt-Tiny (PyTorch)\nτ = 0.525 + Grad-CAM"]
    D --> M["MobileNetV2 (Keras)\nτ = 0.22 + Grad-CAM"]
    V --> P["Client-Side jsPDF 2.5.1\nMulti-Page Report"]
```

- **Flask Backend (`app.py`, `config.py`):** Serves `/`, `/health`, `/predict`, and `/predict_batch` (max 10 MB/image, 64 images/batch, 50 MB/batch). Restricts default CORS origins to `https://derma-ai-skin-cancer-classification.vercel.app`, `http://127.0.0.1:5000`, and `http://localhost:5000` (overridable via `CORS_ORIGINS`), sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: strict-origin-when-cross-origin`, bounds single-file reads to `MAX_FILE_SIZE + 1`, and sanitizes `500` responses.
- **Grad-CAM (`inference.py`, `app.py`):** Generates `224 × 224` JET heatmaps blended `0.55 / 0.45` with the resized input for single-image predictions only.
  - *Post-paper engineering update:* ConvNeXt-Tiny now uses `torch.autograd.grad(target, features)` (thread-safe, zero shared hooks, bit-identical CAMs) rather than forward/backward hooks described in the accepted manuscript.
  - MobileNetV2 uses the last `Conv2D` layer with `3 × 3` Gaussian smoothing.
- **Image-Quality Screening (`quality.py`):** Advisory OpenCV checks at `256 × 256` (`blur < 100`, `dark < 0.20`, `bright > 0.95`, `overexp > 0.10`). Adds warnings only; never rejects decodable images.
- **Input-Domain OOD Gate (`domain.py`) *(post-paper feature, not validated in ICSACS-614)*:** Computes worst-case `{original, horizontal flip}` kNN (`k = 5`) cosine distance against 7,010 HAM10000 train-split 768-d embeddings (`domain_reference.npy`), refusing scores above `0.76` with `verdict: "not_analysable"` and `cancer_probability: null`. Live `/predict` and `/predict_batch` use embedding distance alone (avoiding a discarded ~240 MB lazy TensorFlow load).
- **EXIF Orientation Correction (`inference.apply_exif_orientation`) *(post-paper feature)*:** Ensures portrait smartphone uploads are analysed upright matching browser rendering.
- **Batch Prediction (`POST /predict_batch`):** Scores up to 64 images in one request (`heatmap: ""` by design for performance).
- **Frontend (`templates/index.html`, `static/`):** Natural white healthcare theme, responsive CSS (desktop/laptop/tablet/mobile), drag-and-drop upload with extension fallback, live `/health` status, side-by-side Grad-CAM viewer, held-out deployed-model metrics table, and explicit disclaimers.
- **Client-Side PDF Reporting (`static/js/app.js`):** Multi-page **jsPDF 2.5.1** export with continuation headers, automatic pagination (`ensureSpace`), per-page disclaimer footers (`Page X of Y`), proportional `56 × 56 mm` image frames, omitted metrics/heatmap for rejected images, double-click guard, and `window.print()` fallback.

## 7. Installation & Local Execution

```bash
git clone https://github.com/manjunath-2007/DermaAI-Skin-Cancer-Classification.git
cd DermaAI-Skin-Cancer-Classification

python -m venv venv
# Windows PowerShell
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

Download the primary ConvNeXt-Tiny checkpoint (`results/convnext_tiny/convnext_tiny_best.pt`, `106.20 MB`, SHA-256 `7ba76f6e54b0082c7602d3a411717545c16faae979b14cdf05c5ec49f5ed16ac`) from GitHub Releases if not present locally:

```bash
python scripts/download_model.py
```

Run Flask locally:

```bash
python app.py
# Open http://127.0.0.1:5000
```

## 8. Deployment Architecture

- **Frontend (Static Frontend Hosting on Vercel):** `vercel.json` runs `node scripts/build_vercel_frontend.mjs`, compiling `templates/index.html` + `static/` into `vercel-dist/` (zero Jinja syntax) and generating `api-config.js` from `DERMAAI_API_BASE_URL`.
- **Backend (Google Cloud Run Deployment Target):** Containerized via `Dockerfile`, `.dockerignore`, `requirements-cloudrun.txt`, and `scripts/download_model.py` (`us-central1`, 1 vCPU, 2 GiB RAM, `min=0`, `max=1`, `concurrency=1`, `timeout=300s`). See [CLOUD_DEPLOYMENT_GUIDE.md](CLOUD_DEPLOYMENT_GUIDE.md) for exact `gcloud` commands, free-tier comparison, budget alerts, rollback, and Vercel cutover.
- **Render Blueprint Files (`render.yaml`, `requirements-render.txt`):** Kept for reference; note measured CPU RSS peaks at **~1.12 GB** with both PyTorch + TensorFlow loaded (`779 MB` with ConvNeXt-Tiny alone), exceeding Render Free's **512 MB RAM** limit.

## 9. API Reference

| Endpoint | Method | Details |
|---|---|---|
| `/` | `GET` | Flask-rendered web application |
| `/health` | `GET` | Returns `status`, `active_model`, `model_loaded`, `architecture`, `framework`, `device`, `input_size`, `params_m`, `threshold` |
| `/predict` | `POST` | Multipart field `file` (JPG/JPEG/PNG, max 10 MB); returns `success`, `analysable`, `verdict`, `cancer_probability`, `confidence`, `risk_level`, `domain_in_domain`, `domain_score`, `quality_warnings`, `quality_metrics`, `heatmap` (base64 PNG) |
| `/predict_batch` | `POST` | Multipart field `files` (max 64 images, 50 MB total); returns `success`, `model`, `count`, `predictions` (`heatmap: ""` by design) |

Error responses: `400` (missing/invalid/corrupt/over-count upload), `413` (oversized upload), `503` (model unavailable), `500` (sanitized internal error).

## 10. Automated Testing (Strictly Separated by Suite & Date)

Run from the repository root:

```bash
pytest tests/ -v
python test_regression.py
node --check static/js/app.js
node scripts/build_vercel_frontend.mjs
```

| Test Record | Suite / Scope | Reported Result |
|---|---|---|
| **Historical — Accepted Paper (`ICSACS-614`, Table IX)** | `pytest` (`test_quality.py` 14 + `test_regression.py` 42) | `56 passed, 36 warnings` |
| **Historical — Accepted Paper (`ICSACS-614`, Table IX)** | Standalone regression (`test_regression.py`) | `22 passed, 0 failed` (11 per model route) |
| **Current Repo — Full Verified Run (2026-12-19)** | `pytest tests/ -v` (all 5 files: `test_domain_gate.py` 10, `test_exif_gradcam.py` 7, `test_pdf_report.py` 11, `test_quality.py` 18, `test_regression.py` 38) | `84 passed, 0 failed, 0 skipped, 32 warnings` (56.30s) |
| **Current Repo — Standalone Runner (2026-12-20)** | `python test_regression.py` (11 ConvNeXt-Tiny + 11 MobileNetV2) | `22 passed, 0 failed, 0 errored, 1 warning` (30s) |
| **Current Repo — PDF Report Suite (2026-12-25)** | `pytest tests/test_pdf_report.py -v` (Node.js against `static/js/app.js`) | `11 passed, 0 failed` (1.01s) |
| **Current Repo — Static/Build Checks (2026-12-25)** | `node --check static/js/app.js` & `node scripts/build_vercel_frontend.mjs` | Exit `0` (zero leftover Jinja tags) |
| **Current Repo — Fresh Full `pytest` Attempt (2026-12-25)** | `pytest tests/ -v` (on `CONVNEXT_DEVICE=cpu`) | **Blocked by host disk space** (`C:` drive had `0.03 GB` free → `MemoryError` after `58` passed / `20` failed) |

*Note: Interactive real-browser PDF download verification has not been executed in the automated sessions because Chrome remote debugging was unavailable (`DevToolsActivePort` missing).*

## 11. Known Limitations

- **Temporary demo backend:** Public demo API depends on the author's laptop and a temporary Cloudflare Quick Tunnel.
- **Limited melanoma sensitivity:** Deployed ConvNeXt-Tiny detects **90/164 (54.9%)** test melanoma images despite 86.05% accuracy.
- **Uncalibrated probabilities & independent risk bands:** Raw sigmoid outputs (`T = 1`); heuristic risk bands (`low < 0.30`, `medium ≥ 0.30`, `high ≥ 0.60`) can disagree with binary thresholds (`0.525` / `0.22`).
- **Grad-CAM localisation unverified:** Heatmaps are interpretability aids only; MobileNetV2 shows corner-concentrated activation on the melanoma fixture (warning emitted by test suite).
- **No external clinical validation / patient-level check:** Evaluated solely on HAM10000 dermoscopic images without patient IDs, external multi-centre datasets, or skin-tone subgroup audits.
- **Heuristic image-quality thresholds:** OpenCV cut-offs are uncalibrated engineering heuristics.
- **No `LICENSE` file:** No open-source license file currently exists in this repository; verify licensing before reusing code or model weights.

## 12. Research Paper Reference & Citation

- **Paper Title:** *DermaAI: Lesion-Level Benchmarking of Pretrained CNNs for Cancer versus Non-Cancer Skin Lesion Classification with Grad-CAM Explanations* (`ICSACS-614`, 2026). Authors: Manjunath J Khatwate, Renuka Sagar, Kavyasree K, Asha Jyothi Panchala (AIML, BITM), and Chidananda H (CSE, BITM).
- **Dataset:** Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data, 5, 180161.
- **Note on in-repo DOCX:** The copy committed inside this repository (`DermaAI_Research_Paper_Revised.FINAL(1)_corrected_step6.docx`) fails XML parsing (`mismatched tag`) and should **not** be treated as a verified archival copy of the accepted manuscript; refer to the valid accepted `ICSACS-614` manuscript instead.
