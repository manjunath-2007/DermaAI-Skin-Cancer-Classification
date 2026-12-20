# DermaAI — Skin Cancer Classification with Deep Learning & Grad-CAM

A dermatology research prototype that classifies dermoscopic skin lesion images into **Cancer-class** (`mel`, `bcc`, `akiec`) vs. **Non-cancer-class** (`nv`, `bkl`, `vasc`, `df`) using transfer-learned CNNs trained on a **lesion-disjoint HAM10000 split**, paired with Grad-CAM visual explanations, OpenCV image-quality screening, an input-domain out-of-distribution (OOD) gate, EXIF orientation correction, and automatic multi-page client-side PDF reporting.

> **Live Demo Frontend (Vercel):** https://derma-ai-skin-cancer-classification.vercel.app/  
> **Repository:** https://github.com/manjunath-2007/DermaAI-Skin-Cancer-Classification  
> **Note:** The public demo connects the Vercel static frontend to a **temporary laptop-hosted Flask backend via Cloudflare Quick Tunnel**. It is **not** permanently hosted or production-grade infrastructure; the live analysis API responds only while the host laptop and tunnel are running.

> **Medical & Privacy Disclaimer:** DermaAI is an educational and experimental research prototype — **not** a medical device or clinically validated diagnostic tool. It cannot confirm or rule out skin cancer and must never replace evaluation by a qualified dermatologist. In the live demonstration, uploaded images are transmitted over HTTPS through Cloudflare Quick Tunnel to the laptop-hosted Flask backend for in-memory processing and are not intentionally saved to disk by the app; however, tunnel and hosting platform logs or retention policies may still apply.

---

## Problem Statement

Malignant and benign pigmented lesions can look visually similar, and random image-level splits on multi-image collections like HAM10000 can place photographs of the same lesion across both training and test partitions — inflating reported metrics. DermaAI evaluates pretrained CNN backbones strictly under a **lesion-level stratified 70/15/15 split (seed 42, zero lesion overlap)**, chooses decision thresholds solely on validation data, and pairs every prediction with visual activation maps and explicit uncertainty/quality warnings.

## Key Features

- **Dual deployed model backends** — PyTorch **ConvNeXt-Tiny** (default) and TensorFlow/Keras **MobileNetV2** (alternative)
- **Thread-safe Grad-CAM explanations** — `torch.autograd.grad` on the final spatial feature map (`model.features`) for ConvNeXt-Tiny and last `Conv2D` for MobileNetV2, rendered side-by-side at `224 × 224`
- **Advisory image-quality screening** — OpenCV Laplacian-variance blur, darkness, and overexposure notices (never rejects decodable photos)
- **Input-domain OOD gate** — cosine kNN distance in ConvNeXt-Tiny's 768-d penultimate embedding space refuses non-lesion photographs (`verdict: "not_analysable"`, `cancer_probability: null`)
- **EXIF orientation correction** — portrait smartphone uploads are analysed upright so predictions and Grad-CAM overlays align with what the browser shows
- **Automatic multi-page PDF reports** — generated entirely client-side with jsPDF 2.5.1, with continuation headers, per-page disclaimers, and `Page X of Y` numbering
- **Responsive healthcare UI** — natural white canvas, charcoal typography, clinical blue accents, desktop/laptop/tablet/mobile layouts

## Technology Stack

| Layer | Technology |
|---|---|
| Backend API | Python 3.13, Flask 3.1.3, Flask-CORS 6.0.5 |
| Primary Model | PyTorch 2.11 (`ConvNeXt-Tiny`, 27.82 M params) |
| Secondary Model | TensorFlow / Keras 2.20 (`MobileNetV2`, 21.8 MB) |
| Image Processing | Pillow 11.1, OpenCV headless 4.11, NumPy 2.4, SciPy 1.15 |
| Frontend | Vanilla HTML5, CSS3, ES6 JavaScript, jsPDF 2.5.1 (CDN) |
| Frontend Hosting | Vercel (static build via `scripts/build_vercel_frontend.mjs`) |
| Demo Backend Exposure | Temporary Cloudflare Quick Tunnel → local laptop Flask server |

## Architecture

```mermaid
flowchart LR
    U["User Browser"] --> V["Vercel Static Frontend\n(index.html, app.js, style.css)"]
    V -->|"HTTPS POST /predict\nGET /health"| T["Cloudflare Quick Tunnel\n(Temporary Demo)"]
    T --> F["Flask API (app.py)\nCORS + Security Headers"]
    F --> Q["Quality Screening\n(quality.py / OpenCV)"]
    F --> D["Input-Domain Gate\n(domain.py / 768-d kNN)"]
    F --> C["ConvNeXt-Tiny (PyTorch)\nτ = 0.525 + Grad-CAM"]
    F --> M["MobileNetV2 (Keras)\nτ = 0.22 + Grad-CAM"]
    V --> P["Client-Side jsPDF\nMulti-Page Report"]
```

## Research Methodology & Model Performance (ICSACS-614)

- **Dataset:** HAM10000 — 10,015 dermoscopic images across 7,470 unique lesions
  - **Cancer class (1,954 images):** `MEL` (1,113), `BCC` (514), `AKIEC` (327)
  - **Non-cancer class (8,061 images):** `NV` (6,705), `BKL` (1,099), `VASC` (142), `DF` (115)
- **Split:** Lesion-level stratified 70/15/15 (seed 42): **7,010 train** / **1,500 val** / **1,505 test** (zero lesion overlap)
- **Thresholds:** Chosen on the validation split only (`argmax F1`)

### Deployed Flask Models — Held-Out Test Set (`n = 1,505`, `1,121` lesions)

| Model | Threshold (τ) | Accuracy | Precision | Sensitivity | Specificity | F1-Score | ROC-AUC | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **ConvNeXt-Tiny** (PyTorch) | `0.525` | **86.05%** | **63.93%** | 62.15% | **91.70%** | **63.03%** | **0.8924** | 1,116 / 101 / 109 / 179 |
| **MobileNetV2** (Keras) | `0.22` | 79.80% | 48.20% | **74.31%** | 81.10% | 58.47% | 0.8624 | 987 / 230 / 74 / 214 |

> **Important distinction:** These deployed-model results are from separately trained production checkpoints (`results/convnext_tiny/convnext_tiny_best.pt` and `model/skin_cancer_mobilenetv2.h5`). They are kept strictly separate from the exploratory notebook benchmark in the ICSACS-614 paper (where a different ConvNeXt-Tiny run reached 90.43% accuracy / 0.9437 AUC on a reused test set).

## Local Installation & Execution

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

Obtain the primary ConvNeXt-Tiny checkpoint (`results/convnext_tiny/convnext_tiny_best.pt`, ~106.2 MB, SHA-256 `7ba76f6e54b0082c7602d3a411717545c16faae979b14cdf05c5ec49f5ed16ac`) via:

```bash
python scripts/download_model.py
```

Run Flask locally:

```bash
python app.py
# Open http://127.0.0.1:5000
```

Build the static Vercel frontend locally:

```bash
DERMAAI_API_BASE_URL=https://YOUR-BACKEND-URL node scripts/build_vercel_frontend.mjs
```

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Serves the Flask Jinja web UI |
| `/health` | `GET` | Returns server status, active model, device, parameter count, and threshold |
| `/predict` | `POST` | Multipart field `file` (JPG/JPEG/PNG, max 10 MB); returns prediction, probabilities, risk band, quality warnings/metrics, domain gate status, and 224×224 base64 Grad-CAM PNG |
| `/predict_batch` | `POST` | Multipart field `files` (up to 64 images, max 50 MB total); returns per-image predictions (`heatmap: ""` by design) |

Error codes: `400` (missing/invalid/corrupt/over-count upload), `413` (oversized upload), `503` (model unavailable), `500` (sanitized internal error).

## Deployment Architecture

- **Frontend (Vercel):** Static output in `vercel-dist/` built by `node scripts/build_vercel_frontend.mjs` with zero Jinja tags and runtime `api-config.js` populated from `DERMAAI_API_BASE_URL`.
- **Backend (Current Temporary Demo):** Local laptop running `python app.py` exposed over HTTPS via a temporary Cloudflare Quick Tunnel (`CORS_ORIGINS` defaults strictly to `https://derma-ai-skin-cancer-classification.vercel.app`, `http://127.0.0.1:5000`, and `http://localhost:5000`).
- **Cloud Blueprint Files Included:** `render.yaml`, `requirements-render.txt`, and `scripts/download_model.py` (GitHub Releases download). Note that full PyTorch + TensorFlow + both models peak at **~1.12 GB RSS** on CPU, exceeding Render's 512 MB Free tier; use ≥2 GB RAM infrastructure (or a free 16 GB RAM Docker host) for always-on hosting.

## Automated Testing

```bash
pytest tests/ -v
python test_regression.py
node --check static/js/app.js
node scripts/build_vercel_frontend.mjs
```

Verified baseline: **`84 passed` pytest**, **`22 passed` standalone regression** (11 ConvNeXt-Tiny + 11 MobileNetV2), **`11 passed` PDF report tests** (including multi-page pagination), and live `/health`, `/predict`, and `/predict_batch` (up to 64 images).

## Known Limitations

- **Temporary demo hosting:** The live demo backend depends on the author's laptop and a temporary Cloudflare Quick Tunnel.
- **Limited melanoma sensitivity:** Deployed ConvNeXt-Tiny flags **90/164 (54.9%)** test melanoma images despite 86.05% overall accuracy (class imbalance).
- **Uncalibrated probabilities & independent risk bands:** `T = 1` raw sigmoid outputs; heuristic risk bands (`low < 0.30`, `medium ≥ 0.30`, `high ≥ 0.60`) can disagree with binary thresholds (`0.525` / `0.22`).
- **Unverified Grad-CAM localisation:** Heatmaps are interpretability aids only; MobileNetV2 shows corner-concentrated activation on the melanoma regression fixture.
- **No external clinical validation:** Evaluated solely on HAM10000 dermoscopic images without patient-level ID verification, external multi-centre testing, or skin-tone subgroup benchmarking.
- **Heuristic quality checks:** OpenCV thresholds (`blur < 100`, `dark < 0.20`, `overexp > 0.10`) are uncalibrated.
- **Single-image lazy TF cold start:** If an image crosses `domain_score > 0.70`, the advisory second-opinion check lazily loads TensorFlow/MobileNetV2 (~8.4s one-time overhead).

## License & Research Reference

Educational and research prototype. Refer to the ICSACS-614 paper and model metadata before citing metrics or reusing model weights.
