"""Regression tests for the client-generated jsPDF report in static/js/app.js."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest


APP_DIR = Path(__file__).resolve().parents[1]
TEMPLATE = APP_DIR / "templates" / "index.html"
APP_JS = APP_DIR / "static" / "js" / "app.js"


def _extract_pdf_handler(js: str) -> str:
    start = js.index("$('downloadPdfBtn').addEventListener('click', () => {")
    end = js.index("\n  });\n\n  // Initial health check", start) + len("\n  });")
    return js[start:end]


def _run_pdf_handler(last_result, image_size=(1200, 900), jspdf_available=True):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to exercise the client-side report generator")

    js = APP_JS.read_text(encoding="utf-8")
    handler = _extract_pdf_handler(js)
    payload = json.dumps({
        "lastResult": last_result,
        "imageSize": list(image_size),
        "jspdfAvailable": jspdf_available,
    })
    script = f"""
const input = {payload};
const generated = {{ page: 1, pageCount: 1, calls: [], saved: null, printed: false }};
const handlers = {{}};
const previewImg = {{ naturalWidth: input.imageSize[0], naturalHeight: input.imageSize[1] }};
const elements = {{
  downloadPdfBtn: {{
    addEventListener(evt, fn) {{ handlers[evt] = fn; }}
  }}
}};
const $ = id => elements[id];
let lastResult = input.lastResult;
const document = {{
  createElement: () => ({{
    width: 0, height: 0,
    getContext: () => ({{ drawImage() {{}} }}),
    toDataURL: () => 'data:image/jpeg;base64,original'
  }})
}};
const jsPDFClass = class {{
  constructor() {{ this.fontSize = 10; }}
  record(type, values) {{ generated.calls.push({{ type, ...values, page: generated.page }}); }}
  setFillColor() {{}}
  setTextColor() {{}}
  setFont(_family, _style) {{}}
  setFontSize(value) {{ this.fontSize = value; }}
  setDrawColor() {{}}
  rect(x, y, width, height, style) {{ this.record('rect', {{ x, y, width, height, style }}); }}
  roundedRect(x, y, width, height, rx, ry, style) {{ this.record('roundedRect', {{ x, y, width, height, rx, ry, style }}); }}
  line(x1, y1, x2, y2) {{ this.record('line', {{ x1, y1, x2, y2 }}); }}
  text(text, x, y, options) {{
    this.record('text', {{ text: Array.isArray(text) ? text.join('\\n') : String(text), x, y, options }});
  }}
  splitTextToSize(value, width) {{
    const limit = Math.max(1, Math.floor(width / (this.fontSize * 0.18)));
    const lines = [];
    let line = '';
    for (const word of String(value).split(/\\s+/)) {{
      const candidate = line ? line + ' ' + word : word;
      if (candidate.length > limit && line) {{ lines.push(line); line = word; }}
      else line = candidate;
    }}
    if (line) lines.push(line);
    return lines;
  }}
  addImage(data, format, x, y, width, height) {{
    this.record('image', {{ format, x, y, width, height, hasHeatmap: String(data).includes('base64,') && format === 'PNG' }});
  }}
  addPage() {{ generated.pageCount += 1; generated.page = generated.pageCount; }}
  getNumberOfPages() {{ return generated.pageCount; }}
  setPage(page) {{ generated.page = page; }}
  save(name) {{ generated.saved = name; }}
}};
const window = {{
  print: () => {{ generated.printed = true; }},
  jspdf: input.jspdfAvailable ? {{ jsPDF: jsPDFClass }} : null
}};
{handler}
handlers.click();
process.stdout.write(JSON.stringify(generated));
"""
    completed = subprocess.run(
        [node, "-e", script],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return json.loads(completed.stdout)


def test_index_html_loads_jspdf_and_app_js():
    html = TEMPLATE.read_text(encoding="utf-8")
    assert "jspdf/2.5.1/jspdf.umd.min.js" in html
    assert "url_for('static', filename='js/app.js')" in html
    assert 'id="downloadPdfBtn"' in html


def test_rejected_image_report_has_no_prediction_metrics_or_heatmap():
    result = _run_pdf_handler(
        {
            "analysable": False,
            "verdictText": "Image outside skin-lesion domain",
            "adviceText": "Upload an appropriate skin-lesion image.",
            "modelName": "ConvNeXt-Tiny (PyTorch)",
            "heatmap": "should-not-be-used",
            "warnings": [],
        }
    )
    text_calls = [c for c in result["calls"] if c["type"] == "text"]
    image_calls = [c for c in result["calls"] if c["type"] == "image"]
    report_text = "\n".join(c["text"] for c in text_calls).lower()

    assert result["saved"].endswith(".pdf")
    assert len(image_calls) == 1
    assert image_calls[0]["format"] == "JPEG"
    assert "not analysable" in report_text
    assert "model confidence" not in report_text
    assert "heuristic risk band" not in report_text
    assert "cancer class (" not in report_text
    assert "grad-cam activation" not in report_text


def test_report_preserves_available_values_and_binary_probabilities():
    pos = _run_pdf_handler(
        {
            "analysable": True,
            "isPositive": True,
            "cancerProb": 0.8123,
            "nonCancerProb": 0.1877,
            "confidence": 0.8123,
            "riskRaw": "high",
            "verdictText": "Cancer-class prediction",
            "adviceText": "Review with a clinician.",
            "modelName": "ConvNeXt-Tiny (PyTorch)",
            "heatmap": "valid-heatmap",
            "warnings": [],
        }
    )
    pos_text = "\n".join(c["text"] for c in pos["calls"] if c["type"] == "text")
    assert "CANCER-CLASS" in pos_text
    assert "Cancer-class prediction" in pos_text
    assert "81.2%" in pos_text
    assert "18.8%" in pos_text
    assert "HIGH" in pos_text
    assert "Uncalibrated" in pos_text

    neg = _run_pdf_handler(
        {
            "analysable": True,
            "isPositive": False,
            "cancerProb": 0.2658,
            "nonCancerProb": 0.7342,
            "confidence": 0.7342,
            "riskRaw": "low",
            "verdictText": "Non-cancer-class prediction",
            "adviceText": "Monitor any changing spot.",
            "modelName": "MobileNetV2 (Keras)",
            "heatmap": None,
            "warnings": [],
        }
    )
    neg_text = "\n".join(c["text"] for c in neg["calls"] if c["type"] == "text")
    assert "NON-CANCER-CLASS" in neg_text
    assert "73.4%" in neg_text
    assert "26.6%" in neg_text
    assert "LOW" in neg_text


@pytest.mark.parametrize(
    "image_size",
    [(4000, 300), (300, 4000), (900, 900), (1600, 900)],
)
def test_report_image_fit_stays_aligned_inside_fixed_boxes(image_size):
    result = _run_pdf_handler(
        {
            "analysable": True,
            "isPositive": True,
            "cancerProb": 0.7,
            "nonCancerProb": 0.3,
            "confidence": 0.7,
            "riskRaw": "high",
            "verdictText": "Cancer-class prediction",
            "adviceText": "Review with a clinician.",
            "modelName": "ConvNeXt-Tiny (PyTorch)",
            "heatmap": "valid-heatmap",
            "warnings": [],
        },
        image_size=image_size,
    )
    image_frames = [
        c for c in result["calls"]
        if c["type"] == "rect" and c["height"] == 56 and c.get("style") is None
    ]
    orig_frame = image_frames[0]
    orig_img = [c for c in result["calls"] if c["type"] == "image"][0]

    assert orig_img["width"] <= orig_frame["width"] + 1e-6
    assert orig_img["height"] <= orig_frame["height"] + 1e-6
    assert orig_img["x"] >= orig_frame["x"] - 1e-6
    assert orig_img["y"] >= orig_frame["y"] - 1e-6
    assert orig_img["x"] + orig_img["width"] <= orig_frame["x"] + orig_frame["width"] + 1e-6
    assert orig_img["y"] + orig_img["height"] <= orig_frame["y"] + orig_frame["height"] + 1e-6
    # Centered inside frame
    assert orig_img["x"] - orig_frame["x"] == pytest.approx(
        (orig_frame["x"] + orig_frame["width"]) - (orig_img["x"] + orig_img["width"])
    )
    assert orig_img["y"] - orig_frame["y"] == pytest.approx(
        (orig_frame["y"] + orig_frame["height"]) - (orig_img["y"] + orig_img["height"])
    )
    assert orig_img["width"] / orig_img["height"] == pytest.approx(image_size[0] / image_size[1])


def test_long_report_text_wraps_and_includes_quality_notices():
    js = APP_JS.read_text(encoding="utf-8")
    assert re.search(r"doc\.splitTextToSize\(String\(text \|\| ''\), contentW\)", js)
    assert "doc.addPage();" in js
    assert "ensureSpace(" in js
    result = _run_pdf_handler(
        {
            "analysable": True,
            "isPositive": False,
            "cancerProb": 0.12,
            "nonCancerProb": 0.88,
            "confidence": 0.88,
            "riskRaw": "low",
            "verdictText": "Non-cancer-class prediction",
            "adviceText": "A long guidance sentence that must wrap cleanly. " * 6,
            "modelName": "ConvNeXt-Tiny (PyTorch)",
            "heatmap": None,
            "warnings": [{"type": "blur", "message": "Image appears blurry. Try taking a clearer photo."}],
        }
    )
    report_text = "\n".join(c["text"] for c in result["calls"] if c["type"] == "text")
    assert "Image Quality Notices:" in report_text
    assert "Image appears blurry" in report_text


def test_pdf_handler_aligns_images_and_displays_actual_result_values():
    result = _run_pdf_handler(
        {
            "analysable": True,
            "isPositive": True,
            "cancerProb": 0.6874,
            "nonCancerProb": 0.3126,
            "confidence": 0.6874,
            "riskRaw": "high",
            "verdictText": "Cancer-class prediction",
            "adviceText": "Review with a clinician.",
            "modelName": "ConvNeXt-Tiny (PyTorch)",
            "heatmap": "test-heatmap",
            "warnings": [],
        }
    )
    text_calls = [call for call in result["calls"] if call["type"] == "text"]
    image_calls = [call for call in result["calls"] if call["type"] == "image"]
    image_frames = [
        call for call in result["calls"]
        if call["type"] == "rect" and call["height"] == 56 and call.get("style") is None
    ]
    report_text = "\n".join(call["text"] for call in text_calls)

    assert result["saved"].startswith("DermaAI-report-DA-")
    assert result["saved"].endswith(".pdf")
    assert len(image_calls) == 2
    assert len(image_frames) == 2
    assert image_frames[0]["y"] == image_frames[1]["y"]
    assert image_frames[0]["width"] == image_frames[1]["width"]
    assert image_frames[0]["x"] < image_frames[1]["x"]
    for image, frame in zip(image_calls, image_frames):
        assert image["x"] >= frame["x"] - 1e-6
        assert image["y"] >= frame["y"] - 1e-6
        assert image["x"] + image["width"] <= frame["x"] + frame["width"] + 1e-6
        assert image["y"] + image["height"] <= frame["y"] + frame["height"] + 1e-6
    assert "Cancer-class prediction" in report_text
    assert "68.7%" in report_text
    assert "HIGH" in report_text
    assert "31.3%" in report_text
    assert "not a medical diagnosis" in " ".join(report_text.lower().split())


def test_pdf_download_fallback_when_jspdf_unavailable():
    result = _run_pdf_handler(
        {
            "analysable": True,
            "isPositive": False,
            "cancerProb": 0.1,
            "nonCancerProb": 0.9,
            "confidence": 0.9,
            "riskRaw": "low",
            "verdictText": "Non-cancer-class prediction",
            "adviceText": "Routine monitoring.",
            "modelName": "ConvNeXt-Tiny (PyTorch)",
            "heatmap": None,
            "warnings": [],
        },
        jspdf_available=False,
    )
    assert result["printed"] is True
    assert result["saved"] is None


def test_long_guidance_paginates_without_entering_the_footer():
    long_advice = "A long guidance sentence that must wrap cleanly without overlap. " * 250
    result = _run_pdf_handler(
        {
            "analysable": True,
            "isPositive": False,
            "cancerProb": 0.12,
            "nonCancerProb": 0.88,
            "confidence": 0.88,
            "riskRaw": "low",
            "verdictText": "Non-cancer-class prediction",
            "adviceText": long_advice,
            "modelName": "ConvNeXt-Tiny (PyTorch)",
            "heatmap": None,
            "warnings": [],
        }
    )
    text_calls = [call for call in result["calls"] if call["type"] == "text"]

    assert result["pageCount"] > 1
    assert all(call["y"] <= 261 or call["y"] >= 273 for call in text_calls)
    footer_pages = {call["page"] for call in text_calls if call["text"].startswith("Page ")}
    assert footer_pages == set(range(1, result["pageCount"] + 1))
