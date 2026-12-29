/* ==========================================================================
   DermaAI — Frontend Integration (Flask API + Grad-CAM + Quality + PDF)
   Connects cleanly to: GET /health, POST /predict (multipart field: "file")
   ========================================================================== */

(() => {
  'use strict';

  const MAX_BYTES = 10 * 1024 * 1024; // 10 MB
  const ALLOWED_TYPES = ['image/jpeg', 'image/png'];
  const ALLOWED_EXT_RE = /\.(jpe?g|png)$/i;
  const API_BASE = String(window.DERMAAI_API_BASE_URL || '').replace(/\/+$/, '');
  const apiUrl = (path) => `${API_BASE}${path}`;
  const $ = (id) => document.getElementById(id);

  let selectedFile = null;
  let lastResult = null;
  let previewObjectUrl = null;
  let serverActiveModel = 'convnext_tiny';
  let isAnalyzing = false;
  let serviceReady = false;
  let healthRetryTimer = null;
  const HEALTH_RETRY_DELAYS_MS = [3000, 6000, 10000];
  const PREDICT_TIMEOUT_MS = 120000; // Allow Cloud Run scale-to-zero cold starts

  // ── Navigation & Mobile Menu ───────────────────────────────────────
  const navToggle = $('navToggle');
  const mobileNav = $('mobileNav');
  if (navToggle && mobileNav) {
    navToggle.addEventListener('click', () => {
      const open = mobileNav.classList.toggle('open');
      navToggle.setAttribute('aria-expanded', String(open));
    });
    mobileNav.querySelectorAll('a').forEach((link) => {
      link.addEventListener('click', () => {
        mobileNav.classList.remove('open');
        navToggle.setAttribute('aria-expanded', 'false');
      });
    });
  }

  // Keep the current location accurate after clicking Home or jumping across sections.
  const navAnchors = Array.from(document.querySelectorAll('#navLinks a'));
  const sections = navAnchors.map((link) => document.querySelector(link.hash));
  let scheduled = false;
  function markSection() {
    scheduled = false;
    const index = sections.findIndex((section) => {
      const bounds = section.getBoundingClientRect();
      return bounds.top <= innerHeight * 0.35 && bounds.bottom > innerHeight * 0.35;
    });
    navAnchors.forEach((link, i) => {
      link.classList.toggle('active', i === index);
      if (i === index) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }
  function scheduleSection() {
    if (!scheduled) requestAnimationFrame(markSection);
    scheduled = true;
  }
  window.addEventListener('scroll', scheduleSection, {passive:true});
  window.addEventListener('resize', scheduleSection);
  markSection();

  // ── Performance Split Tabs ─────────────────────────────────────────
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.tab;
      document.querySelectorAll('.tab-btn').forEach((b) => {
        const active = b === btn;
        b.classList.toggle('active', active);
        b.setAttribute('aria-selected', String(active));
      });
      const testPanel = $('panelTest');
      const valPanel = $('panelVal');
      if (testPanel) testPanel.classList.toggle('active', target === 'test');
      if (valPanel) valPanel.classList.toggle('active', target === 'val');
    });
  });

  // ── Helpers ────────────────────────────────────────────────────────
  function formatModelName(modelKey) {
    if (modelKey === 'mobilenetv2') return 'MobileNetV2 (Keras)';
    if (modelKey === 'convnext_tiny') return 'ConvNeXt-Tiny (PyTorch)';
    return modelKey || 'Unknown';
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function setError(message) {
    const box = $('uploadError');
    if (!box) return;
    box.textContent = message || '';
    box.classList.toggle('visible', Boolean(message));
  }

  function renderQualityWarnings(targetId, warnings) {
    const box = $(targetId);
    if (!box) return;
    box.textContent = '';
    const list = Array.isArray(warnings) ? warnings : [];
    if (!list.length) {
      box.classList.remove('visible');
      return;
    }
    const title = document.createElement('strong');
    title.textContent = 'Image quality notice';
    const ul = document.createElement('ul');
    list.forEach((w) => {
      const li = document.createElement('li');
      li.textContent = (w && w.message) ? w.message : String(w);
      ul.appendChild(li);
    });
    box.appendChild(title);
    box.appendChild(ul);
    box.classList.add('visible');
  }

  function setResultState(state) {
    $('stateIdle').style.display = state === 'idle' ? 'flex' : 'none';
    $('stateLoading').style.display = state === 'loading' ? 'flex' : 'none';
    $('stateResult').classList.toggle('visible', state === 'result');
  }

  // ── Live Readiness Check (GET /health + GET /ready with cold-start retry) ──
  function setConnectionStatus(dotClass, pillText, showRetry = false) {
    const dot = $('modelStatusDot');
    const text = $('activeModelText');
    const retryBtn = $('retryHealthBtn');
    serviceReady = dotClass === 'ready';
    analyzeBtn.disabled = !serviceReady || !selectedFile || isAnalyzing;
    if (dot) dot.className = `status-dot${dotClass ? ' ' + dotClass : ''}`;
    if (text) text.textContent = pillText;
    const note = $('connectionNote');
    note.hidden = serviceReady;
    note.textContent = showRetry
      ? 'Live analysis is unavailable. Preview your image locally or compare the published model results. Retry the connection to enable analysis.'
      : 'Checking the model connection. You can preview an image on this device while you wait.';
    if (retryBtn) retryBtn.style.display = showRetry ? 'inline-flex' : 'none';
  }

  async function fetchJsonWithTimeout(url, timeoutMs) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(url, { signal: controller.signal, cache: 'no-store' });
      const data = await res.json().catch(() => ({}));
      return { res, data };
    } finally {
      clearTimeout(timer);
    }
  }

  async function checkHealth(attempt = 0) {
    if (healthRetryTimer) {
      clearTimeout(healthRetryTimer);
      healthRetryTimer = null;
    }
    setConnectionStatus(
      '',
      attempt === 0 ? 'Checking backend…' : 'Waking up backend…',
      false
    );

    try {
      // Check /ready first so "Model ready" only shows when model + required assets are verified.
      const readyRes = await fetchJsonWithTimeout(apiUrl('/ready'), 12000);
      if (readyRes.data && readyRes.data.active_model) {
        serverActiveModel = readyRes.data.active_model;
      }
      const label = formatModelName(serverActiveModel);

      if (readyRes.res.ok && readyRes.data.ready === true) {
        setConnectionStatus('ready', `${label} · Model ready`, false);
        return true;
      }

      const modelStatus = readyRes.data.model_status;
      if (!modelStatus && readyRes.res.status !== 404) {
        throw new Error('Missing model status');
      }
      if (modelStatus === 'initializing') {
        setConnectionStatus('', 'Model initializing…', false);
        if (attempt < HEALTH_RETRY_DELAYS_MS.length) {
          healthRetryTimer = setTimeout(() => checkHealth(attempt + 1), HEALTH_RETRY_DELAYS_MS[attempt]);
        } else {
          setConnectionStatus('error', 'Backend connected · Model initializing', true);
        }
        return false;
      }

      if (readyRes.res.status === 404) {
        // Backwards compatibility with older backend builds exposing /health only.
        const healthRes = await fetchJsonWithTimeout(apiUrl('/health'), 12000);
        if (healthRes.data && healthRes.data.active_model) {
          serverActiveModel = healthRes.data.active_model;
        }
        const hLabel = formatModelName(serverActiveModel);
        if (healthRes.res.ok && healthRes.data.model_loaded === true) {
          setConnectionStatus('ready', `${hLabel} · Model ready`, false);
          return true;
        }
        setConnectionStatus('error', 'Backend connected · Model unavailable', true);
        return false;
      }

      const unavailableLabel = modelStatus === 'missing_checkpoint'
        ? 'Backend connected · Model missing'
        : modelStatus === 'domain_unavailable'
          ? 'Backend connected · Domain ref. missing'
          : 'Backend connected · Model unavailable';
      setConnectionStatus('error', unavailableLabel, true);
      return false;
    } catch {
      if (attempt < HEALTH_RETRY_DELAYS_MS.length) {
        setConnectionStatus('', 'Waking up backend…', false);
        healthRetryTimer = setTimeout(() => checkHealth(attempt + 1), HEALTH_RETRY_DELAYS_MS[attempt]);
        return false;
      }
      setConnectionStatus('error', 'Backend temporarily unavailable', true);
      return false;
    }
  }

  const retryHealthBtn = $('retryHealthBtn');
  if (retryHealthBtn) {
    retryHealthBtn.addEventListener('click', () => checkHealth(0));
  }

  // ── Upload & Preview ───────────────────────────────────────────────
  const dropzone = $('dropzone');
  const fileInput = $('fileInput');
  const previewBox = $('previewBox');
  const previewImg = $('previewImg');
  const previewMeta = $('previewMeta');
  const analyzeBtn = $('analyzeBtn');
  const browseBtn = $('browseBtn');
  const changeBtn = $('changeBtn');
  const removeBtn = $('removeBtn');

  function handleFile(file) {
    if (isAnalyzing) return;
    setError('');
    if (!file) return;
    const typeOk = ALLOWED_TYPES.includes(file.type) || (!file.type && ALLOWED_EXT_RE.test(file.name || ''));
    if (!typeOk) {
      setError('Unsupported file type. Please upload a JPG, JPEG, or PNG image.');
      return;
    }
    if (file.size > MAX_BYTES) {
      setError('File exceeds the 10 MB limit. Please choose a smaller image.');
      return;
    }

    if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = URL.createObjectURL(file);
    selectedFile = file;
    lastResult = null;
    $('gradcamOrig').removeAttribute('src');
    $('gradcamOverlay').removeAttribute('src');

    previewImg.src = previewObjectUrl;
    $('previewFilename').textContent = file.name;
    $('previewFilesize').textContent = formatBytes(file.size);

    dropzone.style.display = 'none';
    previewBox.classList.add('visible');
    previewMeta.classList.add('visible');
    browseBtn.style.display = 'none';
    changeBtn.style.display = 'inline-flex';
    removeBtn.style.display = 'inline-flex';
    analyzeBtn.disabled = !serviceReady;

    renderQualityWarnings('qualityWarningsUpload', []);
    renderQualityWarnings('qualityWarningsResult', []);
    setResultState('idle');
  }

  function resetUpload() {
    if (isAnalyzing) return;
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
    selectedFile = null;
    lastResult = null;
    $('gradcamOrig').removeAttribute('src');
    $('gradcamOverlay').removeAttribute('src');
    fileInput.value = '';
    previewImg.removeAttribute('src');

    dropzone.style.display = 'flex';
    previewBox.classList.remove('visible');
    previewMeta.classList.remove('visible');
    browseBtn.style.display = 'inline-flex';
    changeBtn.style.display = 'none';
    removeBtn.style.display = 'none';
    analyzeBtn.disabled = true;

    setError('');
    renderQualityWarnings('qualityWarningsUpload', []);
    renderQualityWarnings('qualityWarningsResult', []);
    setResultState('idle');
  }

  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fileInput.click();
    }
  });
  browseBtn.addEventListener('click', () => fileInput.click());
  changeBtn.addEventListener('click', () => fileInput.click());
  removeBtn.addEventListener('click', resetUpload);
  $('analyzeAnotherBtn').addEventListener('click', () => {
    resetUpload();
    $('analyze').scrollIntoView({ behavior: 'smooth' });
  });

  ['dragenter', 'dragover'].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add('dragover');
    });
  });
  ['dragleave', 'drop'].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
    });
  });
  dropzone.addEventListener('drop', (e) => {
    const file = e.dataTransfer && e.dataTransfer.files ? e.dataTransfer.files[0] : null;
    handleFile(file);
  });
  fileInput.addEventListener('change', () => {
    handleFile(fileInput.files ? fileInput.files[0] : null);
  });

  // ── Prediction Request (POST /predict) ─────────────────────────────
  analyzeBtn.addEventListener('click', async () => {
    if (!selectedFile || isAnalyzing || !serviceReady) return;
    // Do not let an in-flight response be paired with a replacement image.
    isAnalyzing = true;
    changeBtn.disabled = removeBtn.disabled = true;
    setError('');
    renderQualityWarnings('qualityWarningsUpload', []);
    renderQualityWarnings('qualityWarningsResult', []);
    setResultState('loading');
    analyzeBtn.disabled = true;

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), PREDICT_TIMEOUT_MS);

    try {
      const formData = new FormData();
      formData.append('file', selectedFile);

      const res = await fetch(apiUrl('/predict'), {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });

      let data;
      try {
        data = await res.json();
      } catch {
        throw new Error('Backend temporarily unavailable. Please try again in a moment.');
      }

      if (res.status === 429) {
        throw new Error(data.error || 'Too many requests. Please wait a moment and retry.');
      }
      if (res.status === 503) {
        setConnectionStatus('error', 'Backend connected · Model unavailable', true);
        throw new Error(data.error || 'Model is initializing or unavailable. Please retry shortly.');
      }
      if (!res.ok || data.success === false) {
        throw new Error(data.error || data.message || 'Analysis failed. Please try another image.');
      }

      setConnectionStatus('ready', `${formatModelName(serverActiveModel)} · Model ready`, false);
      displayResult(data);
    } catch (err) {
      setResultState('idle');
      if (err.name === 'AbortError') {
        setError('Request timed out while waking or running the backend. Please retry.');
      } else if (err instanceof TypeError) {
        setConnectionStatus('error', 'Backend temporarily unavailable', true);
        setError('Backend temporarily unavailable. Please wait a moment and click Retry Connection.');
      } else {
        setError(err.message || 'Analysis failed.');
      }
    } finally {
      clearTimeout(timer);
      changeBtn.disabled = removeBtn.disabled = false;
      isAnalyzing = false;
      analyzeBtn.disabled = !serviceReady || !selectedFile;
    }
  });

  // ── Render Result Dashboard ────────────────────────────────────────
  function renderQualityMetrics(metrics, isValid, warnings) {
    const badge = $('qualityStatusBadge');
    const qm = metrics || {};
    const blurVal = qm.blur_score != null ? Number(qm.blur_score).toFixed(1) : '—';
    const brightVal = qm.mean_brightness != null ? Number(qm.mean_brightness).toFixed(2) : '—';
    const overVal = qm.overexposure_ratio != null ? `${(Number(qm.overexposure_ratio) * 100).toFixed(1)}%` : '—';

    $('qmBlur').textContent = blurVal;
    $('qmBrightness').textContent = brightVal;
    $('qmOverexp').textContent = overVal;

    const hasWarnings = Array.isArray(warnings) && warnings.length > 0;
    if (isValid === false || hasWarnings) {
      badge.className = 'badge neutral';
      badge.textContent = hasWarnings ? `${warnings.length} Notice${warnings.length > 1 ? 's' : ''}` : 'Review';
    } else {
      badge.className = 'badge negative';
      badge.textContent = 'Good';
    }
  }

  function displayResult(d) {
    const modelName = formatModelName(d.model || serverActiveModel);
    const warnings = Array.isArray(d.quality_warnings) ? d.quality_warnings : [];
    renderQualityWarnings('qualityWarningsUpload', warnings);
    renderQualityWarnings('qualityWarningsResult', warnings);
    renderQualityMetrics(d.quality_metrics, d.quality_is_valid, warnings);

    const card = $('verdictCard');
    const badge = $('resultBadge');
    const heading = $('resultHeading');
    const advice = $('resultAdvice');
    const modelTag = $('resultModelTag');
    const stats = $('resultStats');
    const probBlock = $('probBlock');
    const gradcamSec = $('gradcamSection');

    modelTag.textContent = modelName;

    // Handle out-of-domain / not-analysable images from domain gate
    if (d.analysable === false || d.verdict === 'not_analysable') {
      card.className = 'verdict-card neutral';
      badge.className = 'badge neutral';
      badge.textContent = 'Not Analysable';
      heading.textContent = 'Image outside skin-lesion domain';
      advice.textContent = d.message || 'This image does not appear to be a close-up dermoscopic skin lesion photograph. No cancer-class prediction or Grad-CAM overlay was generated.';
      stats.style.display = 'none';
      probBlock.style.display = 'none';
      gradcamSec.style.display = 'none';

      lastResult = {
        analysable: false,
        verdictText: heading.textContent,
        adviceText: advice.textContent,
        modelName,
        warnings,
        qualityMetrics: d.quality_metrics || null,
      };
      setResultState('result');
      return;
    }

    const cancerProb = Number(d.cancer_probability != null ? d.cancer_probability : 0);
    const nonCancerProb = Math.max(0, Math.min(1, 1 - cancerProb));
    const isPositive = d.verdict === 'affected' || Boolean(d.cancer_detected);
    const confidence = Number(d.confidence != null ? d.confidence : (isPositive ? cancerProb : nonCancerProb));
    const riskRaw = String(d.risk_level || (cancerProb >= 0.6 ? 'high' : cancerProb >= 0.3 ? 'medium' : 'low')).toLowerCase();

    const verdictText = isPositive ? 'Cancer-class prediction' : 'Non-cancer-class prediction';
    const adviceText = isPositive
      ? 'Experimental model output: the model assigned this image to its cancer class (mel, bcc, or akiec). This is not a medical diagnosis. Please have this lesion evaluated by a qualified dermatologist.'
      : 'Experimental model output: the model assigned this image to its non-cancer class (nv, bkl, vasc, or df). This does not rule out skin cancer. Consult a dermatologist about any lesion that concerns you or changes.';

    card.className = `verdict-card ${isPositive ? 'positive' : 'negative'}`;
    badge.className = `badge ${isPositive ? 'positive' : 'negative'}`;
    badge.textContent = verdictText;
    heading.textContent = verdictText;
    advice.textContent = adviceText;

    stats.style.display = 'grid';
    $('statConfidence').textContent = `${(confidence * 100).toFixed(1)}%`;
    $('statCancerProb').textContent = `${(cancerProb * 100).toFixed(1)}%`;
    const riskEl = $('statRisk');
    riskEl.textContent = riskRaw.charAt(0).toUpperCase() + riskRaw.slice(1);
    riskEl.className = `stat-value risk-${riskRaw}`;
    $('statModel').textContent = (d.model || serverActiveModel) === 'mobilenetv2' ? 'MobileNetV2' : 'ConvNeXt-Tiny';

    probBlock.style.display = 'block';
    $('probCancerText').textContent = `${(cancerProb * 100).toFixed(1)}%`;
    $('probNonCancerText').textContent = `${(nonCancerProb * 100).toFixed(1)}%`;
    requestAnimationFrame(() => {
      $('probCancerBar').style.width = `${(cancerProb * 100).toFixed(1)}%`;
      $('probNonCancerBar').style.width = `${(nonCancerProb * 100).toFixed(1)}%`;
    });

    if (d.heatmap) {
      const canvas = document.createElement('canvas');
      canvas.width = 224;
      canvas.height = 224;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(previewImg, 0, 0, 224, 224);
      $('gradcamOrig').src = canvas.toDataURL('image/png');
      $('gradcamOverlay').src = `data:image/png;base64,${d.heatmap}`;
      gradcamSec.style.display = 'block';
    } else {
      gradcamSec.style.display = 'none';
    }

    lastResult = {
      analysable: true,
      isPositive,
      cancerProb,
      nonCancerProb,
      confidence,
      riskRaw,
      verdictText,
      adviceText,
      modelName,
      heatmap: d.heatmap || null,
      warnings,
      qualityMetrics: d.quality_metrics || null,
    };

    setResultState('result');
  }

  // ── PDF Report Generation (jsPDF) ──────────────────────────────────
  const downloadPdfBtn = $('downloadPdfBtn');
  downloadPdfBtn.addEventListener('click', () => {
    if (!lastResult) return;
    if (!window.jspdf || !window.jspdf.jsPDF) {
      window.print();
      return;
    }
    downloadPdfBtn.disabled = true;
    try {

    const { jsPDF } = window.jspdf;
    const doc = new jsPDF({ unit: 'mm', format: 'a4' });
    const reportId = `DA-${Date.now().toString().slice(-8)}`;
    const margin = 15;
    const pageW = 210;
    const pageH = 297;
    const contentW = pageW - margin * 2;
    const footerLineY = pageH - 30;
    const contentBottom = footerLineY - 6;

    const drawHeader = (continuation = false) => {
      if (!continuation) {
        doc.setFillColor(15, 23, 42);
        doc.rect(0, 0, pageW, 28, 'F');
        doc.setTextColor(255, 255, 255);
        doc.setFont('helvetica', 'bold');
        doc.setFontSize(19);
        doc.text('DermaAI', margin, 17);
        doc.setFont('helvetica', 'normal');
        doc.setFontSize(9.5);
        doc.text('Experimental Skin Lesion Analysis Report', pageW - margin, 17, { align: 'right' });
        return 38;
      }
      doc.setFillColor(15, 23, 42);
      doc.rect(0, 0, pageW, 14, 'F');
      doc.setTextColor(255, 255, 255);
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(10.5);
      doc.text('DermaAI', margin, 9.2);
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(8.5);
      doc.text(`Report ID: ${reportId} (continued)`, pageW - margin, 9.2, { align: 'right' });
      return 24;
    };

    let y = drawHeader(false);

    const ensureSpace = (neededHeight) => {
      if (y + neededHeight > contentBottom) {
        doc.addPage();
        y = drawHeader(true);
      }
    };

    const writeWrappedText = (text, lineHeight = 5.2, fontSize = 10, rgb = [51, 65, 85], style = 'normal') => {
      doc.setFont('helvetica', style);
      doc.setFontSize(fontSize);
      doc.setTextColor(...rgb);
      const lines = doc.splitTextToSize(String(text || ''), contentW);
      lines.forEach((line) => {
        ensureSpace(lineHeight + 1);
        doc.text(line, margin, y);
        y += lineHeight;
      });
    };

    // Metadata
    doc.setTextColor(82, 96, 113);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(9.5);
    doc.text(`Report ID: ${reportId}`, margin, y);
    doc.text(`Generated: ${new Date().toLocaleString()}`, pageW - margin, y, { align: 'right' });
    doc.text(`Model: ${lastResult.modelName}`, margin, y + 6);

    // Draw uploaded image
    y += 14;
    const boxSize = 56;
    ensureSpace(boxSize + 14);
    if (previewImg && previewImg.naturalWidth > 0) {
      const c = document.createElement('canvas');
      c.width = previewImg.naturalWidth;
      c.height = previewImg.naturalHeight;
      c.getContext('2d').drawImage(previewImg, 0, 0);
      const scale = Math.min(boxSize / previewImg.naturalWidth, boxSize / previewImg.naturalHeight);
      const w = previewImg.naturalWidth * scale;
      const h = previewImg.naturalHeight * scale;
      doc.setDrawColor(220, 227, 236);
      doc.rect(margin, y, boxSize, boxSize);
      doc.addImage(c.toDataURL('image/jpeg', 0.88), 'JPEG', margin + (boxSize - w) / 2, y + (boxSize - h) / 2, w, h);
      doc.setFontSize(8);
      doc.setTextColor(82, 96, 113);
      doc.text('Original image', margin + boxSize / 2, y + boxSize + 5, { align: 'center' });
    }

    // Grad-CAM image (if analysable)
    if (lastResult.analysable && lastResult.heatmap) {
      const hx = margin + boxSize + 6;
      doc.setDrawColor(220, 227, 236);
      doc.rect(hx, y, boxSize, boxSize);
      doc.addImage(`data:image/png;base64,${lastResult.heatmap}`, 'PNG', hx, y, boxSize, boxSize);
      doc.setFontSize(8);
      doc.setTextColor(82, 96, 113);
      doc.text('Grad-CAM activation', hx + boxSize / 2, y + boxSize + 5, { align: 'center' });
    }

    y += boxSize + 16;

    // Verdict summary
    ensureSpace(28);
    const accentRgb = !lastResult.analysable
      ? [154, 52, 18]
      : lastResult.isPositive
        ? [180, 35, 24]
        : [22, 101, 52];

    doc.setFillColor(...accentRgb);
    doc.roundedRect(margin, y, 52, 8, 2, 2, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8.5);
    const badgeLabel = !lastResult.analysable
      ? 'NOT ANALYSABLE'
      : lastResult.isPositive
        ? 'CANCER-CLASS'
        : 'NON-CANCER-CLASS';
    doc.text(badgeLabel, margin + 26, y + 5.3, { align: 'center' });

    y += 16;
    doc.setTextColor(15, 23, 42);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(14);
    doc.text(lastResult.verdictText, margin, y);

    y += 8;
    writeWrappedText(lastResult.adviceText, 5.2, 10, [51, 65, 85], 'normal');
    y += 6;

    if (lastResult.analysable) {
      ensureSpace(44);
      doc.setDrawColor(220, 227, 236);
      doc.line(margin, y, pageW - margin, y);
      y += 9;

      doc.setFont('helvetica', 'bold');
      doc.setFontSize(10);
      doc.setTextColor(15, 23, 42);
      doc.text('Model Output Summary (Uncalibrated)', margin, y);
      y += 7;

      const drawBar = (label, val, rgb) => {
        ensureSpace(13);
        doc.setFont('helvetica', 'normal');
        doc.setFontSize(9.5);
        doc.setTextColor(51, 65, 85);
        doc.text(label, margin, y);
        doc.text(`${(val * 100).toFixed(1)}%`, pageW - margin, y, { align: 'right' });
        doc.setFillColor(238, 242, 246);
        doc.roundedRect(margin, y + 2, contentW, 4, 1.5, 1.5, 'F');
        if (val > 0) {
          doc.setFillColor(...rgb);
          doc.roundedRect(margin, y + 2, Math.max(contentW * val, 2), 4, 1.5, 1.5, 'F');
        }
        y += 12;
      };

      drawBar('Cancer class (mel, bcc, akiec)', lastResult.cancerProb, [180, 35, 24]);
      drawBar('Non-cancer class (nv, bkl, vasc, df)', lastResult.nonCancerProb, [22, 101, 52]);

      ensureSpace(10);
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(9.5);
      doc.setTextColor(15, 23, 42);
      doc.text(`Model confidence: ${(lastResult.confidence * 100).toFixed(1)}%`, margin, y);
      doc.text(`Heuristic risk band: ${lastResult.riskRaw.toUpperCase()}`, pageW - margin, y, { align: 'right' });
      y += 8;
    }

    if (lastResult.warnings && lastResult.warnings.length) {
      y += 4;
      ensureSpace(12);
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(9.5);
      doc.setTextColor(154, 52, 18);
      doc.text('Image Quality Notices:', margin, y);
      y += 6;
      lastResult.warnings.forEach((w) => {
        const msg = (w && w.message) ? w.message : String(w);
        writeWrappedText(`• ${msg}`, 4.8, 9.5, [154, 52, 18], 'normal');
        y += 1;
      });
    }

    // Stamp consistent disclaimer footer on every page
    const totalPages = doc.getNumberOfPages();
    for (let p = 1; p <= totalPages; p += 1) {
      doc.setPage(p);
      doc.setDrawColor(220, 227, 236);
      doc.line(margin, footerLineY, pageW - margin, footerLineY);
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(8.2);
      doc.setTextColor(82, 96, 113);
      const disc = doc.splitTextToSize(
        'Disclaimer: This report presents an experimental model prediction from an educational research prototype. It is not a medical diagnosis, cannot confirm or rule out skin cancer, and must not replace examination by a qualified dermatologist. Probabilities are uncalibrated, and Grad-CAM heatmaps are interpretability aids only.',
        contentW
      );
      doc.text(disc, margin, footerLineY + 6);
      doc.setFontSize(7.8);
      doc.text(`Page ${p} of ${totalPages}`, pageW - margin, pageH - 8, { align: 'right' });
    }
    doc.save(`DermaAI-report-${reportId}.pdf`);
    } finally {
      downloadPdfBtn.disabled = false;
    }
  });

  // Initial health check
  checkHealth();
})();
