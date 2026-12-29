// Local interactive views. The inference and PDF code live in app.js.
(() => {
  const byId = (id) => document.getElementById(id);
  const portrait = document.querySelector('.portrait');
  const toggle = portrait.querySelector('.zoom');
  const lens = portrait.querySelector('.lens');
  const photo = portrait.querySelector('img');
  const detail = photo.cloneNode();
  detail.alt = '';
  lens.append(detail);
  let zoomed = false;
  let x = 0.39;
  let y = 0.69;
  function moveLens(cx, cy) {
    const w = portrait.clientWidth;
    const h = portrait.clientHeight;
    const r = lens.offsetWidth / 2;
    x = Math.min(w - r, Math.max(r, cx)) / w;
    y = Math.min(h - r, Math.max(r, cy)) / h;
    lens.style.left = x * w + 'px';
    lens.style.top = y * h + 'px';
    // The lens is a double-size copy of the same object-fit crop.
    detail.style.width = (2 * w) + 'px';
    detail.style.height = (2 * h) + 'px';
    detail.style.left = (r - 2 * x * w) + 'px';
    detail.style.top = (r - 2 * y * h) + 'px';
  }
  function zoom(on) {
    zoomed = on;
    portrait.classList.toggle('is-zoomed', on);
    toggle.setAttribute('aria-pressed', String(on));
    toggle.querySelector('.zoom-label').textContent = on ? 'Close lens' : 'Magnify photo';
    toggle.setAttribute('aria-label', on ? 'Close lens' : 'Magnify photo');
    if (on) moveLens(x * portrait.clientWidth, y * portrait.clientHeight);
  }
  toggle.hidden = false;
  toggle.addEventListener('click', () => zoom(!zoomed));
  portrait.addEventListener('pointerdown', (event) => {
    if (!zoomed || toggle.contains(event.target)) return;
    portrait.setPointerCapture(event.pointerId);
    toggle.focus({preventScroll: true});
    follow(event);
  });
  function follow(event) {
    const rect = portrait.getBoundingClientRect();
    moveLens(event.clientX - rect.left, event.clientY - rect.top);
  }
  portrait.addEventListener('pointermove', (event) => {
    if (zoomed && portrait.hasPointerCapture(event.pointerId)) follow(event);
  });
  toggle.addEventListener('keydown', (event) => {
    if (!zoomed) return;
    if (event.key === 'Escape') return zoom(false);
    const offset = {ArrowLeft: [-16,0], ArrowRight: [16,0], ArrowUp: [0,-16], ArrowDown: [0,16]}[event.key];
    if (!offset) return;
    event.preventDefault();
    moveLens(x * portrait.clientWidth + offset[0], y * portrait.clientHeight + offset[1]);
  });
  window.addEventListener('resize', () => {
    if (zoomed) moveLens(x * portrait.clientWidth, y * portrait.clientHeight);
  });

  // Use the same held-out counts as the evaluation tables, independent of uploads.
  const study = byId('study');
  const sample = byId('sample');
  const comparison = byId('comparison');
  function showMetrics() {
    const rows = byId(sample.value).querySelectorAll('.evaluation tbody tr');
    const table = document.createElement('table');
    table.className = 'study-table';
    const values = Array.from(rows, (row) => {
      const counts = row.cells[row.cells.length - 1].textContent.replaceAll(',', '').split('/').map(Number);
      const [tn, fp, fn, tp] = counts;
      return [row.cells[0].textContent.split(' (')[0], row.cells[2].textContent,
        row.cells[4].textContent, (tn * 100 / (tn + fp)).toFixed(2) + '%', fn, fp];
    });
    ['Model', 'Accuracy', 'Sensitivity', 'Specificity', 'Missed cases', 'False alarms'].forEach((name, i) => {
      const line = table.insertRow();
      const label = document.createElement('th');
      label.scope = 'row';
      label.textContent = name;
      line.append(label);
      values.forEach((v) => {
        const cell = document.createElement(i ? 'td' : 'th');
        if (!i) cell.scope = 'col';
        cell.textContent = v[i];
        line.append(cell);
      });
    });
    comparison.replaceChildren(table);
  }
  byId('compareLink').addEventListener('click', (e) => {
    if (!study.showModal) return;
    e.preventDefault();
    sample.value = document.querySelector('.perf-panel.active').id;
    showMetrics();
    study.showModal();
  });
  sample.addEventListener('change', showMetrics);
  byId('showFull').addEventListener('click', () => {
    study.close();
    byId(byId(sample.value).getAttribute('aria-labelledby')).click();
  });

  const blend = byId('blend');
  const scanPair = byId('scanPair');
  const button = byId('compareScan');
  function setComparison(on) {
    byId('blendControl').hidden = !on;
    scanPair.classList.toggle('split-view', on);
    button.setAttribute('aria-pressed', String(on));
    button.textContent = on ? 'View side by side' : 'Compare with slider';
    blend.value = 50;
    scanPair.style.setProperty('--split', '50%');
  }
  button.addEventListener('click', () => setComparison(byId('blendControl').hidden));
  blend.addEventListener('input', () => scanPair.style.setProperty('--split', blend.value + '%'));
  new MutationObserver(() => setComparison(false))
    .observe(byId('gradcamOrig'), {attributes:true, attributeFilter:['src']});

  // Close the small-screen menu on Escape or an outside click.
  const menu = byId('mobileNav');
  const trigger = byId('navToggle');
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && menu.classList.contains('open')) {
      trigger.click();
      trigger.focus();
    }
  });
  document.addEventListener('click', (e) => {
    if (menu.classList.contains('open') && !menu.contains(e.target) && !trigger.contains(e.target)) trigger.click();
  });
  const tabs = Array.from(document.querySelectorAll('.tab-btn'));
  tabs.forEach((tab, i) => tab.addEventListener('keydown', (e) => {
    if (!['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) return;
    e.preventDefault();
    const next = e.key === 'Home' ? 0 : e.key === 'End' ? tabs.length - 1 :
      (i + (e.key === 'ArrowLeft' ? -1 : 1) + tabs.length) % tabs.length;
    tabs[next].focus();
    tabs[next].click();
  }));
})();
