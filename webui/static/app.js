/**
 * PP-OCR Web Demo — 前端逻辑
 * 包含 OCR 识别 + PP-ChatOCRv4-doc 版面解析
 */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);
const EE = (el, ev, fn) => el.addEventListener(ev, fn);

let currentFile = null;       // File 对象 (OCR tab)
let currentFileData = null;   // base64 data URL
let isPdf = false;

let layoutFile = null;
let layoutFileData = null;

// 多页结果 (OCR)
let pageResults = [];
let currentPageIdx = 0;

EE(document, 'click', (e) => {
  const btn = e.target.closest('.tab-btn');
  if (!btn) return;
  const tabId = btn.dataset.tab;
  $$('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  $$('.tab-panel').forEach(p => p.classList.remove('active'));
  $(`#tab-${tabId}`).classList.add('active');
});

// ── Toast ──
let toastTimer;
function toast(msg) {
  const el = $('#toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 3000);
}

async function checkGpuAvailability() {
  try {
    const res = await fetch('/api/gpu_info');
    const data = await res.json();
    if (data.has_gpu) {
      const gl = $('#gpuLabel');
      if (gl) gl.style.display = 'inline-flex';
      $('#optGpu').checked = true;
      if ($('#layoutGpuLabel')) {
        $('#layoutGpuLabel').style.display = 'inline-flex';
        $('#optLayoutGpu').checked = true;
      }
    }
  } catch(e) {
    console.error('GPU 检测失败:', e);
  }
}

// ── Load models ──
async function loadModels() {
  // OCR 模型下拉框（/api/models）
  fetch('/api/models')
    .then(r => r.json())
    .then(data => {
      const sel = $('#modelSelect');
      if (!sel) return;
      (data.models || []).forEach(m => {
        const opt = document.createElement('option');
        opt.value = m;
        opt.textContent = m;
        sel.appendChild(opt);
      });
    })
    .catch(e => console.error('加载 OCR 模型列表失败:', e));

  // 版面模型下拉框（/api/model_groups）
  fetch('/api/model_groups')
    .then(r => r.json())
    .then(groups => {
      populateSelect('#layoutModelSelect', groups.layout || [], 'PP-DocLayout_plus-L');
    })
    .catch(e => console.error('加载版面模型列表失败:', e));
}

function populateSelect(selector, models, defaultModel) {
  const sel = $(selector);
  if (!sel) return;
  // 保留已有 option（如 "自动选择模型"）
  models.forEach(m => {
    const opt = document.createElement('option');
    opt.value = m.name;
    opt.textContent = m.name + (m.installed ? '' : ' (需下载)');
    opt.dataset.installed = m.installed ? '1' : '0';
    if (m.name === defaultModel && m.installed) {
      opt.selected = true;
    }
    sel.appendChild(opt);
  });
  // 如果没有默认选中已安装的，选第一个已安装的
  if (sel.selectedIndex <= 0) {
    const firstInstalled = sel.querySelector('option[data-installed="1"]');
    if (firstInstalled) firstInstalled.selected = true;
  }
}

const dropZoneOcr = $('#dropZoneOcr');
const fileInputOcr = $('#fileInputOcr');
const previewImgOcr = $('#previewImgOcr');
const pdfInfo = $('#pdfInfo');
const clearBtnOcr = $('#clearBtnOcr');
const ocrBtn = $('#ocrBtn');
const resultCard = $('#resultCard');

EE(dropZoneOcr, 'click', () => fileInputOcr.click());
EE(fileInputOcr, 'change', (e) => handleOcrFile(e.target.files[0]));

EE(dropZoneOcr, 'dragover', (e) => { e.preventDefault(); $('#uploadCard').classList.add('drag-over'); });
EE(dropZoneOcr, 'dragleave', () => $('#uploadCard').classList.remove('drag-over'));
EE(dropZoneOcr, 'drop', (e) => {
  e.preventDefault();
  $('#uploadCard').classList.remove('drag-over');
  handleOcrFile(e.dataTransfer.files[0]);
});

EE(clearBtnOcr, 'click', resetOcr);

function resetOcr() {
  currentFile = null;
  currentFileData = null;
  isPdf = false;
  pageResults = [];
  currentPageIdx = 0;
  fileInputOcr.value = '';
  previewImgOcr.style.display = 'none';
  previewImgOcr.src = '';
  pdfInfo.style.display = 'none';
  pdfInfo.innerHTML = '';
  clearBtnOcr.style.display = 'none';
  ocrBtn.disabled = true;
  resultCard.classList.remove('visible');
  const nt = $('#pageNavTop');
  const nb = $('#pageNavBottom');
  if (nt) nt.style.display = 'none';
  if (nb) nb.style.display = 'none';
}

function handleOcrFile(file) {
  if (!file) return;
  const isImage = file.type.startsWith('image/');
  const isPdfFile = file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf');
  const maxSize = isPdfFile ? 20 * 1024 * 1024 : 10 * 1024 * 1024;
  if (!isImage && !isPdfFile) return toast('请上传图片或 PDF 文件');
  if (file.size > maxSize) return toast(`文件大小不能超过 ${maxSize/1024/1024}MB`);

  resetOcr();
  currentFile = file;
  isPdf = isPdfFile;

  const reader = new FileReader();
  reader.onload = function(e) {
    currentFileData = e.target.result;
    if (isPdfFile) {
      pdfInfo.innerHTML = `
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/>
          <polyline points="14,2 14,8 20,8"/>
          <line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/>
        </svg>
        ${escHtml(file.name)} <span style="font-weight:400;color:#b45309">(${(file.size/1024/1024).toFixed(1)} MB)</span>
      `;
      pdfInfo.style.display = 'inline-flex';
      previewImgOcr.style.display = 'none';
    } else {
      previewImgOcr.src = currentFileData;
      previewImgOcr.style.display = 'block';
      pdfInfo.style.display = 'none';
    }
    clearBtnOcr.style.display = 'inline-flex';
    ocrBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

EE(ocrBtn, 'click', async () => {
  if (!currentFileData) return;
  ocrBtn.disabled = true;
  const tocr = $('#btnTextOcr');
  const socr = $('#btnSpinnerOcr');
  if (tocr) tocr.style.display = 'none';
  if (socr) socr.style.display = 'inline-block';

  try {
    const payload = {
      model: $('#modelSelect').value,
      auto_orient: $('#optOrient').checked,
      auto_unwarp: $('#optUnwarp').checked,
      use_gpu: $('#optGpu').checked,
    };
    if (isPdf) {
      payload.pdf = currentFileData;
    } else {
      payload.image = currentFileData;
    }
    const endpoint = isPdf ? '/api/ocr_pdf' : '/api/ocr';
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!data.success) { toast('识别失败: ' + (data.error || '未知错误')); return; }

    if (isPdf) {
      pageResults = data.pages || [];
      currentPageIdx = 0;
    } else {
      pageResults = [{
        page: 1, results: data.results, count: data.count,
        elapsed_ms: data.elapsed_ms, annotated_image: data.annotated_image,
        structure_image: data.structure_image,
      }];
      currentPageIdx = 0;
    }
    resultCard.dataset.model = data.model;
    resultCard.dataset.totalElapsed = isPdf ? data.total_elapsed_ms : data.elapsed_ms;
    resultCard.dataset.totalPages = pageResults.length;
    resultCard.classList.add('visible');
    renderCurrentPage();
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch(e) {
    toast('请求失败: ' + e.message);
  } finally {
    ocrBtn.disabled = false;
    if (tocr) tocr.style.display = '';
    if (socr) socr.style.display = 'none';
  }
});

function renderCurrentPage() {
  if (pageResults.length === 0) return;
  const p = pageResults[currentPageIdx];
  const totalPages = pageResults.length;
  const totalElapsed = resultCard.dataset.totalElapsed || p.elapsed_ms;
  const modelName = resultCard.dataset.model || '';

  $('#resultMeta').innerHTML = `
    <span>总耗时 <b>${formatTime(Number(totalElapsed))}</b></span>
    ${totalPages > 1 ? `<span>第 <b>${p.page}</b> / <b>${totalPages}</b> 页</span>` : ''}
    <span>检测到 <b>${p.count}</b> 个文本区域</span>
    <span>模型 <b>${modelName}</b></span>
  `;

  $('#resultImage').innerHTML = p.annotated_image
    ? `<img src="data:image/png;base64,${p.annotated_image}" alt="OCR Result — 第${p.page}页" data-page="${currentPageIdx}">`
    : '';
  $('#structureImage').innerHTML = p.structure_image
    ? `<img src="data:image/png;base64,${p.structure_image}" alt="版面结构 — 第${p.page}页" data-page="${currentPageIdx}">`
    : '';

  const list = $('#resultList');
  if (p.results && p.results.length > 0) {
    list.innerHTML = p.results.map((r, i) => `
      <div class="result-item">
        <div class="idx">${i+1}</div>
        <div class="text">${escHtml(r.text)}</div>
        <div class="conf">${(r.confidence*100).toFixed(1)}%</div>
      </div>
    `).join('');
  } else {
    list.innerHTML = '<div class="empty-state">未检测到文本</div>';
  }
  updatePageNav();
}

function updatePageNav() {
  const totalPages = pageResults.length;
  const showNav = totalPages > 1;
  ['Top', 'Bottom'].forEach(pos => {
    const nav = $('#pageNav' + pos);
    const prev = $('#prevPage' + pos);
    const next = $('#nextPage' + pos);
    const indicator = $('#pageIndicator' + pos);
    if (!nav || !indicator) return;
    nav.style.display = showNav ? 'flex' : 'none';
    if (!showNav) return;
    indicator.textContent = `${currentPageIdx + 1} / ${totalPages}`;
    if (prev) prev.disabled = currentPageIdx <= 0;
    if (next) next.disabled = currentPageIdx >= totalPages - 1;
  });
}

function goToPage(idx) {
  if (idx < 0 || idx >= pageResults.length) return;
  currentPageIdx = idx;
  renderCurrentPage();
  resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

EE($('#prevPageTop'), 'click', () => goToPage(currentPageIdx - 1));
EE($('#nextPageTop'), 'click', () => goToPage(currentPageIdx + 1));
EE($('#prevPageBottom'), 'click', () => goToPage(currentPageIdx - 1));
EE($('#nextPageBottom'), 'click', () => goToPage(currentPageIdx + 1));

EE(document, 'keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;
  if (document.querySelector('.viewer-overlay.active')) return;
  if (!resultCard.classList.contains('visible')) return;
  if (pageResults.length <= 1) return;
  if (e.key === 'ArrowLeft') { e.preventDefault(); goToPage(currentPageIdx - 1); }
  if (e.key === 'ArrowRight') { e.preventDefault(); goToPage(currentPageIdx + 1); }
});

// ══════════════════════════════════════════
//  Tab 2: 版面解析
// ══════════════════════════════════════════

const dropZoneLayout = $('#dropZoneLayout');
const fileInputLayout = $('#fileInputLayout');
const previewImgLayout = $('#previewImgLayout');
const layoutPdfInfo = $('#layoutPdfInfo');
const clearBtnLayout = $('#clearBtnLayout');
const layoutBtn = $('#layoutBtn');
const layoutResultCard = $('#layoutResultCard');
const layoutExportActions = $('#layoutExportActions');
let layoutIsPdf = false;

EE(dropZoneLayout, 'click', () => fileInputLayout.click());
EE(fileInputLayout, 'change', (e) => handleLayoutFile(e.target.files[0]));

EE(dropZoneLayout, 'dragover', (e) => { e.preventDefault(); $('#layoutUploadCard').classList.add('drag-over'); });
EE(dropZoneLayout, 'dragleave', () => $('#layoutUploadCard').classList.remove('drag-over'));
EE(dropZoneLayout, 'drop', (e) => {
  e.preventDefault();
  $('#layoutUploadCard').classList.remove('drag-over');
  handleLayoutFile(e.dataTransfer.files[0]);
});

EE(clearBtnLayout, 'click', resetLayout);

function resetLayout() {
  layoutFile = null;
  layoutFileData = null;
  layoutIsPdf = false;
  fileInputLayout.value = '';
  previewImgLayout.style.display = 'none';
  previewImgLayout.src = '';
  layoutPdfInfo.style.display = 'none';
  layoutPdfInfo.innerHTML = '';
  clearBtnLayout.style.display = 'none';
  layoutBtn.disabled = true;
  layoutResultCard.classList.remove('visible');
  if (layoutExportActions) layoutExportActions.style.display = 'none';
}

function handleLayoutFile(file) {
  if (!file) return;

  const isImage = file.type.startsWith('image/');
  const isPdf = file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf');
  if (!isImage && !isPdf) return toast('请上传图片或 PDF 文件');
  if (file.size > 20 * 1024 * 1024) return toast('文件大小不能超过 20MB');

  resetLayout();
  layoutFile = file;
  layoutIsPdf = isPdf;

  const reader = new FileReader();
  reader.onload = function(e) {
    layoutFileData = e.target.result;

    if (isPdf) {
      // PDF：显示文件名
      layoutPdfInfo.innerHTML = `
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:20px;height:20px;flex-shrink:0">
          <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/>
          <polyline points="14,2 14,8 20,8"/>
        </svg>
        ${escHtml(file.name)} <span style="font-weight:400;color:#b45309">(${(file.size/1024/1024).toFixed(1)} MB)</span>
      `;
      layoutPdfInfo.style.display = 'inline-flex';
      previewImgLayout.style.display = 'none';
    } else {
      // 图片预览
      previewImgLayout.src = layoutFileData;
      previewImgLayout.style.display = 'block';
      layoutPdfInfo.style.display = 'none';
    }
    clearBtnLayout.style.display = 'inline-flex';
    layoutBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

EE(layoutBtn, 'click', async () => {
  if (!layoutFileData) return;
  layoutBtn.disabled = true;
  const txtEl = $('#btnTextLayout');
  const spinEl = $('#btnSpinnerLayout');
  if (txtEl) txtEl.style.display = 'none';
  if (spinEl) spinEl.style.display = 'inline-block';

  try {

    const tableOpt = $('#optLayoutTable').checked;
    const sealOpt = $('#optLayoutSeal').checked;
    const layoutModel = $('#layoutModelSelect').value;
    const gpuOpt = $('#optLayoutGpu').checked;

    let data;
    if (layoutIsPdf) {
      // PDF → 多页版面解析
      const res = await fetch('/api/layout_parse_pdf', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pdf: layoutFileData, use_table: tableOpt, use_seal: sealOpt, layout_model: layoutModel, use_gpu: gpuOpt }),
      });
      data = await res.json();
      if (!data.success) { toast('解析失败: ' + (data.error || '未知错误')); return; }

      // 多页结果：汇总
      let allTexts = [], allTables = [], allSeals = [];
      let allLayoutImages = [];
      let totalTextCount = 0, totalTableCount = 0, totalSealCount = 0;
      (data.pages || []).forEach(p => {
        const pageTexts = (p.parsing_res_list || []).filter(
          item => String(item.block_label || '').toLowerCase() !== 'table'
        );
        const htmlTables = (p.table_html_list || []).filter(Boolean);
        const pageTables = htmlTables.length > 0
          ? htmlTables
          : (p.table_text_list || []).filter(Boolean);
        totalTextCount += pageTexts.length;
        totalTableCount += pageTables.length;
        totalSealCount += (p.seal_res_list || []).length;
        allTexts.push(...pageTexts);
        allTables.push(...pageTables);
        allSeals.push(...(p.seal_res_list || []));
        if (p.layout_image) allLayoutImages.push(p.layout_image);
      });

      layoutResultCard.classList.add('visible');
      $('#layoutResultMeta').innerHTML = `
        <span>总耗时 <b>${formatTime(data.total_elapsed_ms)}</b></span>
        <span>共 <b>${data.total_pages}</b> 页</span>
        <span>文本区 <b>${totalTextCount}</b></span>
        <span>表格 <b>${totalTableCount}</b></span>
        <span>印章 <b>${totalSealCount}</b></span>
      `;

      // 版面检测图（显示第一页）
      $('#layoutImage').innerHTML = allLayoutImages.length > 0
        ? `<img src="data:image/png;base64,${allLayoutImages[0]}" alt="版面解析结果 — 第1页">`
        : '';

      renderLayoutResults(allTexts, allTables, allSeals, totalTextCount, totalTableCount, totalSealCount);
    } else {
      // 单张图片
      const res = await fetch('/api/layout_parse', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: layoutFileData, use_table: tableOpt, use_seal: sealOpt, layout_model: layoutModel, use_gpu: gpuOpt }),
      });
      data = await res.json();
      if (!data.success) { toast('解析失败: ' + (data.error || '未知错误')); return; }

      layoutResultCard.classList.add('visible');
      const visibleTexts = (data.parsing_res_list || []).filter(
        item => String(item.block_label || '').toLowerCase() !== 'table'
      );
      const htmlTables = (data.table_html_list || []).filter(Boolean);
      const visibleTables = htmlTables.length > 0
        ? htmlTables
        : (data.table_text_list || []).filter(Boolean);
      const textCount = visibleTexts.length;
      const tableCount = visibleTables.length;
      const sealCount = data.seal_res_list.length;
      $('#layoutResultMeta').innerHTML = `
        <span>耗时 <b>${formatTime(data.elapsed_ms)}</b></span>
        <span>文本区 <b>${textCount}</b></span>
        <span>表格 <b>${tableCount}</b></span>
        <span>印章 <b>${sealCount}</b></span>
      `;

      $('#layoutImage').innerHTML = data.layout_image
        ? `<img src="data:image/png;base64,${data.layout_image}" alt="版面解析结果">`
        : '';

      renderLayoutResults(visibleTexts, visibleTables, data.seal_res_list, textCount, tableCount, sealCount);
    }

    if (layoutExportActions) {
      layoutExportActions.style.display = layoutIsPdf ? 'flex' : 'none';
    }
    layoutResultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });

  } catch(e) {
    toast('请求失败: ' + e.message);
  } finally {
    layoutBtn.disabled = false;
    const txtEl2 = $('#btnTextLayout');
    const spinEl2 = $('#btnSpinnerLayout');
    if (txtEl2) txtEl2.style.display = '';
    if (spinEl2) spinEl2.style.display = 'none';
  }
});

// ── PDF 导出：服务端生成附件，浏览器直接保存 ──

function exportBaseName() {
  const original = layoutFile?.name || 'ppstructure_result.pdf';
  return original.replace(/\.[^/.]+$/, '') || 'ppstructure_result';
}

function responseFilename(response, fallback) {
  const disposition = response.headers.get('Content-Disposition') || '';
  const utf8Name = disposition.match(/filename\*=UTF-8''([^;]+)/i);
  if (utf8Name) {
    try { return decodeURIComponent(utf8Name[1]); } catch (_) {}
  }
  const plainName = disposition.match(/filename="?([^";]+)"?/i);
  return plainName ? plainName[1] : fallback;
}

function saveBrowserDownload(blob, filename) {
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = objectUrl;
  link.download = filename;
  link.style.display = 'none';
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

async function downloadLayoutExport(kind, button) {
  if (!layoutIsPdf || !layoutFileData) {
    toast('请先上传并解析 PDF 文件');
    return;
  }

  const endpoints = {
    word: '/api/pdf_to_word',
    markdown: '/api/pdf_to_md',
    all: '/api/pdf_to_all',
  };
  const stem = exportBaseName();
  const requestedName = kind === 'word'
    ? `${stem}.docx`
    : kind === 'markdown' ? `${stem}.md` : stem;
  const fallbackName = kind === 'word'
    ? `${stem}.docx`
    : kind === 'markdown' ? `${stem}_markdown.zip` : `${stem}_all.zip`;
  const exportButtons = $$('#layoutExportActions button');
  const originalText = button.textContent;

  exportButtons.forEach(item => { item.disabled = true; });
  button.textContent = '正在生成…';

  try {
    const response = await fetch(endpoints[kind], {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        pdf: layoutFileData,
        filename: requestedName,
        use_table: $('#optLayoutTable').checked,
        use_seal: $('#optLayoutSeal').checked,
        layout_model: $('#layoutModelSelect').value,
        use_gpu: $('#optLayoutGpu').checked,
      }),
    });

    if (!response.ok) {
      let message = `导出失败（HTTP ${response.status}）`;
      try {
        const errorData = await response.json();
        message = errorData.error || message;
      } catch (_) {}
      throw new Error(message);
    }

    const blob = await response.blob();
    const filename = responseFilename(response, fallbackName);
    saveBrowserDownload(blob, filename);

    const elapsed = Number(response.headers.get('X-Elapsed-Ms') || 0);
    toast(`已交给浏览器下载${elapsed ? `，耗时 ${formatTime(elapsed)}` : ''}`);
  } catch (error) {
    toast(error.message || '导出失败');
  } finally {
    button.textContent = originalText;
    exportButtons.forEach(item => { item.disabled = false; });
  }
}

EE($('#exportWordBtn'), 'click', (event) => {
  downloadLayoutExport('word', event.currentTarget);
});
EE($('#exportMarkdownBtn'), 'click', (event) => {
  downloadLayoutExport('markdown', event.currentTarget);
});
EE($('#exportAllBtn'), 'click', (event) => {
  downloadLayoutExport('all', event.currentTarget);
});

// ── 版面解析结果渲染 ──

function renderSafeTable(value) {
  const source = String(value ?? '');
  const tableMatch = source.match(/<table\b[\s\S]*?<\/table>/i);
  if (!tableMatch) {
    const fallback = source
      .replace(/^\s*\*{0,2}TABLE\*{0,2}\s*/i, '')
      .trim();
    return `<pre class="table-raw">${escHtml(fallback || '（空表格）')}</pre>`;
  }

  const parsed = new DOMParser().parseFromString(tableMatch[0], 'text/html');
  const sourceTable = parsed.querySelector('table');
  if (!sourceTable) {
    return '<div class="empty-state">无法解析表格</div>';
  }

  // 不直接注入模型输出，只重建允许的 table/tr/th/td 标签和跨度属性。
  const safeTable = document.createElement('table');
  const body = document.createElement('tbody');
  sourceTable.querySelectorAll('tr').forEach(sourceRow => {
    const row = document.createElement('tr');
    Array.from(sourceRow.children).forEach(sourceCell => {
      const tag = sourceCell.tagName.toLowerCase();
      if (tag !== 'td' && tag !== 'th') return;
      const cell = document.createElement(tag);
      const cleanContent = sourceCell.cloneNode(true);
      cleanContent.querySelectorAll('script,style,template,noscript').forEach(
        element => element.remove()
      );
      cell.textContent = cleanContent.textContent.replace(/\s+/g, ' ').trim();
      ['rowspan', 'colspan'].forEach(attribute => {
        const span = Number.parseInt(sourceCell.getAttribute(attribute), 10);
        if (Number.isInteger(span) && span > 1 && span <= 100) {
          cell.setAttribute(attribute, String(span));
        }
      });
      row.appendChild(cell);
    });
    if (row.children.length > 0) body.appendChild(row);
  });

  if (body.children.length === 0) {
    return '<div class="empty-state">表格中没有可显示的单元格</div>';
  }
  safeTable.appendChild(body);
  return `<div class="table-scroll">${safeTable.outerHTML}</div>`;
}

function renderLayoutResults(texts, tables, seals, textCount, tableCount, sealCount) {
  const textList = $('#layoutTextList');
  if (textCount > 0) {
    textList.innerHTML = texts.map((r, i) => `
      <div class="result-item">
        <div class="idx tag-${r.block_label}">${i+1}</div>
        <div class="text">
          <span class="label-tag label-${r.block_label}">${r.block_label.toUpperCase()}</span>
          ${r.image_src
            ? `<br><img src="${r.image_src}" style="max-width:100%;max-height:300px;border:1px solid #ddd;border-radius:6px;margin-top:6px;" alt="${r.block_label}" />`
            : escHtml(r.block_content) || '(空)'}
        </div>
      </div>
    `).join('');
  } else {
    textList.innerHTML = '<div class="empty-state">未检测到文本区域</div>';
  }

  const tableList = $('#layoutTableList');
  if (tableCount > 0) {
    tableList.innerHTML = tables.map((table, i) => `
      <div class="result-item table-item">
        <div class="idx">${i+1}</div>
        <div class="text table-preview">${renderSafeTable(table)}</div>
      </div>
    `).join('');
  } else {
    tableList.innerHTML = '<div class="empty-state">未检测到表格</div>';
  }

  const sealList = $('#layoutSealList');
  if (sealCount > 0) {
    sealList.innerHTML = seals.map((r, i) => `
      <div class="result-item">
        <div class="idx">${i+1}</div>
        <div class="text">印章文字: ${escHtml((r.seal_texts || []).join(' ')) || '(空)'}</div>
      </div>
    `).join('');
  } else {
    sealList.innerHTML = '<div class="empty-state">未检测到印章</div>';
  }
}

// ══════════════════════════════════════════
//  共用工具函数
// ══════════════════════════════════════════

function formatTime(ms) {
  if (ms < 1000) return `${ms}ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)}s`;
  const m = Math.floor(ms / 60000);
  const s = Math.round((ms % 60000) / 1000);
  return `${m}分${s}秒`;
}

function escHtml(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

// ══════════════════════════════════════════
//  图片查看器
// ══════════════════════════════════════════

function initImageViewer() {
  const overlay = document.createElement('div');
  overlay.className = 'viewer-overlay';
  overlay.innerHTML = `
    <button class="viewer-close" title="关闭 (Esc)">&times;</button>
    <button class="viewer-nav viewer-nav-prev" id="viewerPrev" title="上一页 (←)">◂</button>
    <button class="viewer-nav viewer-nav-next" id="viewerNext" title="下一页 (→)">▸</button>
    <img src="" alt="">
    <div class="viewer-page-info" id="viewerPageInfo"></div>
    <div class="viewer-hint">🖱 滚轮缩放 &nbsp;|&nbsp; 拖拽平移 &nbsp;|&nbsp; ← → 翻页 &nbsp;|&nbsp; ↑ 切换视图 &nbsp;|&nbsp; ESC 关闭</div>
    <div class="viewer-toolbar">
      <button class="viewer-zoomin">+ 放大</button>
      <button class="viewer-zoomout">− 缩小</button>
      <button class="viewer-reset">1:1</button>
      <button class="viewer-toggle" id="viewerToggle" title="切换标注图 / 结构图 (↑)" style="display:none">切换</button>
    </div>
  `;
  document.body.appendChild(overlay);

  const img = overlay.querySelector('img');
  const closeBtn = overlay.querySelector('.viewer-close');
  const prevBtn = $('#viewerPrev');
  const nextBtn = $('#viewerNext');
  const pageInfo = $('#viewerPageInfo');

  let viewerImagesAnno = [];
  let viewerImagesStruct = [];
  let viewerImages = [];
  let viewerPageIdx = 0;
  let viewerType = 'annotated';
  let hasBothTypes = false;

  const toggleBtn = $('#viewerToggle');
  let scale = 1, panX = 0, panY = 0, dragging = false, lastX = 0, lastY = 0;

  function applyTransform() {
    img.style.setProperty('--zoom', scale);
    img.style.transform = `scale(${scale}) translate(${panX / scale}px, ${panY / scale}px)`;
  }

  function resetView() {
    scale = 1; panX = 0; panY = 0;
    applyTransform();
  }

  function showImage(idx) {
    if (idx < 0 || idx >= viewerImages.length) return;
    viewerPageIdx = idx;
    img.src = viewerImages[idx];
    resetView();
    updateViewerNav();
    if (currentPageIdx !== idx) {
      currentPageIdx = idx;
      updatePageNav();
    }
  }

  function updateViewerNav() {
    const total = viewerImages.length;
    const showNav = total > 1;
    prevBtn.style.display = showNav ? 'flex' : 'none';
    nextBtn.style.display = showNav ? 'flex' : 'none';
    prevBtn.disabled = viewerPageIdx <= 0;
    nextBtn.disabled = viewerPageIdx >= total - 1;
    pageInfo.textContent = showNav ? `${viewerPageIdx + 1} / ${total}` : '';
    toggleBtn.style.display = hasBothTypes ? 'inline-flex' : 'none';
    toggleBtn.textContent = viewerType === 'annotated' ? '切换: 结构' : '切换: 标注';
  }

  function toggleViewerMode() {
    if (!hasBothTypes) return;
    viewerType = viewerType === 'annotated' ? 'structure' : 'annotated';
    viewerImages = viewerType === 'annotated' ? viewerImagesAnno : viewerImagesStruct;
    if (viewerPageIdx >= viewerImages.length) viewerPageIdx = viewerImages.length - 1;
    img.src = viewerImages[viewerPageIdx];
    resetView();
    updateViewerNav();
  }

  function openViewer(annoImages, structImages, startIdx, type) {
    viewerImagesAnno = annoImages;
    viewerImagesStruct = structImages;
    hasBothTypes = annoImages.length > 0 && structImages.length > 0;
    viewerType = type;
    viewerImages = type === 'annotated' ? annoImages : structImages;
    viewerPageIdx = startIdx;
    showImage(startIdx);
    overlay.classList.add('active');
    document.body.style.overflow = 'hidden';
  }

  function closeViewer() {
    overlay.classList.remove('active');
    document.body.style.overflow = '';
    if (pageResults.length > 1) renderCurrentPage();
  }

  EE(resultCard, 'click', (e) => {
    const target = e.target.closest('.result-image img');
    if (!target || !target.src) return;
    const parentDiv = target.closest('.result-image');
    const type = parentDiv.id === 'structureImage' ? 'structure' : 'annotated';
    const annoImages = [], structImages = [];
    pageResults.forEach(p => {
      if (p.annotated_image) annoImages.push(`data:image/png;base64,${p.annotated_image}`);
      if (p.structure_image) structImages.push(`data:image/png;base64,${p.structure_image}`);
    });
    const pageFromData = parseInt(target.dataset.page);
    const startIdx = !isNaN(pageFromData) ? pageFromData : currentPageIdx;
    openViewer(annoImages, structImages, startIdx, type);
  });

  // 版面解析标签页的图片点击查看（layoutResultCard）
  // 收集当前页面中所有版面图片，支持多页导航
  const _layoutImages = [];
  const _collectLayoutImgs = () => {
    _layoutImages.length = 0;
    layoutResultCard.querySelectorAll('#layoutImage img, .result-image img').forEach(i => _layoutImages.push(i.src));
  };

  EE(layoutResultCard, 'click', (e) => {
    const img = e.target.closest('#layoutImage img, .result-image img');
    if (!img || !img.src) return;
    _collectLayoutImgs();
    const startIdx = _layoutImages.indexOf(img.src);
    if (_layoutImages.length > 0) {
      openViewer([..._layoutImages], [], startIdx >= 0 ? startIdx : 0, 'annotated');
    }
  });

  EE(closeBtn, 'click', closeViewer);
  EE(overlay, 'click', (e) => { if (e.target === overlay) closeViewer(); });
  EE(toggleBtn, 'click', toggleViewerMode);
  EE(prevBtn, 'click', () => showImage(viewerPageIdx - 1));
  EE(nextBtn, 'click', () => showImage(viewerPageIdx + 1));

  EE(document, 'keydown', (e) => {
    if (!overlay.classList.contains('active')) return;
    if (e.key === 'Escape') { closeViewer(); return; }
    if (e.key === 'ArrowUp') { e.preventDefault(); toggleViewerMode(); return; }
    if (viewerImages.length > 1) {
      if (e.key === 'ArrowLeft') { e.preventDefault(); showImage(viewerPageIdx - 1); }
      if (e.key === 'ArrowRight') { e.preventDefault(); showImage(viewerPageIdx + 1); }
    }
  });

  EE(overlay, 'wheel', (e) => {
    if (!overlay.classList.contains('active')) return;
    e.preventDefault();
    const delta = e.deltaY > 0 ? -0.1 : 0.1;
    scale = Math.max(0.2, Math.min(5, scale + delta));
    applyTransform();
  }, { passive: false });

  EE(img, 'mousedown', (e) => {
    if (!overlay.classList.contains('active')) return;
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    img.classList.add('grabbing');
  });
  EE(window, 'mousemove', (e) => {
    if (!dragging) return;
    panX += e.clientX - lastX;
    panY += e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    applyTransform();
  });
  EE(window, 'mouseup', () => {
    dragging = false;
    img.classList.remove('grabbing');
  });

  EE(overlay.querySelector('.viewer-zoomin'), 'click', () => { scale = Math.min(5, scale + 0.2); applyTransform(); });
  EE(overlay.querySelector('.viewer-zoomout'), 'click', () => { scale = Math.max(0.2, scale - 0.2); applyTransform(); });
  EE(overlay.querySelector('.viewer-reset'), 'click', resetView);
}

// ══════════════════════════════════════════
//  初始化
// ══════════════════════════════════════════

checkGpuAvailability();
loadModels();
initImageViewer();
