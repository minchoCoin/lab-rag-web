const state = {
  dbs: [],
  selectedDb: 'rag_512.db',
  currentPath: null,
  currentPdfRelativePath: '',
  pdfHidden: true,
  theme: 'light',
  searchStartedAt: 0,
  searchTimer: null,
  searchLogFlags: new Set(),
};

const $ = (id) => document.getElementById(id);

function preferredTheme() {
  const saved = localStorage.getItem('rag-theme');
  if (saved === 'light' || saved === 'dark') return saved;
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function applyTheme(theme) {
  state.theme = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.dataset.theme = state.theme;
  const button = $('themeToggle');
  if (button) {
    button.textContent = state.theme === 'dark' ? 'Light' : 'Dark';
    button.setAttribute('aria-pressed', String(state.theme === 'dark'));
  }
}

function toggleTheme() {
  const next = state.theme === 'dark' ? 'light' : 'dark';
  localStorage.setItem('rag-theme', next);
  applyTheme(next);
}

applyTheme(preferredTheme());

function escapeHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#039;');
}

function encodeSegment(segment) {
  try {
    return encodeURIComponent(decodeURIComponent(segment));
  } catch (_) {
    return encodeURIComponent(segment);
  }
}

function encodePath(path) {
  return path.split('/').map(encodeSegment).join('/');
}

function pdfUrl(relativePath) {
  return `/pdf/${encodePath(relativePath)}`;
}

function assetUrl(src, relativePath) {
  if (/^(https?:|data:|\/)/i.test(src)) return src;
  const parts = relativePath.split('/');
  parts.pop();
  const base = parts.map(encodeSegment).join('/');
  const cleaned = src.replace(/^\.\//, '');
  return `/md/${base ? `${base}/` : ''}${encodePath(cleaned)}`;
}

function cleanPptxEscapes(text) {
  return String(text ?? '')
    .replace(/\\([*_{}[\]()#+.!|<>`~:-])/g, '$1')
    .replace(/\\(?=\s)/g, '');
}

function sanitizeHtml(rawHtml) {
  const template = document.createElement('template');
  template.innerHTML = rawHtml;
  const blocked = new Set(['script', 'style', 'iframe', 'object', 'embed', 'link', 'meta', 'base']);
  const walker = document.createTreeWalker(template.content, NodeFilter.SHOW_ELEMENT);
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);

  for (const node of nodes) {
    if (blocked.has(node.tagName.toLowerCase())) {
      node.remove();
      continue;
    }
    for (const attr of [...node.attributes]) {
      const name = attr.name.toLowerCase();
      const value = attr.value.trim().toLowerCase();
      if (name.startsWith('on')) node.removeAttribute(attr.name);
      if ((name === 'href' || name === 'src') && value.startsWith('javascript:')) {
        node.removeAttribute(attr.name);
      }
    }
  }
  return template.innerHTML;
}

function inlineMarkdown(text, relativePath) {
  let html = escapeHtml(cleanPptxEscapes(text));
  html = html.replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_, alt, src) => {
    return `<img src="${assetUrl(src.trim(), relativePath)}" alt="${escapeHtml(alt)}">`;
  });
  html = html.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, href) => {
    const url = /^(https?:|\/)/i.test(href) ? href : assetUrl(href.trim(), relativePath);
    return `<a href="${url}" target="_blank" rel="noreferrer">${escapeHtml(label)}</a>`;
  });
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
  html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  return html;
}

function isTableSeparator(line) {
  return /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);
}

function splitTableRow(line) {
  let value = line.trim();
  if (value.startsWith('|')) value = value.slice(1);
  if (value.endsWith('|')) value = value.slice(0, -1);
  return value.split('|').map((cell) => cell.trim());
}

function renderTable(lines, startIndex, relativePath) {
  const header = splitTableRow(lines[startIndex]);
  const body = [];
  let index = startIndex + 2;

  while (index < lines.length && lines[index].includes('|') && lines[index].trim()) {
    body.push(splitTableRow(lines[index]));
    index += 1;
  }

  const thead = `<thead><tr>${header.map((cell) => `<th>${inlineMarkdown(cell, relativePath)}</th>`).join('')}</tr></thead>`;
  const tbody = `<tbody>${body.map((row) => {
    const cells = header.map((_, idx) => `<td>${inlineMarkdown(row[idx] || '', relativePath)}</td>`).join('');
    return `<tr>${cells}</tr>`;
  }).join('')}</tbody>`;
  return { html: `<div class="table-wrap"><table>${thead}${tbody}</table></div>`, nextIndex: index };
}

function htmlBlockTag(line) {
  const match = /^\s*<([a-zA-Z][\w:-]*)(\s|>|\/)/.exec(line);
  if (!match) return null;
  const tag = match[1].toLowerCase();
  const blockTags = new Set(['table', 'div', 'section', 'article', 'aside', 'figure', 'figcaption', 'details', 'summary', 'ul', 'ol', 'li', 'p', 'pre', 'blockquote']);
  return blockTags.has(tag) ? tag : null;
}

function renderMarkdown(markdown, relativePath) {
  if (state.rawMode) {
    return `<pre class="raw-text">${escapeHtml(markdown)}</pre>`;
  }

  const lines = cleanPptxEscapes(markdown).replace(/\r\n/g, '\n').split('\n');
  const out = [];
  let inCode = false;
  let code = [];
  let inList = false;

  const closeList = () => {
    if (inList) {
      out.push('</ul>');
      inList = false;
    }
  };

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (line.trim().startsWith('```')) {
      if (inCode) {
        out.push(`<pre><code>${escapeHtml(code.join('\n'))}</code></pre>`);
        code = [];
        inCode = false;
      } else {
        closeList();
        inCode = true;
      }
      continue;
    }
    if (inCode) {
      code.push(line);
      continue;
    }

    const trimmed = line.trim();
    if (!trimmed) {
      closeList();
      continue;
    }

    if (i + 1 < lines.length && trimmed.includes('|') && isTableSeparator(lines[i + 1])) {
      closeList();
      const table = renderTable(lines, i, relativePath);
      out.push(table.html);
      i = table.nextIndex - 1;
      continue;
    }

    const blockTag = htmlBlockTag(line);
    if (blockTag) {
      closeList();
      const htmlLines = [line];
      const closeTag = new RegExp(`</${blockTag}>`, 'i');
      while (!closeTag.test(lines[i]) && i + 1 < lines.length) {
        i += 1;
        htmlLines.push(lines[i]);
      }
      out.push(sanitizeHtml(htmlLines.join('\n')));
      continue;
    }

    if (/^\s*<[^>]+>/.test(line)) {
      closeList();
      out.push(sanitizeHtml(line));
      continue;
    }

    const heading = /^(#{1,6})\s+(.+)$/.exec(trimmed);
    if (heading) {
      closeList();
      const level = Math.min(3, heading[1].length);
      out.push(`<h${level}>${inlineMarkdown(heading[2], relativePath)}</h${level}>`);
      continue;
    }

    const bullet = /^[-*+]\s+(.+)$/.exec(trimmed);
    if (bullet) {
      if (!inList) {
        out.push('<ul>');
        inList = true;
      }
      out.push(`<li>${inlineMarkdown(bullet[1], relativePath)}</li>`);
      continue;
    }

    closeList();
    out.push(`<p>${inlineMarkdown(trimmed, relativePath)}</p>`);
  }

  closeList();
  if (inCode) out.push(`<pre><code>${escapeHtml(code.join('\n'))}</code></pre>`);
  return out.join('\n');
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const data = await response.json();
      message = data.detail || message;
    } catch (_) {}
    throw new Error(message);
  }
  return response.json();
}

function setBusy(isBusy) {
  $('askButton').disabled = isBusy;
  $('askButton').textContent = isBusy ? 'Searching' : 'Search';
}

function elapsedSearchSeconds() {
  if (!state.searchStartedAt) return '0.0';
  return ((performance.now() - state.searchStartedAt) / 1000).toFixed(1);
}

function addSearchLog(message) {
  const log = $('searchLog');
  const item = document.createElement('div');
  item.className = 'search-log-item';
  item.textContent = `[${elapsedSearchSeconds()}s] ${message}`;
  log.appendChild(item);
  log.scrollTop = log.scrollHeight;
}

function setSearchStatusText(text) {
  $('searchStatusText').textContent = text;
}

function clearSearchTimer() {
  if (state.searchTimer) {
    clearInterval(state.searchTimer);
    state.searchTimer = null;
  }
}

function updateSearchTimer() {
  setSearchStatusText(`Searching... ${elapsedSearchSeconds()}s`);
  const elapsed = Number(elapsedSearchSeconds());
  if (elapsed >= 1.0 && !state.searchLogFlags.has('backend')) {
    state.searchLogFlags.add('backend');
    addSearchLog('Waiting for backend response');
  }
  if (elapsed >= 5.0 && !state.searchLogFlags.has('codex')) {
    state.searchLogFlags.add('codex');
    addSearchLog('Codex planning or answer generation may still be running');
  }
}

function startSearchProgress(payload) {
  clearSearchTimer();
  state.searchStartedAt = performance.now();
  state.searchLogFlags = new Set();
  $('searchStatus').classList.remove('hidden', 'is-complete', 'is-error');
  $('searchLog').innerHTML = '';
  setSearchStatusText('Searching... 0.0s');

  addSearchLog('Preparing request');
  addSearchLog(`Database: ${payload.db}`);
  addSearchLog(`Search mode: ${payload.mode}`);
  if (payload.query_mode === 'refine') {
    addSearchLog('Refine mode: asking Codex to build a search plan');
  } else {
    addSearchLog('Manual mode: using the entered query');
  }
  if (payload.document_path) {
    addSearchLog('Scope: current PPT only');
  }
  addSearchLog('Running retrieval and answer generation');

  state.searchTimer = setInterval(updateSearchTimer, 100);
}

function finishSearchProgress(ok, data = null, error = null) {
  const elapsed = elapsedSearchSeconds();
  clearSearchTimer();
  const status = $('searchStatus');
  status.classList.toggle('is-complete', ok);
  status.classList.toggle('is-error', !ok);

  if (ok) {
    setSearchStatusText(`Completed in ${elapsed}s`);
    const refinement = data?.refinement;
    if (refinement?.mode === 'refine') {
      if (refinement.status === 'ok') {
        addSearchLog(`Refined query: ${refinement.query || '(empty)'}`);
      } else {
        addSearchLog(refinement.reason || 'Refinement failed; manual search was used');
      }
    }
    addSearchLog(`Retrieved ${(data?.results || []).length} results`);
    addSearchLog(`Completed in ${elapsed}s`);
  } else {
    setSearchStatusText(`Failed after ${elapsed}s`);
    addSearchLog(error?.message || 'Search failed');
  }
}

function formatDate(doc) {
  const parts = [doc.year, doc.month, doc.day].filter((v) => v !== null && v !== undefined);
  return parts.length ? parts.map((v, i) => i === 0 ? v : String(v).padStart(2, '0')).join('-') : 'date unknown';
}

function formatSeminarType(value) {
  const labels = {
    lab_seminar: 'Lab seminar',
    education_seminar: 'Education seminar',
    thesis: 'Thesis',
    other: 'Other',
  };
  return labels[value] || 'uncategorized';
}

async function loadDatabases() {
  const data = await api('/api/databases');
  state.dbs = data.databases;
  const select = $('dbSelect');
  select.innerHTML = '';
  for (const db of state.dbs) {
    const option = document.createElement('option');
    option.value = db.name;
    option.textContent = db.name;
    select.appendChild(option);
  }
  if (state.dbs.some((db) => db.name === state.selectedDb)) {
    select.value = state.selectedDb;
  } else if (state.dbs.length) {
    state.selectedDb = state.dbs[0].name;
    select.value = state.selectedDb;
  }
  updateDbMeta();
}

function updateDbMeta() {
  const db = state.dbs.find((item) => item.name === state.selectedDb);
  if (!db) return;
  $('dbStatus').textContent = db.strategy || 'DB';
  $('dbMeta').textContent = `${db.documents.toLocaleString()} docs / ${db.chunks.toLocaleString()} chunks`;
}

async function loadDocuments() {
  const q = $('docSearch').value.trim();
  const params = new URLSearchParams({ db: state.selectedDb, limit: '250' });
  if (q) params.set('q', q);
  const data = await api(`/api/documents?${params.toString()}`);
  $('docCount').textContent = `${data.total.toLocaleString()} documents`;
  const list = $('docList');
  list.innerHTML = '';
  for (const doc of data.documents) {
    const button = document.createElement('button');
    button.className = `doc-item${state.currentPath === doc.relative_path ? ' active' : ''}`;
    button.type = 'button';
    button.innerHTML = `
      <div class="doc-title">${escapeHtml(doc.title)}</div>
      <div class="doc-meta">${escapeHtml(formatDate(doc))} · ${escapeHtml(doc.presenter || 'unknown')} · ${escapeHtml(formatSeminarType(doc.seminar_type))}</div>
      <div class="doc-meta">${escapeHtml(doc.relative_path)}</div>
    `;
    button.addEventListener('click', () => openDocument(doc.relative_path, doc.title));
    list.appendChild(button);
  }
}

function isCurrentDocumentScopeActive() {
  return Boolean(state.currentPath && !state.pdfHidden);
}

function updateQuestionPlaceholder() {
  $('questionInput').placeholder = isCurrentDocumentScopeActive()
    ? 'Ask a question about the current PPT'
    : 'Ask a question';
}

function setPdfPaneHidden(hidden) {
  state.pdfHidden = hidden;
  $('viewerPane').classList.toggle('is-hidden', hidden);
  $('workbench').classList.toggle('viewer-hidden', hidden);
  $('showPdfButton').classList.toggle('hidden', !hidden);
  updateQuestionPlaceholder();
}

function renderPdf(pdfRelativePath) {
  if (!pdfRelativePath) {
    $('pdfViewer').innerHTML = '<div class="viewer-empty">Select a document on the left to display its PDF.</div>';
    return;
  }
  const src = `${pdfUrl(pdfRelativePath)}#toolbar=1&navpanes=0`;
  $('pdfViewer').innerHTML = `<iframe class="pdf-frame" src="${src}" title="PDF viewer"></iframe>`;
}

async function openDocument(relativePath, title = '') {
  const params = new URLSearchParams({ path: relativePath });
  const data = await api(`/api/pdf?${params.toString()}`);
  state.currentPath = relativePath;
  state.currentPdfRelativePath = data.pdf_relative_path;
  $('viewerTitle').textContent = title || relativePath.split('/').pop();
  $('viewerPath').textContent = data.pdf_relative_path;
  renderPdf(data.pdf_relative_path);
  setPdfPaneHidden(false);
  await loadDocuments();
}

function renderRefinement(refinement) {
  const box = $('refineBox');
  if (!refinement || refinement.mode !== 'refine') {
    box.classList.add('hidden');
    box.innerHTML = '';
    return;
  }

  const filters = refinement.filters || {};
  const activeFilters = Object.entries(filters)
    .filter(([, value]) => value !== null && value !== undefined && value !== '')
    .map(([key, value]) => `${key}: ${value}`)
    .join(', ') || 'none';

  box.classList.remove('hidden');
  box.innerHTML = `
    <div class="refine-title">Refined search</div>
    <div><strong>Query</strong>: ${escapeHtml(refinement.query || '')}</div>
    <div><strong>Search</strong>: ${escapeHtml(refinement.search_mode || '')} · <strong>Top K</strong>: ${escapeHtml(refinement.top_k || '')}</div>
    <div><strong>Filters</strong>: ${escapeHtml(activeFilters)}</div>
    ${refinement.reason ? `<div><strong>Reason</strong>: ${escapeHtml(refinement.reason)}</div>` : ''}
  `;
}

function renderResults(results) {
  const list = $('resultList');
  list.innerHTML = '';
  for (const row of results) {
    const button = document.createElement('button');
    button.className = 'result-item';
    button.type = 'button';
    button.innerHTML = `
      <div class="result-score">${escapeHtml(row.search_type)} · ${Number(row.score).toFixed(4)} · chunk ${row.chunk_index}</div>
      <div class="doc-title">${escapeHtml(row.title)}</div>
      <div class="doc-meta">${escapeHtml(formatDate(row))} · ${escapeHtml(row.presenter || 'unknown')} · ${escapeHtml(formatSeminarType(row.seminar_type))}</div>
      <div class="doc-meta">${escapeHtml(row.snippet)}</div>
    `;
    button.addEventListener('click', () => openDocument(row.relative_path, row.title));
    list.appendChild(button);
  }
}

async function askQuestion() {
  const query = $('questionInput').value.trim();
  if (!query) return;
  setBusy(true);
  $('answerBox').textContent = '';
  $('refineBox').classList.add('hidden');
  $('refineBox').innerHTML = '';
  $('resultList').innerHTML = '';
  let payload = null;
  try {
    payload = {
      db: state.selectedDb,
      query,
      mode: $('modeSelect').value,
      query_mode: $('queryModeSelect').value,
      top_k: Number($('topK').value || 8),
      filters: {},
    };
    if (isCurrentDocumentScopeActive()) {
      payload.document_path = state.currentPath;
    }
    startSearchProgress(payload);
    const data = await api('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    renderRefinement(data.refinement);
    $('answerBox').innerHTML = renderMarkdown(data.answer || '', '');
    renderResults(data.results || []);
    finishSearchProgress(true, data);
  } catch (error) {
    finishSearchProgress(false, null, error);
    $('answerBox').innerHTML = `<span class="error-text">${escapeHtml(error.message)}</span>`;
  } finally {
    setBusy(false);
  }
}

function debounce(fn, wait = 250) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
}

async function init() {
  try {
    await loadDatabases();
    await loadDocuments();
    updateQuestionPlaceholder();
  } catch (error) {
    $('answerBox').innerHTML = `<span class="error-text">${escapeHtml(error.message)}</span>`;
  }

  $('dbSelect').addEventListener('change', async (event) => {
    state.selectedDb = event.target.value;
    updateDbMeta();
    state.currentPath = null;
    state.currentPdfRelativePath = '';
    renderPdf('');
    updateQuestionPlaceholder();
    await loadDocuments();
  });

  $('docSearch').addEventListener('input', debounce(loadDocuments, 250));
  $('askButton').addEventListener('click', askQuestion);
  $('questionInput').addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) askQuestion();
  });
  $('hidePdfButton').addEventListener('click', () => setPdfPaneHidden(true));
  $('showPdfButton').addEventListener('click', () => setPdfPaneHidden(false));
  $('themeToggle').addEventListener('click', toggleTheme);
}

init();
