'use strict';

// ── Config ────────────────────────────────────────────────────────────────────
// When served via nginx proxy (docker), /api/ routes to the FastAPI service.
// For local dev (file:// or a simple HTTP server), set the full base URL.
const API_BASE = window.location.protocol === 'file:'
  ? 'http://localhost:8000'
  : '';

const PAGE_SIZE = 20;

// ── State ─────────────────────────────────────────────────────────────────────
let currentQuery = '';
let currentPage  = 1;
let totalCandidates = 0;

// ── DOM refs ──────────────────────────────────────────────────────────────────
const form       = document.getElementById('search-form');
const input      = document.getElementById('query-input');
const container  = document.getElementById('results-container');
const quBar      = document.getElementById('qu-bar');
const statusBar  = document.getElementById('status-bar');
const degraded   = document.getElementById('degraded-banner');
const pagination = document.getElementById('pagination');
const prevBtn    = document.getElementById('prev-btn');
const nextBtn    = document.getElementById('next-btn');
const pageInfo   = document.getElementById('page-info');

// ── Search ────────────────────────────────────────────────────────────────────
form.addEventListener('submit', e => {
  e.preventDefault();
  const q = input.value.trim();
  if (!q) return;
  currentQuery = q;
  currentPage  = 1;
  runSearch();
});

prevBtn.addEventListener('click', () => { currentPage--; runSearch(); });
nextBtn.addEventListener('click', () => { currentPage++; runSearch(); });

async function runSearch() {
  showLoading();

  const body = {
    query: currentQuery,
    page:  currentPage,
    size:  PAGE_SIZE,
  };

  try {
    const resp = await fetch(`${API_BASE}/api/v1/search`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ error: { message: resp.statusText } }));
      showError(err.error?.message || `HTTP ${resp.status}`);
      return;
    }

    const data = await resp.json();
    render(data);
  } catch (err) {
    showError(`Could not reach the API at ${API_BASE}. Is the server running?`);
  }
}

// ── Render ────────────────────────────────────────────────────────────────────
function render(data) {
  totalCandidates = data.total_candidates || 0;

  renderQuBar(data.query_understanding);
  renderDegraded(data.degraded, data.degradation_reason);
  renderStatusBar(data);
  renderResults(data.results || []);
  renderPagination(data.page, data.size);
}

function renderQuBar(qu) {
  if (!qu) { quBar.classList.add('hidden'); return; }

  const parts = [];
  if (qu.category)
    parts.push(`<span class="badge badge-category">&#128269; ${esc(qu.category)}</span>`);
  if (qu.brand)
    parts.push(`<span class="badge badge-brand">&#127981; ${esc(qu.brand)}</span>`);
  if (qu.filters) {
    const { price_min, price_max } = qu.filters;
    if (price_min !== null && price_max !== null)
      parts.push(`<span class="badge badge-price">&#8377; ${fmt(price_min)} – ${fmt(price_max)}</span>`);
    else if (price_max !== null)
      parts.push(`<span class="badge badge-price">&#8377; under ${fmt(price_max)}</span>`);
    else if (price_min !== null)
      parts.push(`<span class="badge badge-price">&#8377; above ${fmt(price_min)}</span>`);
  }
  if (qu.attributes) {
    for (const [k, v] of Object.entries(qu.attributes))
      parts.push(`<span class="badge badge-attr">${esc(v)}</span>`);
  }

  if (parts.length === 0) { quBar.classList.add('hidden'); return; }

  quBar.innerHTML = `<span class="qu-label">Detected:</span>` + parts.join('');
  quBar.classList.remove('hidden');
}

function renderDegraded(isDegraded, reason) {
  if (!isDegraded) { degraded.classList.add('hidden'); return; }
  degraded.textContent = `Degraded mode: ${reason || 'partial results'} — some ranking signals unavailable.`;
  degraded.classList.remove('hidden');
}

function renderStatusBar(data) {
  const lat = data.stage_latency_ms || {};
  const items = [
    ['Total', lat.total],
    ['Retrieval', lat.retrieval],
    ['Features', lat.features],
    ['LTR', lat.ltr],
    ['Rerank', lat.rerank],
  ]
    .filter(([, v]) => v != null && v > 0)
    .map(([label, v]) =>
      `<span class="latency-item">
         <span class="latency-label">${label}</span>
         <span class="latency-value">${v.toFixed(0)}ms</span>
       </span>`
    ).join('');

  const count = totalCandidates
    ? `<span>${totalCandidates} candidates retrieved</span>`
    : '';

  statusBar.innerHTML = count + items;
  statusBar.classList.remove('hidden');
}

function renderResults(results) {
  if (!results.length) {
    container.innerHTML = `<div class="no-results">No results found for <strong>${esc(currentQuery)}</strong>.</div>`;
    return;
  }

  const cards = results.map(r => {
    const stars = r.rating != null
      ? `<span class="meta-rating">${'★'.repeat(Math.round(r.rating))}${'☆'.repeat(5 - Math.round(r.rating))} ${r.rating.toFixed(1)}</span>`
      : '';
    const stock = r.in_stock === false
      ? `<span class="meta-stock-out">Out of stock</span>`
      : '';
    const topClass = r.rank <= 3 ? 'top3' : '';

    return `
      <div class="product-card">
        <div class="rank-badge ${topClass}">${r.rank}</div>
        <div class="card-body">
          <div class="product-title" title="${esc(r.title)}">${esc(r.title)}</div>
          <div class="product-meta">
            ${r.brand ? `<span class="meta-brand">${esc(r.brand)}</span>` : ''}
            ${r.category ? `<span class="meta-cat">${esc(r.category)}</span>` : ''}
            ${stars}
            ${stock}
          </div>
        </div>
        <div>
          <div class="card-price">&#8377;${fmt(r.price)}</div>
          <div class="card-score">score ${r.score?.toFixed(3) ?? '–'}</div>
        </div>
      </div>`;
  }).join('');

  container.innerHTML = `<div class="results-grid">${cards}</div>`;
}

function renderPagination(page, size) {
  const totalPages = Math.ceil(totalCandidates / size) || 1;
  if (totalPages <= 1) { pagination.classList.add('hidden'); return; }

  prevBtn.disabled = page <= 1;
  nextBtn.disabled = page >= totalPages;
  pageInfo.textContent = `Page ${page} of ${totalPages}`;
  pagination.classList.remove('hidden');
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function showLoading() {
  container.innerHTML = `<div class="loading"><div class="spinner"></div><br>Searching…</div>`;
  quBar.classList.add('hidden');
  statusBar.classList.add('hidden');
  degraded.classList.add('hidden');
  pagination.classList.add('hidden');
}

function showError(msg) {
  container.innerHTML = `<div class="error-box">&#9888; ${esc(msg)}</div>`;
  statusBar.classList.add('hidden');
  quBar.classList.add('hidden');
  pagination.classList.add('hidden');
}

function esc(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmt(n) {
  return Number(n).toLocaleString('en-IN');
}
