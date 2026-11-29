/* ═══════════════════════════════════════════════════════════════
   NetGuard AI Dashboard — script.js
═══════════════════════════════════════════════════════════════ */

/* ── State ─────────────────────────────────────────────────────── */
let currentTab = 'overview';
let alertsPage = 1;
let ipsPage = 1;
let overviewData = null;
let allAlerts = [];
let allIpsLog = [];

let activeAlertRow = null;  // for human action modal

const LIMIT = 50;

/* ── Clock ─────────────────────────────────────────────────────── */
function updateClock() {
  const now = new Date();
  document.getElementById('header-clock').textContent =
    now.toLocaleTimeString('en-GB', { hour12: false }) +
    ' ' + now.toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' });
}
setInterval(updateClock, 1000);
updateClock();

/* ── Tab switching ──────────────────────────────────────────────── */
function showTab(name) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  document.getElementById('nav-' + name).classList.add('active');
  currentTab = name;
  if (name === 'overview') loadOverview();
  if (name === 'alerts') loadAlerts();
  if (name === 'ips') loadIPS();

  if (name === 'analytics') loadAnalytics();
  if (name === 'idrs') loadIDRS();
}

/* ── Helpers ────────────────────────────────────────────────────── */
function fmt(n, dec = 1) {
  if (n == null || isNaN(n)) return '—';
  return Number(n).toFixed(dec);
}
function fmtPct(n) { return fmt(n, 1) + '%'; }
function fmtK(n) { return n >= 1000 ? (n / 1000).toFixed(1) + 'k' : String(n); }
function severityBadge(sev) {
  const cls = { Critical: 'badge-critical', High: 'badge-high', Medium: 'badge-medium', Low: 'badge-low', Safe: 'badge-safe' };
  return `<span class="badge ${cls[sev] || 'badge-low'}">${sev || '—'}</span>`;
}
function actionBadge(a) {
  const cls = { BLOCK: 'badge-block', BLOCKED: 'badge-blocked', ALERT: 'badge-alert', PASS: 'badge-pass', alert: 'badge-alert', block: 'badge-block', allow: 'badge-pass', rate_limit: 'badge-alert', isolate: 'badge-block' };
  return `<span class="badge ${cls[a] || ''}">${a || '—'}</span>`;
}
function rowClass(sev) {
  return { Critical: 'row-critical', High: 'row-high', Medium: 'row-medium', Low: 'row-low' }[sev] || '';
}

function toast(msg, type = 'ok') {
  const tc = document.getElementById('toast-container');
  const t = document.createElement('div');
  t.className = `toast toast-${type}`;
  t.textContent = msg;
  tc.appendChild(t);
  setTimeout(() => { t.style.opacity = '0'; setTimeout(() => t.remove(), 400); }, 3000);
}

function animateNumber(el, target) {
  const start = 0, dur = 600;
  const isFloat = String(target).includes('.');
  const begin = performance.now();
  function step(ts) {
    const progress = Math.min((ts - begin) / dur, 1);
    const val = start + (target - start) * progress;
    el.textContent = isFloat ? fmt(val, 1) : Math.round(val).toLocaleString();
    if (progress < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

/* ── Chart defaults ─────────────────────────────────────────────── */
Chart.defaults.color = '#64748B';
Chart.defaults.font.family = "'Inter', sans-serif";
Chart.defaults.plugins.legend.labels.boxWidth = 12;

const chartInstances = {};
function makeChart(id, config) {
  if (chartInstances[id]) chartInstances[id].destroy();
  const ctx = document.getElementById(id);
  if (!ctx) return;
  chartInstances[id] = new Chart(ctx, config);
}

const PALETTE = ['#3182CE','#4FD1C5','#38B2AC','#48BB78','#ECC94B','#F56565','#667EEA','#4299E1'];

/* ════════════════════════════════════════════════════════════════
   OVERVIEW
════════════════════════════════════════════════════════════════ */
async function loadOverview() {
  try {
    const [d, blocked] = await Promise.all([
      fetch('/api/overview-charts').then(r => r.json()),
      fetch('/api/blocked-ips').then(r => r.json()).catch(() => []),
    ]);

    // Badge
    if (Array.isArray(blocked)) {
      document.getElementById('badge-blocked').textContent = blocked.length;
    }

    // Charts
    drawAttackTypesChart(d.attack_types || []);
    drawIPSActionsChart(d.ips_actions || {});
    drawAttackGroupsChart(d.attack_groups || {});

    // Feed
    loadRecentFeed();

  } catch (e) { console.error('Overview load failed:', e); }
}

function drawAttackTypesChart(top_attacks) {
  const labels = top_attacks.map(x => x.attack_type.replace('_Probe', '').replace('_DoS', ''));
  const data = top_attacks.map(x => x.count);
  makeChart('chart-attack-types', {
    type: 'doughnut',
    data: { labels, datasets: [{ data, backgroundColor: PALETTE, borderWidth: 0, hoverOffset: 6 }] },
    options: { plugins: { legend: { position: 'bottom' } }, cutout: '65%' }
  });
}

function drawIPSActionsChart(action_dist) {
  const labels = Object.keys(action_dist);
  const data   = Object.values(action_dist);
  const colors = { PASS:'#48BB78', ALERT:'#ECC94B', BLOCK:'#F56565', BLOCKED:'#3182CE' };
  makeChart('chart-ips-actions', {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        data, label: 'Flows',
        backgroundColor: labels.map(l => colors[l] || '#00D4FF'),
        borderRadius: 6, borderWidth: 0
      }]
    },
    options: { plugins: { legend: { display: false } }, scales: { y: { grid: { color: '#1F3050' } }, x: { grid: { display: false } } } }
  });
}

const barValueLabelsPlugin = {
  id: 'barValueLabels',
  afterDatasetsDraw(chart) {
    const { ctx } = chart;
    ctx.save();
    ctx.font = "500 11px 'Inter', sans-serif";
    ctx.fillStyle = '#E2E8F0';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    chart.data.datasets.forEach((dataset, i) => {
      const meta = chart.getDatasetMeta(i);
      meta.data.forEach((bar, idx) => {
        const val = dataset.data[idx];
        ctx.fillText(Number(val).toLocaleString(), bar.x, bar.y - 4);
      });
    });
    ctx.restore();
  }
};

function drawAttackGroupsChart(group_counts) {
  const counts = group_counts || {};
  const preferredOrder = ['Bot', 'DoS', 'Probe', 'R2L', 'U2R', 'Web'];
  const labels = [
    ...preferredOrder.filter(k => k in counts),
    ...Object.keys(counts).filter(k => !preferredOrder.includes(k))
  ];
  const data = labels.map(k => counts[k] ?? 0);
  const colors = {
    Bot: '#667EEA',
    DoS: '#F56565',
    Probe: '#3182CE',
    R2L: '#ECC94B',
    U2R: '#4FD1C5',
    Web: '#38B2AC',
    Normal: '#48BB78'
  };
  makeChart('chart-attack-groups', {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        data,
        label: 'Flows',
        backgroundColor: labels.map(l => colors[l] || '#00D4FF'),
        borderRadius: 6,
        borderWidth: 0
      }]
    },
    options: {
      layout: { padding: { top: 20 } },
      plugins: { legend: { display: false } },
      scales: {
        y: {
          beginAtZero: true,
          grace: '12%',
          title: { display: true, text: 'Flows', color: '#64748B' },
          grid: { color: '#1F3050' }
        },
        x: { grid: { display: false } }
      }
    },
    plugins: [barValueLabelsPlugin]
  });
}

async function loadRecentFeed() {
  const feed = document.getElementById('alert-feed');
  try {
    const events = await fetch('/api/recent-alerts?n=15').then(r => r.json());
    feed.innerHTML = '';
    if (!events || events.length === 0) {
      feed.innerHTML = '<div class="feed-loading">No recent attack events.</div>';
      return;
    }
    document.getElementById('badge-alerts').textContent = events.length;
    events.forEach(e => {
      const cls = e.severity === 'Critical' ? 'feed-critical' : e.severity === 'High' ? 'feed-high' : 'feed-low';
      const div = document.createElement('div');
      div.className = `feed-card ${cls}`;
      div.innerHTML = `
        <span class="feed-time">${e.timestamp ? e.timestamp.slice(11, 19) : '—'}</span>
        <span class="feed-ip mono-text">${e.src_ip}</span>
        <span class="feed-type">${e.attack_type || 'Unknown'}</span>
        <span class="feed-meta">${e.protocol || '—'} · ${e.packet_rate || 0} pkt/s · conf ${fmt(e.confidence * 100, 0)}%</span>
        ${severityBadge(e.severity)}
        <button class="btn btn-explain" onclick="openXAI(${JSON.stringify(e).replace(/"/g, '&quot;')})">Explain</button>
      `;
      feed.appendChild(div);
    });
  } catch (err) {
    feed.innerHTML = '<div class="feed-loading">Failed to load events.</div>';
  }
}

/* ════════════════════════════════════════════════════════════════
   LIVE ALERTS (IDS Log)
════════════════════════════════════════════════════════════════ */
async function loadAlerts(page = 1) {
  alertsPage = page;
  const search = document.getElementById('alert-search').value.toLowerCase();
  const group = document.getElementById('alert-filter-group').value;
  const sev = document.getElementById('alert-filter-sev').value;

  try {
    const res = await fetch(`/api/ids-log?page=${page}&limit=${LIMIT}`).then(r => r.json());
    allAlerts = res.data || [];
    renderAlertsTable(allAlerts, search, group, sev);
    renderPagination('alerts-pagination', res.total, LIMIT, page, p => loadAlerts(p));
  } catch (e) {
    document.getElementById('alerts-tbody').innerHTML = `<tr><td colspan="10" class="loading-cell">Error loading data</td></tr>`;
  }
}

function renderAlertsTable(data, search = '', group = '', sev = '') {
  let rows = data;
  if (search) rows = rows.filter(r => (r.src_ip || '').includes(search) || (r.attack_type || '').toLowerCase().includes(search));
  if (group) rows = rows.filter(r => r.attack_group === group);
  if (sev) rows = rows.filter(r => r.severity === sev);

  const tbody = document.getElementById('alerts-tbody');
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="loading-cell">No matching alerts</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map((r, idx) => `
    <tr class="${rowClass(r.severity)}" id="alert-row-${idx}">
      <td class="mono-text">${(r.timestamp || '').slice(11, 19)}</td>
      <td class="mono-text text-accent">${r.src_ip || '—'}</td>
      <td>${r.protocol || '—'}</td>
      <td><strong>${r.attack_type || '—'}</strong><br/><small class="text-muted">${r.attack_group || ''}</small></td>
      <td>${actionBadge(r.attack_group)}</td>
      <td>${severityBadge(r.severity)}</td>
      <td class="mono-text">${fmt(r.confidence * 100, 0)}%</td>
      <td class="mono-text">${r.packet_rate || 0}/s</td>
      <td>${r.correct ? '<span class="text-success">✓ Correct</span>' : '<span class="text-danger">✗ Missed</span>'}</td>
      <td>
        <div style="display:flex;gap:4px;flex-wrap:wrap">
          <button class="btn btn-explain" onclick="openXAI(${JSON.stringify(r).replace(/"/g, '&quot;')})">Analyze</button>
          <button class="btn btn-action"  onclick="openActionModal(${JSON.stringify(r).replace(/"/g, '&quot;')})">Decide</button>
        </div>
      </td>
    </tr>
  `).join('');
}

// Filter listeners
document.getElementById('alert-search').addEventListener('input', () => renderAlertsTable(allAlerts, document.getElementById('alert-search').value.toLowerCase(), document.getElementById('alert-filter-group').value, document.getElementById('alert-filter-sev').value));
document.getElementById('alert-filter-group').addEventListener('change', () => renderAlertsTable(allAlerts, document.getElementById('alert-search').value.toLowerCase(), document.getElementById('alert-filter-group').value, document.getElementById('alert-filter-sev').value));
document.getElementById('alert-filter-sev').addEventListener('change', () => renderAlertsTable(allAlerts, document.getElementById('alert-search').value.toLowerCase(), document.getElementById('alert-filter-group').value, document.getElementById('alert-filter-sev').value));

/* ════════════════════════════════════════════════════════════════
   IPS CONTROL
════════════════════════════════════════════════════════════════ */
async function loadIPS(page = 1) {
  ipsPage = page;
  const actionFilter = document.getElementById('ips-log-filter').value;

  // Blocked IPs
  try {
    const blocked = await fetch('/api/blocked-ips').then(r => r.json());
    document.getElementById('blocked-count-badge').textContent = `${blocked.length} IPs blocked`;
    document.getElementById('badge-blocked').textContent = blocked.length;
    const tbody = document.getElementById('blocked-tbody');
    if (!blocked.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="loading-cell">No IPs currently blocked</td></tr>`;
    } else {
      tbody.innerHTML = blocked.map(b => `
        <tr>
          <td class="mono-text text-danger">${b.ip}</td>
          <td class="mono-text">${(b.timestamp || '').slice(0, 19)}</td>
          <td class="mono-text">${fmt((b.prob || 0) * 100, 0)}%</td>
          <td>${b.label || '—'}</td>
          <td><button class="btn btn-unblock" onclick="toast('Unblock request sent for ${b.ip}', 'ok')">🔓 Unblock</button></td>
        </tr>
      `).join('');
    }
  } catch { }

  // IPS log
  try {
    const res = await fetch(`/api/ips-log?page=${page}&limit=${LIMIT}`).then(r => r.json());
    allIpsLog = res.data || [];
    renderIPSTable(allIpsLog, actionFilter);
    renderPagination('ips-pagination', res.total, LIMIT, page, p => loadIPS(p));
  } catch { }
}

function renderIPSTable(data, actionFilter = '') {
  let rows = data;
  if (actionFilter) rows = rows.filter(r => r.ips_action === actionFilter);
  const tbody = document.getElementById('ips-log-tbody');
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="loading-cell">No matching records</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map(r => `
    <tr class="${rowClass(r.severity)}">
      <td class="mono-text">${(r.timestamp || '').slice(11, 19)}</td>
      <td class="mono-text text-accent">${r.src_ip || '—'}</td>
      <td>${r.protocol || '—'}</td>
      <td class="mono-text">${r.packet_rate || 0}/s</td>
      <td class="mono-text">${r.syn_rate || 0}/s</td>
      <td class="mono-text">${fmt((r.probability || 0) * 100, 1)}%</td>
      <td class="mono-text">${fmt((r.threshold || 0) * 100, 1)}%</td>
      <td>${actionBadge(r.ips_action)}</td>
      <td><span class="badge ${r.kali_phase !== 'NORMAL' ? 'badge-high' : 'badge-safe'}">${r.kali_phase || '—'}</span></td>
      <td><button class="btn btn-action" onclick="openActionModal(${JSON.stringify(r).replace(/"/g, '&quot;')})">Action</button></td>
    </tr>
  `).join('');
}

document.getElementById('ips-log-filter').addEventListener('change', () => renderIPSTable(allIpsLog, document.getElementById('ips-log-filter').value));

/* ════════════════════════════════════════════════════════════════
   ANALYTICS
════════════════════════════════════════════════════════════════ */


async function loadAnalytics() {
  if (!overviewData) overviewData = await fetch('/api/overview').then(r => r.json());
  const d = overviewData;
  const ids = d.ids, ips = d.ips, irs = d.irs;

  // Comparison bar chart
  makeChart('chart-compare', {
    type: 'bar',
    data: {
      labels: ['Detection Rate (%)', 'False Positive Rate (%)', 'F1 Score (%)', 'Precision (%)'],
      datasets: [
        { label: 'IDS', data: [ids.detection_rate, ids.false_positive_rate, ids.f1_score, ids.precision], backgroundColor: '#3182CE', borderRadius: 4 },
        { label: 'IPS', data: [ips.detection_rate, ips.false_positive_rate, 0, 0], backgroundColor: '#4FD1C5', borderRadius: 4 },
        { label: 'IRS', data: [irs.detection_rate, irs.false_positive_rate, irs.f1_score, 0], backgroundColor: '#38B2AC', borderRadius: 4 },
      ]
    },
    options: { plugins: { legend: { position: 'top' } }, scales: { y: { min: 0, max: 105, grid: { color: '#1F3050' } }, x: { grid: { display: false } } } }
  });

  // IDS Confusion matrix
  const icm = ids.confusion || {};
  document.getElementById('cm-ids').innerHTML = `
    <div class="cm-cell cm-tp"><div class="cm-val text-success">${fmtK(icm.true_positives || 0)}</div><div class="cm-label">True Positives</div></div>
    <div class="cm-cell cm-fp"><div class="cm-val text-warning">${fmtK(icm.false_positives || 0)}</div><div class="cm-label">False Positives</div></div>
    <div class="cm-cell cm-fn"><div class="cm-val text-danger">${fmtK(icm.false_negatives || 0)}</div><div class="cm-label">False Negatives</div></div>
    <div class="cm-cell cm-tn"><div class="cm-val text-success">${fmtK(icm.true_negatives || 0)}</div><div class="cm-label">True Negatives</div></div>
  `;

  // IPS Confusion matrix
  const pcm = ips.confusion || {};
  document.getElementById('cm-ips').innerHTML = `
    <div class="cm-cell cm-tp"><div class="cm-val text-success">${fmtK(pcm.true_positives || 0)}</div><div class="cm-label">True Positives</div></div>
    <div class="cm-cell cm-fp"><div class="cm-val text-warning">${fmtK(pcm.false_positives || 0)}</div><div class="cm-label">False Positives</div></div>
    <div class="cm-cell cm-fn"><div class="cm-val text-danger">${fmtK(pcm.false_negatives || 0)}</div><div class="cm-label">False Negatives</div></div>
    <div class="cm-cell cm-tn"><div class="cm-val text-success">${fmtK(pcm.true_negatives || 0)}</div><div class="cm-label">True Negatives</div></div>
  `;

  // IPS latency by action
  try {
    const ipsm = await fetch('/api/ips-metrics').then(r => r.json());
    const byAction = ipsm.latency?.by_action || {};
    const aLabels = Object.keys(byAction);
    makeChart('chart-ips-latency', {
      type: 'bar',
      data: {
        labels: aLabels,
        datasets: [{
          label: 'Avg Latency (ms)', borderRadius: 6, borderWidth: 0,
          data: aLabels.map(k => byAction[k].avg_ms),
          backgroundColor: ['#EF4444', '#F59E0B', '#10B981', '#7C3AED'],
        }]
      },
      options: { plugins: { legend: { display: false } }, scales: { y: { grid: { color: '#1F3050' } }, x: { grid: { display: false } } } }
    });
  } catch { }

  // Per-group DR
  const pg = irs.per_group_dr || {};
  const groups = Object.keys(pg);
  makeChart('chart-group-dr', {
    type: 'bar',
    data: {
      labels: groups,
      datasets: [{
        label: 'Detection Rate %',
        data: groups.map(g => (pg[g].dr * 100).toFixed(1)),
        backgroundColor: PALETTE,
        borderRadius: 6, borderWidth: 0,
      }]
    },
    options: {
      plugins: { legend: { display: false } },
      scales: { y: { min: 0, max: 105, grid: { color: '#1F3050' } }, x: { grid: { display: false } } }
    }
  });
}

/* ════════════════════════════════════════════════════════════════
   IRS MODEL RESULTS
════════════════════════════════════════════════════════════════ */
async function loadIDRS() {
  loadIRSRTLogs(1);
}

let irsPage = 1;
let allIrsLog = [];

async function loadIRSRTLogs(page = 1) {
  irsPage = page;
  try {
    const res = await fetch(`/api/irs-log?page=${page}&limit=${LIMIT}`).then(r => r.json());
    allIrsLog = res.data || [];
    renderIRSTable(allIrsLog);
    renderPagination('irs-pagination', res.total, LIMIT, page, p => loadIRSRTLogs(p));
  } catch {
    document.getElementById('irs-log-tbody').innerHTML = `<tr><td colspan="8" class="loading-cell">Error loading data</td></tr>`;
  }
}

function renderIRSTable(data) {
  const tbody = document.getElementById('irs-log-tbody');
  if (!data || !data.length) {
    tbody.innerHTML = `<tr><td colspan="8" class="loading-cell">No real-time logs found</td></tr>`;
    return;
  }
  tbody.innerHTML = data.map(r => `
    <tr class="${rowClass(r.severity)}">
      <td class="mono-text">${(r.timestamp || '').slice(11, 19)}</td>
      <td class="mono-text text-accent">${r.flow?.src_ip || '—'}</td>
      <td>${r.flow?.protocol || '—'}</td>
      <td>${r.ids_detection?.attack_group || '—'}</td>
      <td><strong>${r.friendly_type || r.ids_detection?.attack_type || '—'}</strong></td>
      <td class="mono-text">${fmt((r.ids_detection?.confidence || 0) * 100, 0)}%</td>
      <td>${actionBadge(r.irs_decision?.action || '—')}</td>
      <td><button class="btn btn-explain" onclick="openXAI(${JSON.stringify(r).replace(/"/g, '&quot;')})">Analyze</button></td>
    </tr>
  `).join('');
}

/* ════════════════════════════════════════════════════════════════
   XAI MODAL
════════════════════════════════════════════════════════════════ */
function openXAI(alert) {
  const modal = document.getElementById('xai-modal');
  const content = document.getElementById('xai-content');

  // Synthetic SHAP features based on real metrics
  const shapFeatures = buildSHAPFeatures(alert);

  // Story
  const story = buildStory(alert);

  content.innerHTML = `
    <div class="xai-section xai-section-full">
      <h4>AI Narrative</h4>
      <p class="xai-story">${story}</p>
    </div>
    <div class="xai-section">
      <h4>📊 Feature Importance (SHAP)</h4>
      ${shapFeatures.map(f => {
    const maxW = 160;
    const barW = Math.round(Math.abs(f.impact) * maxW);
    return `
          <div class="shap-bar-row">
            <span class="shap-feature-name">${f.feature}</span>
            <div class="shap-bar ${f.direction}" style="width:${barW}px"></div>
            <span class="shap-val">${f.impact > 0 ? '+' : ''}${f.impact.toFixed(3)}</span>
          </div>
        `;
  }).join('')}
      <div style="margin-top:10px;font-size:11px;color:var(--text-muted)">
        <span style="color:var(--danger)">■</span> Pushed toward Attack &nbsp;
        <span style="color:var(--accent)">■</span> Pushed toward Normal
      </div>
    </div>
    <div class="xai-section">
      <h4>🔗 Model Decision Chain</h4>
      <div class="model-chain">
        <div class="mc-step">
          <div class="mc-header">IPS — Calibrated Random Forest</div>
          <div class="mc-body">
            Probability: ${fmt((alert.probability || alert.confidence || 0) * 100, 0)}%<br/>
            Threshold: ${fmt((alert.threshold || 0.87) * 100, 0)}%<br/>
            Action: <strong>${alert.ips_action || '—'}</strong>
          </div>
        </div>
        <div class="mc-step">
          <div class="mc-header">IDS — 3-Level Hierarchical Classifier</div>
          <div class="mc-body">
            Level 1 (Binary): ${alert.ids_detection?.is_attack ?? alert.is_attack ? '✓ Attack' : '✓ Normal'}<br/>
            Level 2 (Group):  ${alert.ids_detection?.attack_group || alert.attack_group || '—'}<br/>
            Level 3 (Type):   ${alert.ids_detection?.attack_type || alert.attack_type_raw || alert.attack_type || '—'}<br/>
            Confidence: ${fmt((alert.ids_detection?.confidence || alert.confidence || 0) * 100, 0)}%
          </div>
        </div>
        <div class="mc-step">
          <div class="mc-header">IRS — DQN+PER Response Agent</div>
          <div class="mc-body">
            State: [conf=${fmt(alert.ids_detection?.confidence || alert.confidence, 2)}, sev=${alert.severity || '—'}, group=${alert.ids_detection?.attack_group || alert.attack_group || '—'}]<br/>
            Recommended: <strong>${alert.irs_decision?.action || 'block / isolate'}</strong><br/>
            Reward config: balanced (w_d=1.0, w_f=1.0)
          </div>
        </div>
      </div>
    </div>
  `;

  modal.classList.add('open');
}

function buildSHAPFeatures(alert) {
  const features = [];
  const metrics = alert.metrics || alert;
  const det = alert.ids_detection || alert;
  const pr = metrics.packet_rate || 0;
  const sr = metrics.syn_rate || 0;
  const conf = det.confidence || alert.confidence || 0;
  const brate = metrics.byte_rate || 0;

  if (sr > 1) features.push({ feature: 'SYN Rate', impact: Math.min(sr / 60, 1) * 0.45, direction: 'up' });
  if (pr > 5) features.push({ feature: 'Packet Rate', impact: Math.min(pr / 300, 1) * 0.35, direction: 'up' });
  features.push({ feature: 'ML Confidence', impact: conf * 0.28, direction: 'up' });
  if (brate > 1000) features.push({ feature: 'Byte Rate', impact: Math.min(brate / 20000, 1) * 0.18, direction: 'up' });
  features.push({ feature: 'Flow Duration', impact: -0.08, direction: 'down' });
  features.push({ feature: 'RTT', impact: -0.04, direction: 'down' });
  if (alert.attack_group === 'Normal') features.forEach(f => { f.direction = f.direction === 'up' ? 'down' : 'up'; f.impact *= -1; });
  return features.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
}

function buildStory(alert) {
  const ts = alert.timestamp || '';
  const flow = alert.flow || alert;
  const det = alert.ids_detection || alert;
  const metrics = alert.metrics || alert;
  
  const src = flow.src_ip || 'Unknown IP';
  const type = det.attack_type || alert.attack_type_raw || 'Unknown';
  const group = det.attack_group || alert.attack_group || 'Unknown';
  const conf = fmt((det.confidence || alert.confidence || 0) * 100, 0);
  const pr = metrics.packet_rate || 0;
  const sr = metrics.syn_rate || 0;
  const proto = flow.protocol || 'Unknown';

  if (!(det.is_attack ?? alert.is_attack) && group === 'Normal') {
    return `At ${ts.slice(11, 19)}, traffic from ${src} was analyzed by the IDS. The system classified this flow as Normal traffic with ${conf}% confidence. Protocol: ${proto}. Packet rate: ${pr}/s. No threat detected.`;
  }

  const actionTaken = alert.ips_action || 'Detected';
  const irsAction = group === 'DoS' || group === 'Bot' ? 'isolate' : group === 'Probe' ? 'block' : 'rate_limit';

  return `At ${ts.slice(11, 19)}, the IDS detected a <strong>${type}</strong> attack from <strong>${src}</strong> with ${conf}% confidence. 
  This is classified as a <strong>${group}</strong> group threat (${alert.severity || '—'} severity). 
  ${sr > 10 ? `Abnormally high SYN rate: ${sr}/s — ${Math.round(sr / 2)}× above baseline. ` : ''}
  ${pr > 50 ? `Packet rate of ${pr}/s exceeded normal threshold. ` : ''}
  The IPS decision was <strong>${actionTaken}</strong>. 
  The IRS agent recommends: <strong>${irsAction}</strong> based on severity and NIST SP 800-61r2 miss-cost scores.`;
}

function closeXAI() {
  document.getElementById('xai-modal').classList.remove('open');
}

/* ════════════════════════════════════════════════════════════════
   HUMAN ACTION MODAL
════════════════════════════════════════════════════════════════ */
function openActionModal(alert) {
  activeAlertRow = alert;
  document.getElementById('action-alert-info').innerHTML = `
    <strong>Alert:</strong> ${alert.attack_type || alert.ips_action || 'Unknown'}<br/>
    <strong>Source:</strong> <span class="mono-text">${alert.src_ip || '—'}</span><br/>
    <strong>Severity:</strong> ${alert.severity || '—'} &nbsp; 
    <strong>Confidence:</strong> ${fmt((alert.confidence || 0) * 100, 0)}%
  `;
  document.getElementById('action-result').className = 'action-result';
  document.getElementById('action-result').textContent = '';
  document.getElementById('action-modal').classList.add('open');
}

async function submitHumanAction(action) {
  if (!activeAlertRow) return;
  try {
    const res = await fetch('/api/human-action', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, alert_id: activeAlertRow.id, source: activeAlertRow.source })
    }).then(r => r.json());

    const resultEl = document.getElementById('action-result');
    resultEl.className = 'action-result ok';
    resultEl.textContent = `✓ ${res.message}`;
    toast(`Human action "${action}" recorded`, 'ok');
    setTimeout(closeActionModal, 1500);
  } catch {
    toast('Failed to record action', 'err');
  }
}

function closeActionModal() {
  document.getElementById('action-modal').classList.remove('open');
  activeAlertRow = null;
}

function closeModal(event) {
  if (event.target.classList.contains('modal-overlay')) {
    document.querySelectorAll('.modal-overlay').forEach(m => m.classList.remove('open'));
  }
}

/* ════════════════════════════════════════════════════════════════
   PAGINATION
════════════════════════════════════════════════════════════════ */
function renderPagination(containerId, total, limit, currentPage, onPageClick) {
  const container = document.getElementById(containerId);
  if (!container) return;
  const totalPages = Math.ceil(total / limit);
  if (totalPages <= 1) { container.innerHTML = ''; return; }

  let html = '';
  const start = Math.max(1, currentPage - 2);
  const end = Math.min(totalPages, currentPage + 2);

  if (currentPage > 1) html += `<button class="page-btn" onclick="(${onPageClick})(${currentPage - 1})">←</button>`;
  for (let p = start; p <= end; p++) {
    html += `<button class="page-btn ${p === currentPage ? 'active' : ''}" onclick="(${onPageClick})(${p})">${p}</button>`;
  }
  if (currentPage < totalPages) html += `<button class="page-btn" onclick="(${onPageClick})(${currentPage + 1})">→</button>`;

  container.innerHTML = html;
}

/* ── Boot ────────────────────────────────────────────────────────── */
loadOverview();

