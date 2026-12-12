"""
Phase 6 — Flask Web Application
REST API + web UI for the Flood Impact Assessment System.

Endpoints:
  GET  /                        → Dashboard
  GET  /api/events              → List all flood events
  GET  /api/events/<event_id>   → Get single event assessment
  POST /api/run                 → Trigger full pipeline (upload image)
  GET  /api/map/<event_id>      → Serve interactive Leaflet map
  GET  /api/report/<event_id>   → Download PDF report

Usage:
    python -m src.webapp.app
"""

import os
import re
import json
import yaml
import traceback
from pathlib import Path
from datetime import datetime

from flask import (
    Flask, request, jsonify, send_file,
    render_template, render_template_string, abort,
    session, redirect, url_for
)
from werkzeug.utils import secure_filename

app = Flask(__name__, template_folder="templates", static_folder="../../static")
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True


# ─── Input sanitization ─────────────────────────────────────────────────────
# event_id and uploaded filenames come straight from the client and are used
# to build filesystem paths for reads, writes, AND deletes below — never trust
# them unsanitized (path traversal via "../" etc).

SAFE_EVENT_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")


def sanitize_event_id(raw_event_id, prefix="event"):
    """Return raw_event_id if it's a safe filename-component, else generate one."""
    candidate = (raw_event_id or "").strip()
    if SAFE_EVENT_ID_RE.match(candidate):
        return candidate
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def safe_upload_filename(filename):
    """werkzeug's secure_filename strips path separators and unsafe chars."""
    cleaned = secure_filename(filename or "")
    return cleaned or "upload.tif"

# ─── Load config ───────────────────────────────────────────────────────────────

def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)

cfg = load_config()
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or cfg.get("flask", {}).get("secret_key") or "hydroscan-admin-session-key-2026"
ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "hydroscan@2026")


# ─── Dashboard HTML ────────────────────────────────────────────────────────────

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>HydroScan — National Flood Inundation &amp; Disaster Assessment Portal</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Segoe UI',Roboto,Helvetica,Arial,sans-serif;background:#0d1117;color:#c9d1d9;min-height:100vh}
  nav{background:#161b22;padding:14px 28px;display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #30363d}
  .brand{display:flex;align-items:center;gap:12px}
  .brand h1{color:#58a6ff;font-size:20px;font-weight:600}
  .brand span{background:#238636;color:#fff;font-size:11px;padding:3px 8px;border-radius:12px;font-weight:600}
  nav .meta{color:#8b949e;font-size:13px;text-align:right}
  .container{max-width:1180px;margin:28px auto;padding:0 24px}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin-bottom:28px}
  .stat-card{background:#161b22;border-radius:8px;padding:18px 20px;border:1px solid #30363d;position:relative;overflow:hidden}
  .stat-card::before{content:'';position:absolute;top:0;left:0;width:4px;height:100%;background:#58a6ff}
  .stat-card.alert-card::before{background:#f85149}
  .stat-card.flood-card::before{background:#1f6feb}
  .stat-card.date-card::before{background:#238636}
  .stat-card .num{font-size:30px;font-weight:700;color:#f0f6fc}
  .stat-card .lbl{font-size:12px;color:#8b949e;margin-top:4px;text-transform:uppercase;letter-spacing:0.5px}
  .section{background:#161b22;border-radius:8px;padding:22px;margin-bottom:24px;border:1px solid #30363d}
  .section h2{font-size:16px;color:#f0f6fc;margin-bottom:16px;display:flex;align-items:center;gap:8px}
  
  /* Upload / Action area */
  .control-row{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:16px}
  .radio-pill{display:flex;background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:3px}
  .radio-pill label{padding:7px 16px;font-size:13px;cursor:pointer;border-radius:4px;color:#8b949e;transition:all 0.2s}
  .radio-pill input{display:none}
  .radio-pill input:checked + label{background:#238636;color:#fff;font-weight:600}
  .demo-btn-group{display:flex;gap:10px;align-items:center}
  
  .upload-area{border:2px dashed #30363d;border-radius:8px;padding:32px;text-align:center;color:#8b949e;cursor:pointer;transition:border-color 0.2s,background 0.2s;background:#0d1117}
  .upload-area:hover{border-color:#58a6ff;background:#161b22;color:#f0f6fc}
  .upload-area p.main{font-size:15px;font-weight:600;color:#58a6ff;margin-bottom:6px}
  .upload-area p.sub{font-size:12px;color:#8b949e}
  input[type=file]{display:none}
  
  #status-box{display:none;margin-top:16px;padding:14px 18px;border-radius:6px;font-size:13px;line-height:1.5}
  .status-loading{background:#1f6feb22;border:1px solid #1f6feb;color:#58a6ff}
  .status-success{background:#23863622;border:1px solid #238636;color:#3fb950}
  .status-error{background:#f8514922;border:1px solid #f85149;color:#f85149}

  /* Table */
  table{width:100%;border-collapse:collapse;font-size:13px}
  th{padding:10px 12px;border-bottom:1px solid #30363d;text-align:left;color:#8b949e;font-weight:600;text-transform:uppercase;font-size:11px}
  td{padding:12px;border-bottom:1px solid #21262d}
  tr:hover td{background:#1c2128}
  .badge{padding:3px 10px;border-radius:12px;font-size:11px;font-weight:600}
  .badge.Critical{background:#b62324;color:#fff}
  .badge.High{background:#d29922;color:#fff}
  .badge.Medium{background:#bb8009;color:#0d1117}
  .badge.Low{background:#238636;color:#fff}
  
  .btn{display:inline-flex;align-items:center;gap:6px;padding:6px 12px;border-radius:6px;font-size:12px;
    text-decoration:none;background:#21262d;color:#c9d1d9;border:1px solid #30363d;cursor:pointer;transition:all 0.2s}
  .btn:hover{background:#30363d;color:#fff;border-color:#8b949e}
  .btn-primary{background:#238636;color:#fff;border-color:#2ea043;font-weight:600}
  .btn-primary:hover{background:#2ea043;color:#fff}
  .btn-demo{background:#1f6feb;color:#fff;border-color:#388bfd;font-weight:600}
  .btn-demo:hover{background:#388bfd;color:#fff}

  /* Modal */
  .modal-overlay{display:none;position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,0.7);z-index:1000;justify-content:center;align-items:center}
  .modal{background:#161b22;border:1px solid #30363d;border-radius:10px;width:90%;max-width:720px;padding:24px;max-height:85vh;overflow-y:auto}
  .modal-header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #30363d;padding-bottom:12px;margin-bottom:16px}
  .modal-header h3{color:#58a6ff;font-size:16px}
  .close-btn{background:none;border:none;color:#8b949e;font-size:22px;cursor:pointer}
  .close-btn:hover{color:#fff}
  .breakdown-table{width:100%;margin-top:10px}
  .breakdown-table th{background:#0d1117}
</style>
</head>
<body>
<nav>
  <div class="brand">
    <h1>🌊 Flood Impact Assessment & Alert System</h1>
    <span>Official Portal</span>
  </div>
  <div class="meta">
    <div id="clock"></div>
    <div style="font-size:11px;color:#58a6ff">Sentinel SAR • AI Attention U-Net • GIS Overlay</div>
  </div>
</nav>

<div class="container">

  <div class="grid" id="summary-grid">
    <div class="stat-card"><div class="num" id="total-events">—</div><div class="lbl">Total Flood Events</div></div>
    <div class="stat-card alert-card"><div class="num" id="critical-count">—</div><div class="lbl">Critical / High Alerts</div></div>
    <div class="stat-card flood-card"><div class="num" id="total-flooded">—</div><div class="lbl">Total Flooded (km²)</div></div>
    <div class="stat-card date-card"><div class="num" id="last-event">—</div><div class="lbl">Latest Event Date</div></div>
  </div>

  <div class="section">
    <h2>🚀 Run New Flood Impact Assessment</h2>
    
    <div class="control-row">
      <div class="radio-pill">
        <input type="radio" name="uploadMode" id="modeImage" value="image" checked>
        <label for="modeImage">🛰️ Satellite Imagery (AI Inference)</label>
        <input type="radio" name="uploadMode" id="modeMask" value="mask">
        <label for="modeMask">🗺️ Pre-computed Flood Mask</label>
      </div>

      <div class="demo-btn-group">
        <span style="font-size:12px;color:#8b949e">Or run 1-click demo:</span>
        <button class="btn btn-demo" onclick="runDemo('kerala')">🌴 Kerala 2018 Event</button>
        <button class="btn btn-demo" onclick="runDemo('assam')">🌊 Assam SAR Scene</button>
      </div>
    </div>

    <div class="upload-area" onclick="document.getElementById('fileInput').click()">
      <p class="main" id="upload-label">Click or Drag to Upload Satellite GeoTIFF (.tif)</p>
      <p class="sub">The deep learning model will segment flooded areas and overlay with ESA WorldCover categories</p>
    </div>
    <input type="file" id="fileInput" accept=".tif,.tiff" onchange="uploadAndRun()">

    <div id="status-box"></div>
  </div>

  <div class="section">
    <h2>🛰️ Live Fetch via Google Earth Engine (Before / During / After)</h2>
    <p style="font-size:12px;color:#8b949e;margin-bottom:14px">
      Give an AOI and three dates — this searches Earth Engine for the nearest usable Sentinel-1 SAR scene
      per period (widening the date window automatically), falls back to a cloud-filtered Sentinel-2 + NDWI
      water index if no SAR pass is available, and reports "no data" for a period only after exhausting the
      search window. Requires one-time local setup — see <code>check_gee_auth.py</code>.
    </p>
    <div class="control-row" style="flex-direction:column;align-items:stretch;gap:10px">
      <div style="display:flex;gap:10px;flex-wrap:wrap">
        <input type="text" id="geeAoi" placeholder="min_lon, min_lat, max_lon, max_lat" style="flex:1;min-width:220px;background:#0d1117;border:1px solid #30363d;border-radius:6px;color:#c9d1d9;padding:8px 10px;font-size:12px">
      </div>
      <div style="display:flex;gap:10px;flex-wrap:wrap">
        <label style="font-size:11px;color:#8b949e;display:flex;flex-direction:column;gap:4px">Before (optional)
          <input type="date" id="geeBefore" style="background:#0d1117;border:1px solid #30363d;border-radius:6px;color:#c9d1d9;padding:6px 8px">
        </label>
        <label style="font-size:11px;color:#8b949e;display:flex;flex-direction:column;gap:4px">During (required)
          <input type="date" id="geeDuring" style="background:#0d1117;border:1px solid #30363d;border-radius:6px;color:#c9d1d9;padding:6px 8px">
        </label>
        <label style="font-size:11px;color:#8b949e;display:flex;flex-direction:column;gap:4px">After (optional)
          <input type="date" id="geeAfter" style="background:#0d1117;border:1px solid #30363d;border-radius:6px;color:#c9d1d9;padding:6px 8px">
        </label>
        <button class="btn btn-demo" style="align-self:flex-end" onclick="runGeeEvent()">🛰️ Fetch & Assess</button>
      </div>
    </div>
    <div id="gee-status-box" style="display:none;margin-top:16px;padding:14px 18px;border-radius:6px;font-size:13px;line-height:1.5"></div>
    <div id="gee-thumbs" style="display:none;margin-top:14px;gap:12px;flex-wrap:wrap"></div>
  </div>

  <div class="section">
    <h2>📋 Flood Event History & Reports</h2>
    <table>
      <thead>
        <tr>
          <th>Event ID</th>
          <th>Date</th>
          <th>Risk Level</th>
          <th>Flooded Area</th>
          <th>Most Affected Land Cover</th>
          <th>Actions</th>
        </tr>
      </thead>
      <tbody id="events-tbody">
        <tr><td colspan="6" style="text-align:center;color:#8b949e;padding:24px">Loading events...</td></tr>
      </tbody>
    </table>
  </div>

</div>

<!-- Details Modal -->
<div class="modal-overlay" id="detailsModal">
  <div class="modal">
    <div class="modal-header">
      <h3 id="modalTitle">Event Impact Breakdown</h3>
      <button class="close-btn" onclick="closeModal()">&times;</button>
    </div>
    <div id="modalContent"></div>
  </div>
</div>

<script>
// Live clock
setInterval(() => {
  document.getElementById('clock').textContent = new Date().toLocaleString();
}, 1000);

let allEvents = [];

// Toggle upload label
document.querySelectorAll('input[name="uploadMode"]').forEach(r => {
  r.addEventListener('change', () => {
    const isImage = document.getElementById('modeImage').checked;
    document.getElementById('upload-label').textContent = isImage 
      ? 'Click to Upload Satellite Image GeoTIFF (Runs AI Flood Segmentation)'
      : 'Click to Upload Flood Mask GeoTIFF (Runs Land Cover Assessment)';
  });
});

// Load events
async function loadEvents() {
  try {
    const res  = await fetch('/api/events');
    const data = await res.json();
    allEvents  = data.events || [];

    document.getElementById('total-events').textContent   = allEvents.length;
    document.getElementById('critical-count').textContent = allEvents.filter(e => ['Critical','High'].includes(e.overall_risk)).length;
    document.getElementById('total-flooded').textContent  = allEvents.reduce((s,e) => s + (e.total_flood_km2||0), 0).toFixed(1);
    document.getElementById('last-event').textContent     = allEvents.length ? allEvents[0].event_date : '—';

    const tbody = document.getElementById('events-tbody');
    if (!allEvents.length) {
      tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:#8b949e;padding:24px">No flood events recorded yet. Upload a scene above!</td></tr>';
      return;
    }
    tbody.innerHTML = allEvents.map((e, idx) => `
      <tr>
        <td><strong>${e.event_id}</strong></td>
        <td>${e.event_date}</td>
        <td><span class="badge ${e.overall_risk}">${e.overall_risk}</span>${e.land_cover_is_synthetic ? ' <span title="Land cover for this event is a synthetic estimate, not real ESA WorldCover data" style="font-size:11px;color:#f0883e">⚠️ est.</span>' : ''}</td>
        <td>${(e.total_flood_km2||0).toFixed(2)} km² <span style="font-size:11px;color:#8b949e">(${e.overall_flood_pct||0}%)</span></td>
        <td>${e.most_affected_class||'—'}</td>
        <td style="white-space:nowrap">
          <button class="btn" onclick="showDetails(${idx})">📊 Details</button>
          <a class="btn" href="/api/map/${e.event_id}" target="_blank">🗺️ Map</a>
          <a class="btn" href="/api/report/${e.event_id}">📄 PDF Report</a>
        </td>
      </tr>`).join('');
  } catch(err) {
    console.error('Failed to load events:', err);
  }
}
loadEvents();

// Show details modal
function showDetails(idx) {
  const e = allEvents[idx];
  if (!e) return;
  document.getElementById('modalTitle').textContent = `Assessment Details — ${e.event_id}`;
  
  let rows = (e.category_breakdown || []).map(c => `
    <tr>
      <td><strong>${c.class_name}</strong></td>
      <td>${(c.total_km2||0).toFixed(2)}</td>
      <td>${(c.flooded_km2||0).toFixed(2)}</td>
      <td><strong>${(c.flood_pct||0).toFixed(1)}%</strong></td>
      <td><span class="badge ${c.risk_level||'Low'}">${c.risk_level||'Low'}</span></td>
    </tr>
  `).join('');

  document.getElementById('modalContent').innerHTML = `
    ${e.land_cover_is_synthetic ? '<div style="background:#3d2b0a;border:1px solid #f0883e;color:#f0b866;padding:10px 14px;border-radius:6px;font-size:12px;margin-bottom:14px">⚠️ <strong>Land cover for this event is a synthetic estimate</strong> — real ESA WorldCover data was unavailable for this area, so the category breakdown below is indicative only.</div>' : ''}
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:16px">
      <div style="background:#0d1117;padding:12px;border-radius:6px">
        <div style="font-size:11px;color:#8b949e">RISK LEVEL</div>
        <div style="font-size:18px;font-weight:700" class="${e.overall_risk}">${e.overall_risk}</div>
      </div>
      <div style="background:#0d1117;padding:12px;border-radius:6px">
        <div style="font-size:11px;color:#8b949e">FLOODED AREA</div>
        <div style="font-size:18px;font-weight:700;color:#58a6ff">${(e.total_flood_km2||0).toFixed(2)} km²</div>
      </div>
      <div style="background:#0d1117;padding:12px;border-radius:6px">
        <div style="font-size:11px;color:#8b949e">DISASTER ALERT</div>
        <div style="font-size:18px;font-weight:700;color:${e.alert_required?'#f85149':'#238636'}">${e.alert_required ? '⚠️ REQUIRED' : '✅ NORMAL'}</div>
      </div>
    </div>
    
    <table class="breakdown-table">
      <thead>
        <tr><th>Category</th><th>Total (km²)</th><th>Flooded (km²)</th><th>Flood %</th><th>Risk</th></tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
    
    <div style="margin-top:20px;display:flex;gap:10px;justify-content:flex-end">
      <a class="btn btn-primary" href="/api/map/${e.event_id}" target="_blank">🗺️ Open Interactive GIS Map</a>
      <a class="btn" href="/api/report/${e.event_id}">📄 Download Full PDF Report</a>
    </div>
  `;
  document.getElementById('detailsModal').style.display = 'flex';
}

function closeModal() {
  document.getElementById('detailsModal').style.display = 'none';
}
window.onclick = function(event) {
  if (event.target === document.getElementById('detailsModal')) closeModal();
};

// Upload & run
async function uploadAndRun() {
  const file = document.getElementById('fileInput').files[0];
  if (!file) return;
  const isImage = document.getElementById('modeImage').checked;
  const status = document.getElementById('status-box');
  status.style.display = 'block';
  status.className = 'status-loading';
  status.innerHTML = `⏳ <strong>Processing GeoTIFF...</strong><br>
    ${isImage ? '• Step 1: Running Attention U-Net AI Model Inference<br>' : ''}
    • Step 2: Overlaying with ESA WorldCover 10m Land Use Layers<br>
    • Step 3: Assessing Impact per Category & Generating Risk Rating<br>
    • Step 4: Generating Interactive Leaflet Map & Professional PDF Report...`;

  const fd = new FormData();
  fd.append('file', file);
  fd.append('mode', isImage ? 'image' : 'mask');
  fd.append('event_id', 'event_' + Date.now());

  try {
    const res  = await fetch('/api/run', {method:'POST', body:fd});
    const data = await res.json();
    if (data.success) {
      status.className = 'status-success';
      status.innerHTML = `✅ <strong>Assessment Completed Successfully!</strong><br>
        Event ID: <strong>${data.event_id}</strong> | Risk Level: <strong>${data.overall_risk}</strong> | Flooded: <strong>${data.total_flood_km2} km²</strong><br>
        <div style="margin-top:8px">
          <a class="btn btn-primary" href="${data.map_url}" target="_blank">🗺️ View Interactive Map</a>
          <a class="btn" href="${data.report_url}" style="margin-left:6px">📄 Download PDF Report</a>
        </div>`;
      loadEvents();
    } else {
      status.className = 'status-error';
      status.innerHTML = `❌ <strong>Error:</strong> ${data.error}`;
    }
  } catch(err) {
    status.className = 'status-error';
    status.innerHTML = `❌ <strong>Network/Server Error:</strong> ${err.message}`;
  }
}

// 1-Click Demo
async function runDemo(demoType) {
  const status = document.getElementById('status-box');
  status.style.display = 'block';
  status.className = 'status-loading';
  status.innerHTML = `⏳ <strong>Running 1-Click Demo (${demoType.toUpperCase()})...</strong><br>
    Executing deep learning & GIS analysis pipeline end-to-end...`;

  try {
    const res  = await fetch('/api/run_demo', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({demo: demoType})
    });
    const data = await res.json();
    if (data.success) {
      status.className = 'status-success';
      status.innerHTML = `✅ <strong>Demo Complete (${demoType.toUpperCase()})!</strong><br>
        Event: <strong>${data.event_id}</strong> | Risk: <strong>${data.overall_risk}</strong> | Flooded: <strong>${data.total_flood_km2} km²</strong><br>
        <div style="margin-top:8px">
          <a class="btn btn-primary" href="${data.map_url}" target="_blank">🗺️ View Interactive Map</a>
          <a class="btn" href="${data.report_url}" style="margin-left:6px">📄 Download PDF Report</a>
        </div>`;
      loadEvents();
    } else {
      status.className = 'status-error';
      status.innerHTML = `❌ <strong>Demo Error:</strong> ${data.error}`;
    }
  } catch(err) {
    status.className = 'status-error';
    status.innerHTML = `❌ <strong>Network/Server Error:</strong> ${err.message}`;
  }
}

// Live Earth Engine before/during/after fetch
async function runGeeEvent() {
  const status = document.getElementById('gee-status-box');
  const thumbs = document.getElementById('gee-thumbs');
  thumbs.style.display = 'none';
  thumbs.innerHTML = '';
  status.style.display = 'block';

  const aoiRaw = document.getElementById('geeAoi').value.trim();
  const bbox = aoiRaw.split(',').map(s => parseFloat(s.trim()));
  const during = document.getElementById('geeDuring').value;
  const before = document.getElementById('geeBefore').value || null;
  const after  = document.getElementById('geeAfter').value || null;

  if (bbox.length !== 4 || bbox.some(isNaN)) {
    status.className = 'status-error';
    status.innerHTML = '❌ AOI must be 4 numbers: min_lon, min_lat, max_lon, max_lat';
    return;
  }
  if (!during) {
    status.className = 'status-error';
    status.innerHTML = '❌ "During" date is required (before/after are optional).';
    return;
  }

  status.className = 'status-loading';
  status.innerHTML = `⏳ <strong>Searching Earth Engine...</strong><br>
    Widening the date window automatically if no scene is found near the requested date —
    this can take a little while.`;

  try {
    const res = await fetch('/api/gee/run_event', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({bbox, before, during, after})
    });
    const data = await res.json();

    if (data.overall_status === 'no_data') {
      status.className = 'status-error';
      status.innerHTML = `⚠️ <strong>No data available</strong> — no SAR or cloud-free optical scene was found for the "during" period after exhausting the search window. Try a different date or a larger AOI.`;
      renderGeeThumbs(data.periods);
      return;
    }
    if (data.overall_status === 'no_model') {
      status.className = 'status-error';
      status.innerHTML = `⚠️ Imagery was fetched but no trained model is available yet (train one first: <code>python run.py --train</code>). Showing what was fetched below.`;
      renderGeeThumbs(data.periods);
      return;
    }
    if (!data.event_id) {
      status.className = 'status-error';
      status.innerHTML = `❌ <strong>Error:</strong> ${data.error || 'Unknown error'}`;
      return;
    }

    status.className = 'status-success';
    const synthNote = data.land_cover_is_synthetic
      ? '<br><span style="color:#f0883e">⚠️ Land cover for this event is a synthetic estimate — real ESA WorldCover data was unavailable.</span>' : '';
    status.innerHTML = `✅ <strong>Assessment Complete!</strong><br>
      Event: <strong>${data.event_id}</strong> | Risk: <strong>${data.overall_risk}</strong> | Flooded: <strong>${data.total_flood_km2} km²</strong>${synthNote}<br>
      <div style="margin-top:8px">
        <a class="btn btn-primary" href="${data.map_url}" target="_blank">🗺️ View Interactive Map</a>
        <a class="btn" href="${data.report_url}" style="margin-left:6px">📄 Download PDF Report</a>
      </div>`;
    renderGeeThumbs(data.gee_ingestion ? data.gee_ingestion.periods : null);
    loadEvents();
  } catch(err) {
    status.className = 'status-error';
    status.innerHTML = `❌ <strong>Network/Server Error:</strong> ${err.message}`;
  }
}

function renderGeeThumbs(periods) {
  const thumbs = document.getElementById('gee-thumbs');
  if (!periods) return;
  const cards = Object.entries(periods).map(([label, p]) => {
    const methodLabel = {
      sar_unet: '🛰️ SAR + trained model', sar_fetched_only: '🛰️ SAR (no model)',
      optical_ndwi: '☁️ Optical + NDWI fallback',
    }[p.method_used] || 'No data available';
    const thumbSrc = p.thumbnail_path ? `/api/gee/thumbnail/${p.label}?path=${encodeURIComponent(p.thumbnail_path)}` : null;
    return `<div style="background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px;width:180px">
      <div style="font-size:11px;color:#8b949e;text-transform:uppercase;margin-bottom:6px">${label}${p.requested_date ? ' — ' + p.requested_date : ''}</div>
      ${thumbSrc ? `<img src="${thumbSrc}" style="width:100%;border-radius:4px;margin-bottom:6px">` : '<div style="height:100px;display:flex;align-items:center;justify-content:center;color:#8b949e;font-size:11px;background:#0d1117;border-radius:4px;margin-bottom:6px">no imagery</div>'}
      <div style="font-size:11px;color:#c9d1d9">${methodLabel}</div>
      ${p.water_pct != null ? `<div style="font-size:11px;color:#58a6ff">${p.water_pct}% water</div>` : ''}
    </div>`;
  }).join('');
  thumbs.innerHTML = cards;
  thumbs.style.display = 'flex';
}
</script>
</body>
</html>"""


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.after_request
def add_no_cache_headers(response):
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route("/")
def dashboard():
    """Public Home / About Page: Elaborated overview of HydroScan."""
    return render_template("home.html")


@app.route("/help")
def citizen_help():
    """Dedicated Citizen Emergency Help Center (SOS Reporting)."""
    return render_template("help.html")


@app.route("/shelters")
def citizen_shelters():
    """Dedicated Safe Shelters & School/College Locator Page."""
    return render_template("shelters.html")


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    """Admin login page."""
    if session.get("admin_logged_in"):
        return redirect(url_for("admin_panel"))
    error = None
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session["admin_logged_in"] = True
            return redirect(url_for("admin_panel"))
        error = "Invalid admin username or password."
    return render_template("admin_login.html", error=error)


@app.route("/admin/logout")
def admin_logout():
    """Clear admin session."""
    session.pop("admin_logged_in", None)
    return redirect(url_for("admin_login"))


@app.route("/admin")
def admin_panel():
    """Admin Panel: Satellite GIS, Multi-Temporal Lab, Ingestion, Archive & SOS Dispatch."""
    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))
    return render_template("index.html")


@app.route("/api/health")
def health_check():
    """Lightweight health & template diagnostic endpoint."""
    tpl_dir = Path(__file__).resolve().parent / "templates"
    tpls = sorted(p.name for p in tpl_dir.glob("*.html")) if tpl_dir.exists() else []
    return jsonify({"ok": True, "cwd": os.getcwd(), "templates": tpls})


@app.errorhandler(Exception)
def handle_unexpected_error(err):
    """Log unexpected 500 errors to server logs."""
    from werkzeug.exceptions import HTTPException
    if isinstance(err, HTTPException):
        return err
    tb = traceback.format_exc()
    print(tb, flush=True)
    return "<h2>Internal Server Error</h2><p>An unexpected error occurred. Check server logs for details.</p>", 500


@app.route("/api/sample_geotiff")
def get_sample_geotiff():
    """Serve a sample flood mask GeoTIFF for easy testing without manual downloads."""
    sample_path = "data/samples/bihar_gangetic_flood_mask.tif"
    if not os.path.exists(sample_path):
        sample_path = "data/samples/kerala_flood_mask.tif"
    if not os.path.exists(sample_path):
        abort(404, description="No sample GeoTIFF available on server.")
    from flask import send_file
    return send_file(
        os.path.abspath(sample_path),
        mimetype="image/tiff",
        as_attachment=True,
        download_name="koshi_bihar_flood_mask.tif"
    )



@app.route("/api/geojson/<event_id>")
def get_geojson(event_id):
    """Serve GeoJSON vector polygons for an event."""
    if not SAFE_EVENT_ID_RE.match(event_id):
        abort(400, description="Invalid event_id.")
    outputs_dir = cfg["paths"]["outputs"]
    geojson_path = os.path.join(outputs_dir, "overlay", f"{event_id}_flood_polygons.geojson")
    if not Path(geojson_path).exists():
        abort(404, description="GeoJSON not found for this event.")
    with open(geojson_path, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/events")
def list_events():
    """Return all saved assessment JSON files."""
    assessment_dir = os.path.join(cfg["paths"]["outputs"], "assessment")
    events = []
    if Path(assessment_dir).exists():
        for jf in sorted(Path(assessment_dir).glob("*_assessment.json"), reverse=True):
            try:
                with open(jf, "r", encoding="utf-8") as f:
                    events.append(json.load(f))
            except Exception as e:
                app.logger.warning(f"Failed to read {jf}: {e}")
    return jsonify({"events": events, "count": len(events)})


@app.route("/api/events/<event_id>")
def get_event(event_id):
    if not SAFE_EVENT_ID_RE.match(event_id):
        abort(400, description="Invalid event_id.")
    assessment_dir = os.path.join(cfg["paths"]["outputs"], "assessment")
    json_path = os.path.join(assessment_dir, f"{event_id}_assessment.json")
    if not Path(json_path).exists():
        abort(404, description=f"Event {event_id} not found.")
    with open(json_path, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/map/<event_id>")
def serve_map(event_id):
    if not SAFE_EVENT_ID_RE.match(event_id):
        abort(400, description="Invalid event_id.")
    outputs_dir = cfg["paths"]["outputs"]
    map_path = os.path.join(outputs_dir, f"{event_id}_map.html")
    
    # Auto-regenerate map if missing
    if not Path(map_path).exists():
        geojson_path = os.path.join(outputs_dir, "overlay", f"{event_id}_flood_polygons.geojson")
        csv_path     = os.path.join(outputs_dir, "overlay", f"{event_id}_impact_stats.csv")
        if Path(geojson_path).exists() and Path(csv_path).exists():
            from src.gis.map_generator import generate_map
            generate_map(geojson_path, csv_path, map_path, event_id)
        else:
            abort(404, description="Map data not found for this event.")
            
    return send_file(os.path.abspath(map_path))


@app.route("/api/report/<event_id>")
def serve_report(event_id):
    if not SAFE_EVENT_ID_RE.match(event_id):
        abort(400, description="Invalid event_id.")
    outputs_dir = cfg["paths"]["outputs"]
    report_path = os.path.join(outputs_dir, "reports", f"{event_id}_report.pdf")
    
    # Auto-regenerate report if missing
    if not Path(report_path).exists():
        json_path = os.path.join(outputs_dir, "assessment", f"{event_id}_assessment.json")
        csv_path  = os.path.join(outputs_dir, "overlay", f"{event_id}_impact_stats.csv")
        if Path(json_path).exists() and Path(csv_path).exists():
            import pandas as pd
            from src.reports.pdf_report import generate_pdf_report
            with open(json_path, "r", encoding="utf-8") as f:
                assessment = json.load(f)
            df = pd.read_csv(csv_path)
            generate_pdf_report(assessment, df, os.path.join(outputs_dir, "reports"))
        else:
            abort(404, description="Report data not found for this event.")
            
    return send_file(os.path.abspath(report_path), as_attachment=True,
                     download_name=f"{event_id}_flood_report.pdf")


@app.route("/api/run", methods=["POST"])
def run_pipeline():
    """
    Accept an uploaded satellite image or flood mask GeoTIFF,
    run model inference (if image) + overlay + assessment + map + report.
    """
    try:
        uploaded = request.files.get("file") or request.files.get("mask") or request.files.get("image")
        if not uploaded:
            return jsonify({"success": False, "error": "No file uploaded."}), 400

        event_id   = sanitize_event_id(request.form.get("event_id", ""))
        event_date = request.form.get("event_date", datetime.now().strftime("%Y-%m-%d"))
        mode       = request.form.get("mode", "auto")

        # Purge any stale files for this event ID to force 100% fresh calculation
        outputs_dir = cfg["paths"]["outputs"]
        for p in [
            os.path.join(outputs_dir, f"{event_id}_map.html"),
            os.path.join(outputs_dir, "overlay", f"{event_id}_flood_polygons.geojson"),
            os.path.join(outputs_dir, "overlay", f"{event_id}_impact_stats.csv"),
            os.path.join(outputs_dir, "overlay", f"{event_id}_flood_overlay.gpkg"),
            os.path.join(outputs_dir, "assessment", f"{event_id}_assessment.json"),
            os.path.join(outputs_dir, "assessment", f"{event_id}_alert.txt"),
            os.path.join(outputs_dir, "reports", f"{event_id}_report.pdf"),
        ]:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

        upload_dir = os.path.join(cfg["paths"]["raw_data"], "uploads")
        Path(upload_dir).mkdir(parents=True, exist_ok=True)
        saved_upload = os.path.join(upload_dir, f"{event_id}_{safe_upload_filename(uploaded.filename)}")
        uploaded.save(saved_upload)

        # Inspect raster to determine if inference is needed
        import rasterio
        with rasterio.open(saved_upload) as src:
            band_count = src.count

        is_image = (mode == "image") or (mode == "auto" and band_count > 1)
        
        if is_image:
            # Step 1: Deep Learning Flood Detection
            model_path = os.path.join(cfg["paths"]["model_weights"], "final_model.keras")
            from src.model.inference import run_inference
            mask_dir = cfg["paths"]["masks"]
            Path(mask_dir).mkdir(parents=True, exist_ok=True)
            mask_path = os.path.join(mask_dir, f"{event_id}_mask.tif")
            run_inference(saved_upload, mask_path, model_path)
        else:
            mask_path = saved_upload

        # Step 2: Land Cover GIS Overlay
        lc_path = os.path.join(cfg["paths"]["land_cover"], "land_cover_final.tif")
        from src.gis.overlay import run_overlay_pipeline
        overlay_dir = os.path.join(cfg["paths"]["outputs"], "overlay")
        df, flood_gdf, overlay_paths, land_cover_source = run_overlay_pipeline(
            mask_path, lc_path, overlay_dir, event_id
        )

        # Step 3: Impact Assessment
        from src.assessment.impact import run_assessment_pipeline
        assessment_dir = os.path.join(cfg["paths"]["outputs"], "assessment")
        assessment = run_assessment_pipeline(
            overlay_paths["csv"], assessment_dir, event_id, event_date,
            land_cover_source=land_cover_source,
        )

        # Step 4: Interactive GIS Map
        from src.gis.map_generator import generate_map
        map_path = os.path.join(cfg["paths"]["outputs"], f"{event_id}_map.html")
        generate_map(
            overlay_paths["geojson"], overlay_paths["csv"],
            map_path, event_id, event_date
        )

        # Step 5: PDF Report
        from src.reports.pdf_report import generate_pdf_report
        report_dir  = os.path.join(cfg["paths"]["outputs"], "reports")
        report_path = generate_pdf_report(assessment, df, report_dir)

        return jsonify({
            "success":         True,
            "event_id":        event_id,
            "overall_risk":    assessment["overall_risk"],
            "total_flood_km2": assessment["total_flood_km2"],
            "alert_required":  assessment["alert_required"],
            "land_cover_is_synthetic": assessment.get("land_cover_is_synthetic", False),
            "map_url":         f"/api/map/{event_id}",
            "report_url":      f"/api/report/{event_id}",
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/run_demo", methods=["POST"])
def run_demo():
    """
    1-Click demo runner for evaluator testing.
    'kerala': Kerala flood mask with real ESA WorldCover
    'assam': Sentinel-1 SAR imagery with Attention U-Net AI model inference
    """
    try:
        data      = request.get_json(silent=True) or {}
        demo_type = data.get("demo", "kerala").lower()
        now_str   = datetime.now().strftime("%Y%m%d_%H%M%S")

        if demo_type == "kerala":
            sample_mask = "data/samples/kerala_flood_mask.tif"
            event_id    = f"demo_kerala_{now_str}"
            event_date  = "2018-08-16"
            
            # Direct assessment on Kerala sample mask
            lc_path = os.path.join(cfg["paths"]["land_cover"], "land_cover_final.tif")
            from src.gis.overlay import run_overlay_pipeline
            overlay_dir = os.path.join(cfg["paths"]["outputs"], "overlay")
            df, flood_gdf, overlay_paths, land_cover_source = run_overlay_pipeline(
                sample_mask, lc_path, overlay_dir, event_id
            )
        elif demo_type == "bihar":
            sample_mask = "data/samples/bihar_gangetic_flood_mask.tif"
            event_id    = f"demo_bihar_gee_{now_str}"
            event_date  = "2024-07-15"
            
            # Direct assessment on Bihar Gangetic plains sample mask (GEE export simulation)
            lc_path = os.path.join(cfg["paths"]["land_cover"], "land_cover_final.tif")
            from src.gis.overlay import run_overlay_pipeline
            overlay_dir = os.path.join(cfg["paths"]["outputs"], "overlay")
            df, flood_gdf, overlay_paths, land_cover_source = run_overlay_pipeline(
                sample_mask, lc_path, overlay_dir, event_id
            )
        else:
            # Assam demo: Run Attention U-Net AI inference on Sentinel-1 SAR tile
            sample_img = "data/processed/sentinel1/tiles/1018317_image.tif"
            event_id   = f"demo_assam_ai_{now_str}"
            event_date = "2020-07-22"
            model_path = os.path.join(cfg["paths"]["model_weights"], "final_model.keras")
            
            from src.model.inference import run_inference
            mask_dir = cfg["paths"]["masks"]
            Path(mask_dir).mkdir(parents=True, exist_ok=True)
            mask_path = os.path.join(mask_dir, f"{event_id}_mask.tif")
            run_inference(sample_img, mask_path, model_path)
            
            lc_path = os.path.join(cfg["paths"]["land_cover"], "land_cover_final.tif")
            from src.gis.overlay import run_overlay_pipeline
            overlay_dir = os.path.join(cfg["paths"]["outputs"], "overlay")
            df, flood_gdf, overlay_paths, land_cover_source = run_overlay_pipeline(
                mask_path, lc_path, overlay_dir, event_id
            )

        # Assessment
        from src.assessment.impact import run_assessment_pipeline
        assessment_dir = os.path.join(cfg["paths"]["outputs"], "assessment")
        assessment = run_assessment_pipeline(
            overlay_paths["csv"], assessment_dir, event_id, event_date,
            land_cover_source=land_cover_source,
        )

        # Map
        from src.gis.map_generator import generate_map
        map_path = os.path.join(cfg["paths"]["outputs"], f"{event_id}_map.html")
        generate_map(
            overlay_paths["geojson"], overlay_paths["csv"],
            map_path, event_id, event_date
        )

        # PDF Report
        from src.reports.pdf_report import generate_pdf_report
        report_dir  = os.path.join(cfg["paths"]["outputs"], "reports")
        report_path = generate_pdf_report(assessment, df, report_dir)

        return jsonify({
            "success":         True,
            "event_id":        event_id,
            "overall_risk":    assessment["overall_risk"],
            "total_flood_km2": assessment["total_flood_km2"],
            "alert_required":  assessment["alert_required"],
            "land_cover_is_synthetic": assessment.get("land_cover_is_synthetic", False),
            "map_url":         f"/api/map/{event_id}",
            "report_url":      f"/api/report/{event_id}",
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/gee/presets", methods=["GET"])
def get_gee_presets():
    """Return pre-configured regional presets for Google Earth Engine."""
    from src.data.gee_exporter import GEE_PRESETS
    return jsonify(GEE_PRESETS)


@app.route("/api/gee/script", methods=["POST"])
def get_gee_script():
    """Generate GEE JavaScript code for given coordinates and dates."""
    from src.data.gee_exporter import generate_gee_javascript
    data = request.get_json(silent=True) or {}
    bbox = data.get("bbox", [86.5, 25.5, 87.1, 26.0])
    date_start = data.get("date_start", "2024-07-01")
    date_end = data.get("date_end", "2024-07-20")
    mode = data.get("mode", "image")
    description = data.get("description", "Flooded_Area_S1_SAR")
    script = generate_gee_javascript(bbox, date_start, date_end, mode, description)
    return jsonify({"success": True, "script": script})


@app.route("/api/gee/fetch", methods=["POST"])
def fetch_gee_image():
    """Directly fetch a cropped GeoTIFF using GEE Python API if authenticated."""
    from src.data.gee_exporter import fetch_via_gee_python
    data = request.get_json(silent=True) or {}
    bbox = data.get("bbox", [86.5, 25.5, 87.1, 26.0])
    date_start = data.get("date_start", "2024-07-01")
    date_end = data.get("date_end", "2024-07-20")
    mode = data.get("mode", "image")
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"gee_export_{now_str}.tif"
    output_dir = os.path.join(cfg["paths"]["raw_data"], "uploads")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = os.path.join(output_dir, output_filename)

    res = fetch_via_gee_python(bbox, date_start, date_end, out_path, mode=mode)
    return jsonify(res)


@app.route("/api/gee/run_event", methods=["POST"])
def gee_run_event():
    """
    Fetch + assess a before/during/after flood event live via Earth Engine
    (src/data/gee_ingest.py). Requires one-time local setup — see
    check_gee_auth.py in the project root.

    NOTE: this call is synchronous and can take a while (Earth Engine scene
    search + imagery download for up to 3 periods) — the request will just
    block until it's done. Fine for a single-user local demo; a real
    deployment would want to run this as a background job instead.
    """
    try:
        data = request.get_json(silent=True) or {}
        bbox = data.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox)):
            return jsonify({"success": False, "error": "bbox must be [min_lon, min_lat, max_lon, max_lat]"}), 400
        during = data.get("during")
        if not during:
            return jsonify({"success": False, "error": "'during' date is required (before/after are optional)"}), 400
        before = data.get("before") or None
        after = data.get("after") or None
        event_id = sanitize_event_id(data.get("event_id", ""), prefix="gee_event")

        from src.data.gee_ingest import run_gee_event
        result = run_gee_event(bbox, before, during, after, event_id, config_path="config.yaml")

        if result.get("overall_status") in ("no_data", "no_model"):
            return jsonify(result)

        return jsonify({
            "success": True,
            "event_id": event_id,
            "overall_risk": result["overall_risk"],
            "total_flood_km2": result["total_flood_km2"],
            "alert_required": result["alert_required"],
            "land_cover_is_synthetic": result.get("land_cover_is_synthetic", False),
            "gee_ingestion": result.get("gee_ingestion"),
            "map_url": f"/api/map/{event_id}",
            "report_url": f"/api/report/{event_id}",
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/gee/multitemporal/check", methods=["POST"])
def check_multitemporal_availability():
    """
    Check satellite pass availability across 3 periods (Before, During, After).
    Queries Microsoft Planetary Computer STAC (free, zero auth required).
    Applies adaptive window expansion (+/- 5 days) if no passes initially found.
    """
    try:
        from src.data.gee_multitemporal import analyze_multitemporal_availability
        data = request.get_json(silent=True) or {}
        bbox = data.get("bbox", [86.5, 25.5, 87.1, 26.0])
        before = data.get("before", ["2024-06-01", "2024-06-30"])
        during = data.get("during", ["2024-07-01", "2024-07-20"])
        after = data.get("after") or None

        availability = analyze_multitemporal_availability(bbox, before, during, after)
        return jsonify({"success": True, "availability": availability})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/gee/multitemporal/script", methods=["POST"])
def get_multitemporal_script():
    """
    Generate production-ready Google Earth Engine JavaScript code for 3-period
    SAR change detection with Sentinel-2 optical fallback and permanent water removal.
    """
    try:
        from src.data.gee_multitemporal import generate_multitemporal_gee_javascript
        data = request.get_json(silent=True) or {}
        bbox = data.get("bbox", [86.5, 25.5, 87.1, 26.0])
        before = data.get("before", ["2024-06-01", "2024-06-30"])
        during = data.get("during", ["2024-07-01", "2024-07-20"])
        after = data.get("after") or None
        aoi_name = data.get("aoi_name", "MultiTemporal_Study_Area")

        script = generate_multitemporal_gee_javascript(bbox, before, during, after, aoi_name=aoi_name)
        return jsonify({"success": True, "script": script})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/gee/multitemporal/run", methods=["POST"])
@app.route("/api/gee/multitemporal/analyze", methods=["POST"])
def run_multitemporal_pipeline():
    """
    Execute end-to-end 3-period multi-temporal flood and land cover recovery assessment.
    1. Checks satellite availability via Planetary Computer STAC.
    2. If 0 passes exist after retry/expansion, returns graceful NO_DATA response.
    3. Runs full multi-temporal analysis (Before baseline vs During peak vs After recession).
    4. Overlays onto real ESA WorldCover 10m land cover.
    5. Generates interactive 4-layer Leaflet map and PDF report.
    """
    try:
        from src.data.gee_multitemporal import analyze_multitemporal_availability, run_multitemporal_analysis
        data = request.get_json(silent=True) or {}
        bbox = data.get("bbox", [86.5, 25.5, 87.1, 26.0])
        before = data.get("before", ["2024-06-01", "2024-06-30"])
        during = data.get("during", ["2024-07-01", "2024-07-20"])
        after = data.get("after") or None
        aoi_name = data.get("aoi_name", "Bihar Koshi Basin")
        event_id = sanitize_event_id(data.get("event_id", ""), prefix="multitemporal")

        # Step 1: Check availability
        avail = analyze_multitemporal_availability(bbox, before, during, after)
        if not avail.get("ready_for_analysis"):
            return jsonify({
                "success": False,
                "status": "NO_DATA",
                "message": "No satellite passes available for this AOI and date window after adaptive retries. Please expand the dates or choose an alternate AOI.",
                "availability": avail
            })

        # Step 2: Run multi-temporal analysis
        result = run_multitemporal_analysis(
            bbox=bbox,
            before_dates=before,
            during_dates=during,
            after_dates=after,
            aoi_name=aoi_name,
            event_id=event_id
        )
        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/gee/multitemporal/benchmark", methods=["GET", "POST"])
def get_multitemporal_benchmark():
    """Return pre-computed or instant baseline benchmark for the Multi-Temporal Lab."""
    try:
        from src.data.gee_multitemporal import simulate_multitemporal_koshi_benchmark
        result = simulate_multitemporal_koshi_benchmark(event_id="multitemporal_bihar_benchmark")
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/gee/thumbnail/<label>")
def serve_gee_thumbnail(label):
    """
    Serve a GEE ingestion preview PNG. The `path` query param is a
    server-generated path from a prior /api/gee/run_event response — but it
    still comes from the client on this request, so it's re-validated here
    (never trust a client-supplied path directly, see the fix in
    src/webapp/app.py's run_pipeline()): the resolved absolute path must
    land inside outputs/gee_ingestion/, nowhere else.
    """
    raw_path = request.args.get("path", "")
    outputs_root = os.path.abspath(os.path.join(cfg["paths"]["outputs"], "gee_ingestion"))
    candidate = os.path.abspath(raw_path)
    if not (candidate == outputs_root or candidate.startswith(outputs_root + os.sep)):
        abort(400, description="Invalid thumbnail path.")
    if not Path(candidate).is_file():
        abort(404, description="Thumbnail not found.")
    return send_file(candidate)


@app.route("/api/events/clear", methods=["POST"])
def clear_events():
    """Clear past custom test events and outputs, keeping standard benchmarks intact."""
    try:
        outputs_dir = cfg["paths"]["outputs"]
        deleted_count = 0
        
        # Clean assessment JSONs except base demos
        assessment_dir = os.path.join(outputs_dir, "assessment")
        if Path(assessment_dir).exists():
            for jf in Path(assessment_dir).glob("*.json"):
                if not jf.name.startswith("event_kerala_2018"):
                    try:
                        jf.unlink()
                        deleted_count += 1
                    except Exception:
                        pass

        # Clean overlay files
        overlay_dir = os.path.join(outputs_dir, "overlay")
        if Path(overlay_dir).exists():
            for f in Path(overlay_dir).glob("*.*"):
                if "event_kerala_2018" not in f.name:
                    try:
                        f.unlink()
                    except Exception:
                        pass

        # Clean reports
        reports_dir = os.path.join(outputs_dir, "reports")
        if Path(reports_dir).exists():
            for f in Path(reports_dir).glob("*.pdf"):
                if "event_kerala_2018" not in f.name:
                    try:
                        f.unlink()
                    except Exception:
                        pass

        # Clean maps
        for f in Path(outputs_dir).glob("*_map.html"):
            if "event_kerala_2018" not in f.name:
                try:
                    f.unlink()
                except Exception:
                    pass

        return jsonify({"success": True, "deleted_count": deleted_count})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── Citizen Emergency SOS & Safe Shelters API ─────────────────────────────────

def _citizen_store_path() -> Path:
    out_dir = Path(cfg["paths"]["outputs"])
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / "citizen_hub.json"


def _seed_shelters_list() -> list:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    return [
        {
            "id": "sh_assam_1",
            "name": "Majuli Govt. Higher Secondary School",
            "category": "School",
            "lat": 26.9520,
            "lon": 94.1650,
            "capacity": 450,
            "facilities": ["Medical Aid", "Food & Water", "Elevated Ground"],
            "status": "Open",
            "created_at": now_str,
        },
        {
            "id": "sh_assam_2",
            "name": "Jorhat Engineering College Relief Campus",
            "category": "College",
            "lat": 26.7465,
            "lon": 94.2480,
            "capacity": 850,
            "facilities": ["Medical Aid", "Food & Water", "Power Backup", "Rescue Boat"],
            "status": "Open",
            "created_at": now_str,
        },
        {
            "id": "sh_bihar_1",
            "name": "Saharsa Zila School Evacuation Center",
            "category": "School",
            "lat": 25.8835,
            "lon": 86.6006,
            "capacity": 600,
            "facilities": ["Medical Aid", "Food & Water"],
            "status": "Open",
            "created_at": now_str,
        },
        {
            "id": "sh_kerala_1",
            "name": "Aluva Union Christian College Safe Camp",
            "category": "College",
            "lat": 10.1258,
            "lon": 76.3340,
            "capacity": 700,
            "facilities": ["Medical Aid", "Food & Water", "Power Backup"],
            "status": "Open",
            "created_at": now_str,
        },
        {
            "id": "sh_blr_bit",
            "name": "Bangalore Institute of Technology (BIT) Relief Campus",
            "category": "College",
            "lat": 12.9549,
            "lon": 77.5738,
            "capacity": 900,
            "facilities": ["Medical Aid", "Food & Water", "Power Backup", "Elevated Building"],
            "status": "Open",
            "created_at": now_str,
        },
        {
            "id": "sh_blr_natcol",
            "name": "National College, Basavanagudi",
            "category": "College",
            "lat": 12.9499,
            "lon": 77.5734,
            "capacity": 700,
            "facilities": ["Medical Aid", "Food & Water", "Elevated Building"],
            "status": "Open",
            "created_at": now_str,
        },
        {
            "id": "sh_blr_bmsce",
            "name": "BMS College of Engineering, Basavanagudi",
            "category": "College",
            "lat": 12.9410,
            "lon": 77.5655,
            "capacity": 1200,
            "facilities": ["Medical Aid", "Food & Water", "Power Backup"],
            "status": "Open",
            "created_at": now_str,
        },
        {
            "id": "sh_blr_stjosephs",
            "name": "St. Joseph's Boys' High School",
            "category": "School",
            "lat": 12.9718,
            "lon": 77.6001,
            "capacity": 600,
            "facilities": ["Medical Aid", "Food & Water"],
            "status": "Open",
            "created_at": now_str,
        },
        {
            "id": "sh_blr_bishopcotton",
            "name": "Bishop Cotton Boys' School",
            "category": "School",
            "lat": 12.9693,
            "lon": 77.5997,
            "capacity": 650,
            "facilities": ["Medical Aid", "Food & Water", "Power Backup"],
            "status": "Open",
            "created_at": now_str,
        },
        {
            "id": "sh_blr_vijaya",
            "name": "Vijaya College, Jayanagar",
            "category": "College",
            "lat": 12.9369,
            "lon": 77.5801,
            "capacity": 750,
            "facilities": ["Medical Aid", "Food & Water"],
            "status": "Open",
            "created_at": now_str,
        },
    ]


def _get_pg_conn():
    db_url = (os.environ.get("DATABASE_URL") or "").strip()
    if not db_url:
        return None
    if db_url.startswith("postgres://"):
        db_url = "postgresql://" + db_url[len("postgres://"):]
    import psycopg2
    conn = psycopg2.connect(db_url)
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS citizen_emergencies (
                id TEXT PRIMARY KEY,
                payload JSONB NOT NULL,
                created_seq BIGSERIAL
            );
            CREATE TABLE IF NOT EXISTS citizen_shelters (
                id TEXT PRIMARY KEY,
                payload JSONB NOT NULL,
                created_seq BIGSERIAL
            );
        """)
    conn.commit()
    return conn


def _load_citizen_store() -> dict:
    try:
        conn = _get_pg_conn()
        if conn is not None:
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT payload FROM citizen_emergencies ORDER BY created_seq DESC")
                    emergencies = [row[0] for row in cur.fetchall()]
                    cur.execute("SELECT payload FROM citizen_shelters ORDER BY created_seq DESC")
                    shelters = [row[0] for row in cur.fetchall()]
                    existing_ids = {s.get("id") for s in shelters}
                    missing_seeds = [s for s in _seed_shelters_list() if s["id"] not in existing_ids]
                    if missing_seeds:
                        for s in missing_seeds:
                            cur.execute(
                                "INSERT INTO citizen_shelters (id, payload) VALUES (%s, %s) ON CONFLICT (id) DO NOTHING",
                                (s["id"], json.dumps(s)),
                            )
                        conn.commit()
                        shelters = missing_seeds + shelters
                return {"emergencies": emergencies, "shelters": shelters}
            finally:
                conn.close()
    except Exception:
        pass

    store_path = _citizen_store_path()
    if store_path.exists():
        try:
            with open(store_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    data.setdefault("emergencies", [])
                    data.setdefault("shelters", [])
                    existing_ids = {s.get("id") for s in data["shelters"]}
                    missing_seeds = [s for s in _seed_shelters_list() if s["id"] not in existing_ids]
                    if missing_seeds:
                        data["shelters"] = missing_seeds + data["shelters"]
                        _save_citizen_store(data)
                    return data
        except Exception:
            pass

    seed_data = {"emergencies": [], "shelters": _seed_shelters_list()}
    _save_citizen_store(seed_data)
    return seed_data


def _save_citizen_store(data: dict) -> None:
    try:
        conn = _get_pg_conn()
        if conn is not None:
            try:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM citizen_emergencies")
                    for r in reversed(data.get("emergencies", [])):
                        cur.execute(
                            "INSERT INTO citizen_emergencies (id, payload) VALUES (%s, %s)",
                            (r["id"], json.dumps(r)),
                        )
                    cur.execute("DELETE FROM citizen_shelters")
                    for s in reversed(data.get("shelters", [])):
                        cur.execute(
                            "INSERT INTO citizen_shelters (id, payload) VALUES (%s, %s)",
                            (s["id"], json.dumps(s)),
                        )
                conn.commit()
                return
            finally:
                conn.close()
    except Exception:
        pass

    store_path = _citizen_store_path()
    with open(store_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


@app.route("/api/citizen/data", methods=["GET"])
def get_citizen_data():
    """Return all citizen emergency SOS reports and marked safe shelters."""
    data = _load_citizen_store()
    return jsonify({"success": True, **data})


@app.route("/api/citizen/emergency/track", methods=["GET"])
def track_citizen_emergency():
    """Track citizen SOS status by SOS ID or phone number."""
    q = (request.args.get("q") or "").strip().lower()
    if not q:
        return jsonify({"success": False, "error": "Enter your SOS ID or phone number."}), 400
    data = _load_citizen_store()
    matches = [
        r for r in data.get("emergencies", [])
        if q == str(r.get("id", "")).lower()
        or (r.get("phone") and q in str(r.get("phone", "")).lower())
    ]
    return jsonify({"success": True, "matches": matches})


@app.route("/api/citizen/emergency/export", methods=["GET"])
def export_citizen_emergencies_csv():
    """Export all citizen SOS reports as CSV (Admin only)."""
    if not session.get("admin_logged_in"):
        return jsonify({"success": False, "error": "Admin login required."}), 401
    import csv
    import io
    from flask import Response

    data = _load_citizen_store()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["id", "type", "status", "name", "phone", "people_count", "lat", "lon", "notes", "created_at"])
    for r in data.get("emergencies", []):
        writer.writerow([
            r.get("id", ""),
            r.get("type", ""),
            r.get("status", ""),
            r.get("name", ""),
            r.get("phone", ""),
            r.get("people_count", 1),
            r.get("lat", ""),
            r.get("lon", ""),
            r.get("notes", ""),
            r.get("created_at", ""),
        ])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=citizen_sos_reports.csv"},
    )


@app.route("/api/citizen/emergency", methods=["POST"])
def create_citizen_emergency():
    """Submit a citizen emergency report with exact lat/lon coordinates."""
    payload = request.get_json(silent=True) or {}
    req_type = str(payload.get("type", "")).strip()
    if req_type not in ("medical", "stranded", "shelter_needed"):
        return jsonify({"success": False, "error": "Invalid emergency type."}), 400

    try:
        lat = float(payload.get("lat"))
        lon = float(payload.get("lon"))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "Valid latitude and longitude are required."}), 400

    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return jsonify({"success": False, "error": "Coordinates out of valid range."}), 400

    try:
        people_count = max(1, int(payload.get("people_count", 1)))
    except (TypeError, ValueError):
        people_count = 1

    data = _load_citizen_store()
    report = {
        "id": f"sos_{datetime.now().strftime('%Y%m%d%H%M%S%f')[:18]}",
        "type": req_type,
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "name": str(payload.get("name") or "Anonymous Citizen").strip()[:80],
        "phone": str(payload.get("phone") or "").strip()[:30],
        "people_count": people_count,
        "notes": str(payload.get("notes") or "").strip()[:300],
        "status": "Active",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    data["emergencies"].insert(0, report)
    _save_citizen_store(data)
    return jsonify({"success": True, "report": report})


@app.route("/api/citizen/emergency/<report_id>", methods=["PATCH", "DELETE"])
def update_citizen_emergency(report_id):
    """Update emergency status (Active / Dispatched / Resolved) or delete (Admin only)."""
    if not session.get("admin_logged_in"):
        return jsonify({"success": False, "error": "Admin login required."}), 401
    data = _load_citizen_store()
    if request.method == "DELETE":
        data["emergencies"] = [r for r in data["emergencies"] if r.get("id") != report_id]
        _save_citizen_store(data)
        return jsonify({"success": True})

    payload = request.get_json(silent=True) or {}
    new_status = str(payload.get("status", "Resolved")).strip()
    if new_status not in ("Active", "Dispatched", "Resolved"):
        return jsonify({"success": False, "error": "Invalid status."}), 400

    for r in data["emergencies"]:
        if r.get("id") == report_id:
            r["status"] = new_status
            _save_citizen_store(data)
            return jsonify({"success": True, "report": r})

    return jsonify({"success": False, "error": "Report not found."}), 404


@app.route("/api/citizen/shelter", methods=["POST"])
def create_citizen_shelter():
    """Mark a school, college, or safe evacuation area near a flooded region."""
    payload = request.get_json(silent=True) or {}
    name = str(payload.get("name") or "").strip()[:120]
    if not name:
        return jsonify({"success": False, "error": "Shelter / School / College name is required."}), 400

    try:
        lat = float(payload.get("lat"))
        lon = float(payload.get("lon"))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "Valid latitude and longitude are required."}), 400

    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return jsonify({"success": False, "error": "Coordinates out of valid range."}), 400

    category = str(payload.get("category") or "School").strip()
    if category not in ("School", "College", "Community Hall", "Relief Camp"):
        category = "School"

    try:
        capacity = max(10, int(payload.get("capacity", 200)))
    except (TypeError, ValueError):
        capacity = 200

    facilities = payload.get("facilities") or []
    if not isinstance(facilities, list):
        facilities = []

    data = _load_citizen_store()
    shelter = {
        "id": f"sh_{datetime.now().strftime('%Y%m%d%H%M%S%f')[:18]}",
        "name": name,
        "category": category,
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "capacity": capacity,
        "facilities": [str(f)[:40] for f in facilities[:8]],
        "status": "Open",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    data["shelters"].insert(0, shelter)
    _save_citizen_store(data)
    return jsonify({"success": True, "shelter": shelter})


@app.route("/api/citizen/shelter/<shelter_id>", methods=["DELETE"])
def delete_citizen_shelter(shelter_id):
    """Delete a marked shelter (Admin only)."""
    if not session.get("admin_logged_in"):
        return jsonify({"success": False, "error": "Admin login required."}), 401
    data = _load_citizen_store()
    data["shelters"] = [s for s in data["shelters"] if s.get("id") != shelter_id]
    _save_citizen_store(data)
    return jsonify({"success": True})


@app.route("/api/citizen/discover_shelters", methods=["POST"])
def discover_nearby_shelters():
    """Query Photon (OpenStreetMap) for real Schools/Colleges near (lat, lon) and mark them as shelters."""
    import math
    import urllib.request
    import urllib.parse

    payload = request.get_json(silent=True) or {}
    try:
        lat = float(payload.get("lat"))
        lon = float(payload.get("lon"))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "Valid latitude and longitude are required."}), 400

    radius_m = min(max(int(payload.get("radius_m", 5000)), 1000), 25000)
    radius_km = radius_m / 1000.0

    def _haversine_km(lat1, lon1, lat2, lon2):
        r = 6371.0
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
        return r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    candidates = []

    # 1. Primary: OpenStreetMap Overpass API (exact radius search around user's GPS)
    overpass_q = (
        f"[out:json][timeout:8];"
        f"(node[\"amenity\"~\"^(school|college|university)$\"][\"name\"](around:{radius_m},{lat},{lon});"
        f"way[\"amenity\"~\"^(school|college|university)$\"][\"name\"](around:{radius_m},{lat},{lon}););"
        f"out center 30;"
    )
    for ov_url in [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ]:
        if candidates:
            break
        try:
            body = urllib.parse.urlencode({"data": overpass_q}).encode("utf-8")
            req = urllib.request.Request(
                ov_url,
                data=body,
                headers={"User-Agent": "HydroScan-Flood-Portal/1.0"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                ov_data = json.loads(resp.read().decode("utf-8"))
            for el in ov_data.get("elements", []):
                tags = el.get("tags") or {}
                name = (tags.get("name") or "").strip()
                el_lat = el.get("lat") if el.get("lat") is not None else (el.get("center") or {}).get("lat")
                el_lon = el.get("lon") if el.get("lon") is not None else (el.get("center") or {}).get("lon")
                if not name or el_lat is None or el_lon is None:
                    continue
                el_lat, el_lon = float(el_lat), float(el_lon)
                dist = _haversine_km(lat, lon, el_lat, el_lon)
                if dist <= radius_km:
                    amenity = tags.get("amenity", "school")
                    cat = "College" if amenity in ("college", "university") else "School"
                    cap = 650 if cat == "College" else 400
                    candidates.append((dist, {
                        "id": f"osm_{el.get('type', 'n')[0]}_{el.get('id', abs(hash(name)))}",
                        "name": name[:120],
                        "category": cat,
                        "lat": round(el_lat, 6),
                        "lon": round(el_lon, 6),
                        "capacity": cap,
                        "facilities": ["Elevated Building", "Emergency Shelter"],
                        "status": "Open",
                        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    }))
        except Exception:
            continue

    # 2. Fallback: Photon geocoder if Overpass returned nothing
    if not candidates:
        for tag, term, cat, cap in [
            ("amenity:school", "school", "School", 400),
            ("amenity:college", "college", "College", 600),
        ]:
            url = (
                f"https://photon.komoot.io/api/?q={urllib.parse.quote(term)}"
                f"&lat={lat}&lon={lon}&osm_tag={urllib.parse.quote(tag)}&limit=12"
            )
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "HydroScan-Flood-Portal/1.0"})
                with urllib.request.urlopen(req, timeout=8) as resp:
                    osm_data = json.loads(resp.read().decode("utf-8"))
                for feat in osm_data.get("features", []):
                    props = feat.get("properties") or {}
                    coords = (feat.get("geometry") or {}).get("coordinates") or []
                    name = (props.get("name") or "").strip()
                    if not name or len(coords) < 2:
                        continue
                    el_lon, el_lat = float(coords[0]), float(coords[1])
                    dist = _haversine_km(lat, lon, el_lat, el_lon)
                    if dist <= radius_km:
                        candidates.append((dist, {
                            "id": f"osm_{props.get('osm_type', 'n')}_{props.get('osm_id', abs(hash(name)))}",
                            "name": name[:120],
                            "category": cat,
                            "lat": round(el_lat, 6),
                            "lon": round(el_lon, 6),
                            "capacity": cap,
                            "facilities": ["Elevated Building", "Emergency Shelter"],
                            "status": "Open",
                            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        }))
            except Exception:
                continue

    candidates.sort(key=lambda x: x[0])

    data = _load_citizen_store()
    existing_keys = {
        (round(float(s["lat"]), 4), round(float(s["lon"]), 4))
        for s in data["shelters"]
    }

    added = []
    for _, shelter in candidates:
        key = (round(shelter["lat"], 4), round(shelter["lon"], 4))
        if key in existing_keys:
            continue
        data["shelters"].insert(0, shelter)
        existing_keys.add(key)
        added.append(shelter)
        if len(added) >= 10:
            break

    if added:
        _save_citizen_store(data)

    return jsonify({"success": True, "added_count": len(added), "added": added})


# ─── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    fc = cfg["flask"]
    app.run(
        host=fc.get("host", "0.0.0.0"),
        port=fc.get("port", 5000),
        debug=fc.get("debug", False),
    )
