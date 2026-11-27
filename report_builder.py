"""Standalone zero-CDN interactive HTML showcase report builder.

Produces a single self-contained `report.html` alongside `visuals/` that works both:
- Offline directly via `file://` double-click (zero external CDN dependencies)
- Served via FastAPI web console (`/runs/<run_id>/report.html`) with live review persistence
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _safe_json_for_script(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False)
    return raw.replace("</", "<\\/")


def build_html_report(summary: dict[str, Any], records: list[dict[str, Any]], out_html: Path) -> Path:
    payload = {"summary": summary, "records": records}
    json_blob = _safe_json_for_script(payload)
    title_esc = html.escape(str(summary.get("title") or "图像生成质量评测报告"))

    doc = _HTML_TEMPLATE.replace("__PAGE_TITLE__", title_esc).replace("__REPORT_DATA_JSON__", json_blob)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    return out_html


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__PAGE_TITLE__</title>
<style>
:root {
  --bg: #f4f6fa;
  --surface: #ffffff;
  --surface-2: #f8fafc;
  --border: #e2e8f0;
  --border-strong: #cbd5e1;
  --text: #0f172a;
  --text-muted: #475569;
  --text-soft: #64748b;
  --primary: #2563eb;
  --primary-soft: #eff6ff;
  --pass: #059669;
  --pass-bg: #ecfdf5;
  --pass-bd: #a7f3d0;
  --warn: #d97706;
  --warn-bg: #fffbeb;
  --warn-bd: #fde68a;
  --fail: #dc2626;
  --fail-bg: #fef2f2;
  --fail-bd: #fecaca;
  --radius: 12px;
  --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 4px 16px rgba(15, 23, 42, 0.04);
  --font: "Microsoft YaHei", "PingFang SC", "Segoe UI", system-ui, -apple-system, sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: var(--font);
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
a { color: var(--primary); text-decoration: none; }
button, select, input { font-family: inherit; }

/* Top Hero Bar */
.topbar {
  background: linear-gradient(135deg, #0f172a 0%, #1e293b 58%, #1d4ed8 100%);
  color: #f8fafc;
  padding: 22px 28px;
  border-bottom: 1px solid rgba(255,255,255,0.08);
}
.topbar-inner {
  max-width: 1480px;
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 16px;
}
.eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #93c5fd;
  margin-bottom: 6px;
}
.scenario-pill {
  background: rgba(59, 130, 246, 0.25);
  border: 1px solid rgba(147, 197, 253, 0.45);
  color: #dbeafe;
  padding: 2px 10px;
  border-radius: 999px;
  font-weight: 600;
}
.mode-pill {
  background: rgba(16, 185, 129, 0.22);
  border: 1px solid rgba(110, 231, 183, 0.45);
  color: #d1fae5;
  padding: 2px 10px;
  border-radius: 999px;
  font-weight: 600;
}
.mode-pill.cv-only {
  background: rgba(245, 158, 11, 0.22);
  border-color: rgba(252, 211, 77, 0.5);
  color: #fef3c7;
}
.topbar h1 {
  margin: 0 0 6px 0;
  font-size: 24px;
  font-weight: 700;
  letter-spacing: -0.01em;
}
.topbar-sub {
  margin: 0;
  font-size: 13px;
  color: #cbd5e1;
  max-width: 820px;
}
.meta-row {
  margin-top: 10px;
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  font-size: 12px;
  color: #94a3b8;
  font-family: var(--mono);
}
.top-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 8px 14px;
  border-radius: 8px;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  transition: all 0.15s ease;
}
.btn:hover { background: #f1f5f9; border-color: var(--border-strong); }
.btn.primary { background: var(--primary); color: #fff; border-color: var(--primary); }
.btn.primary:hover { background: #1d4ed8; }
.btn.ghost-dark {
  background: rgba(255,255,255,0.1);
  color: #f8fafc;
  border-color: rgba(255,255,255,0.22);
}
.btn.ghost-dark:hover { background: rgba(255,255,255,0.18); }

/* Container */
.container {
  max-width: 1480px;
  margin: 0 auto;
  padding: 20px 28px 60px;
}

/* KPI Grid */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 14px;
  margin-bottom: 18px;
}
@media (max-width: 1180px) { .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 720px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 18px;
  box-shadow: var(--shadow);
  position: relative;
  overflow: hidden;
}
.kpi-card::before {
  content: "";
  position: absolute;
  left: 0; top: 0; bottom: 0;
  width: 4px;
  background: var(--primary);
}
.kpi-card.pass::before { background: var(--pass); }
.kpi-card.warn::before { background: var(--warn); }
.kpi-card.fail::before { background: var(--fail); }
.kpi-label { font-size: 12px; color: var(--text-soft); font-weight: 600; margin-bottom: 6px; }
.kpi-val { font-size: 28px; font-weight: 800; font-variant-numeric: tabular-nums; line-height: 1.15; }
.kpi-sub { margin-top: 6px; font-size: 12px; color: var(--text-muted); }

/* Charts Grid */
.charts-grid {
  display: grid;
  grid-template-columns: 1.15fr 1fr 1.05fr;
  gap: 16px;
  margin-bottom: 18px;
}
@media (max-width: 1120px) { .charts-grid { grid-template-columns: 1fr; } }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px 20px;
  box-shadow: var(--shadow);
}
.card-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}
.card-title { font-size: 15px; font-weight: 700; margin: 0; }
.card-hint { font-size: 12px; color: var(--text-soft); }

/* Ref Banner (IR) */
.ref-banner {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 18px;
  margin-bottom: 18px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  box-shadow: var(--shadow);
}
.ref-stats { display: flex; flex-wrap: wrap; gap: 16px; font-size: 13px; }
.ref-stat strong { font-family: var(--mono); color: var(--primary); }

/* Defect Bars */
.defect-list { display: flex; flex-direction: column; gap: 9px; }
.defect-item {
  cursor: pointer;
  padding: 6px 8px;
  border-radius: 8px;
  transition: background 0.15s;
}
.defect-item:hover { background: var(--surface-2); }
.defect-row { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; }
.defect-bar-bg { height: 8px; background: #f1f5f9; border-radius: 999px; overflow: hidden; }
.defect-bar-fg { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #f59e0b, #dc2626); }

/* Toolbar */
.toolbar {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 12px 16px;
  margin-bottom: 16px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  box-shadow: var(--shadow);
  position: sticky;
  top: 8px;
  z-index: 20;
}
.filter-group { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.chip {
  padding: 6px 12px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text-muted);
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.15s;
}
.chip.active { background: var(--primary); color: #fff; border-color: var(--primary); }
.chip.pass.active { background: var(--pass); border-color: var(--pass); }
.chip.warn.active { background: var(--warn); border-color: var(--warn); }
.chip.fail.active { background: var(--fail); border-color: var(--fail); }
.ctrl-select, .ctrl-input {
  padding: 6px 10px;
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  font-size: 13px;
  background: var(--surface);
  color: var(--text);
}

/* Gallery Grid */
.gallery {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(310px, 1fr));
  gap: 16px;
}
.sample-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
  box-shadow: var(--shadow);
  cursor: pointer;
  transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
  display: flex;
  flex-direction: column;
}
.sample-card:hover {
  transform: translateY(-2px);
  border-color: #93c5fd;
  box-shadow: 0 10px 24px rgba(15, 23, 42, 0.09);
}
.thumb-wrap {
  position: relative;
  aspect-ratio: 16 / 11;
  background: #0f172a;
  overflow: hidden;
}
.thumb-wrap img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.verdict-badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.03em;
}
.verdict-PASS { background: var(--pass-bg); color: var(--pass); border: 1px solid var(--pass-bd); }
.verdict-WARN { background: var(--warn-bg); color: var(--warn); border: 1px solid var(--warn-bd); }
.verdict-FAIL { background: var(--fail-bg); color: var(--fail); border: 1px solid var(--fail-bd); }
.thumb-overlay-top {
  position: absolute;
  left: 10px; right: 10px; top: 10px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  pointer-events: none;
}
.score-pill {
  background: rgba(15, 23, 42, 0.82);
  backdrop-filter: blur(4px);
  color: #fff;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
}
.review-mark {
  position: absolute;
  right: 10px; bottom: 10px;
  background: rgba(37, 99, 235, 0.92);
  color: #fff;
  font-size: 11px;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 6px;
}
.card-body { padding: 13px 14px 14px; flex: 1; display: flex; flex-direction: column; gap: 9px; }
.card-fn {
  font-size: 13.5px;
  font-weight: 700;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  font-family: var(--mono);
}
.sub-scores-line {
  display: flex;
  gap: 10px;
  font-size: 11.5px;
  color: var(--text-soft);
  font-family: var(--mono);
}
.tags-wrap { display: flex; flex-wrap: wrap; gap: 5px; }
.dtag {
  font-size: 11px;
  font-weight: 600;
  padding: 2px 7px;
  border-radius: 6px;
  background: #fef2f2;
  color: #b91c1c;
  border: 1px solid #fecaca;
}
.dtag.ok { background: #ecfdf5; color: #047857; border-color: #a7f3d0; }
.mini-bars { display: grid; grid-template-columns: repeat(5, 1fr); gap: 4px; margin-top: auto; }
.mini-bar-col { display: flex; flex-direction: column; gap: 2px; }
.mini-bar-track { height: 5px; background: #e2e8f0; border-radius: 99px; overflow: hidden; }
.mini-bar-fill { height: 100%; border-radius: 99px; }
.mini-bar-lbl { font-size: 10px; color: var(--text-soft); text-align: center; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* Table View */
.table-wrap {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow-x: auto;
  box-shadow: var(--shadow);
}
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }
th { background: var(--surface-2); font-weight: 700; color: var(--text-muted); white-space: nowrap; }
tbody tr { cursor: pointer; }
tbody tr:hover { background: #f8fafc; }

/* Modal Lightbox */
.modal-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(15, 23, 42, 0.72);
  backdrop-filter: blur(4px);
  z-index: 100;
  display: none;
  align-items: center;
  justify-content: center;
  padding: 20px;
}
.modal-backdrop.open { display: flex; }
.modal {
  width: min(1440px, 96vw);
  height: 92vh;
  background: var(--surface);
  border-radius: 16px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  box-shadow: 0 25px 60px rgba(0,0,0,0.35);
}
.modal-head {
  padding: 12px 20px;
  border-bottom: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  background: var(--surface-2);
  flex-shrink: 0;
}
.modal-title { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; font-family: var(--mono); }
.modal-body {
  display: grid;
  grid-template-columns: 1.48fr 1fr;
  overflow: hidden;
  flex: 1;
  min-height: 0;
}
@media (max-width: 980px) { .modal-body { grid-template-columns: 1fr; overflow-y: auto; } }
.modal-left {
  background: #0f172a;
  padding: 12px 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  overflow: hidden;
  min-height: 0;
}
.view-tabs { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; flex-shrink: 0; }
.view-hint { margin-left: auto; font-size: 11.5px; color: #94a3b8; }
.vtab {
  padding: 5px 12px;
  border-radius: 7px;
  border: 1px solid rgba(255,255,255,0.18);
  background: rgba(255,255,255,0.08);
  color: #cbd5e1;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
.vtab.active { background: var(--primary); color: #fff; border-color: var(--primary); }
.stage-box {
  position: relative;
  flex: 1;
  min-height: 0;
  display: flex;
  flex-direction: column;
  align-items: stretch;
  justify-content: flex-start;
  background: #0b1220;
  border: 1px solid rgba(148,163,184,0.14);
  border-radius: 10px;
  overflow-y: auto;
  padding: 12px;
  gap: 12px;
}
.stage-box.centered-stage {
  align-items: center;
  justify-content: center;
}
.stage-box > img.solo-img {
  width: 100%;
  max-height: 76vh;
  object-fit: contain;
  border-radius: 8px;
  background: #020617;
  cursor: zoom-in;
  display: block;
}
.overview-panel {
  background: #020617;
  border: 1px solid rgba(148,163,184,0.18);
  border-radius: 10px;
  padding: 8px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.panel-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 12px;
  font-weight: 600;
  color: #cbd5e1;
  padding: 0 4px;
}
.panel-bar span.sub { color: #94a3b8; font-weight: 500; font-size: 11.5px; }
.overview-panel img {
  width: 100%;
  max-height: 50vh;
  object-fit: contain;
  border-radius: 6px;
  cursor: zoom-in;
  display: block;
}
.crop-section {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.crop-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
  gap: 10px;
}
.crop-grid.large {
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
}
.crop-tile {
  background: #111c33;
  border: 1px solid #263652;
  border-top: 3px solid var(--pass);
  border-radius: 10px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  cursor: pointer;
  transition: transform 0.14s ease, border-color 0.14s ease, box-shadow 0.14s ease;
}
.crop-tile.t-WARN { border-top-color: var(--warn); }
.crop-tile.t-FAIL { border-top-color: var(--fail); }
.crop-tile:hover {
  transform: translateY(-1px);
  border-color: #60a5fa;
  box-shadow: 0 6px 18px rgba(0,0,0,0.35);
}
.crop-tile-imgwrap {
  position: relative;
  width: 100%;
  aspect-ratio: 1 / 1;
  background: #020617;
  overflow: hidden;
}
.crop-tile-imgwrap img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.crop-zoom-btn {
  position: absolute;
  right: 8px;
  bottom: 8px;
  background: rgba(15,23,42,0.82);
  color: #f8fafc;
  border: 1px solid rgba(255,255,255,0.22);
  border-radius: 6px;
  padding: 2px 7px;
  font-size: 11px;
  font-weight: 600;
  cursor: zoom-in;
}
.crop-tile-meta {
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.crop-tile-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: #e2e8f0;
  font-family: var(--mono);
  font-weight: 700;
}
.surf-pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11px;
  font-weight: 600;
  padding: 2px 7px;
  border-radius: 6px;
  width: fit-content;
  background: rgba(16,185,129,0.16);
  color: #6ee7b7;
  border: 1px solid rgba(16,185,129,0.35);
}
.surf-pill.bad {
  background: rgba(220,38,38,0.22);
  color: #fca5a5;
  border-color: rgba(248,113,113,0.45);
}
.surf-pill-light {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11px;
  font-weight: 600;
  padding: 2px 7px;
  border-radius: 6px;
  background: #ecfdf5;
  color: #047857;
  border: 1px solid #a7f3d0;
}
.surf-pill-light.bad {
  background: #fef2f2;
  color: #b91c1c;
  border-color: #fecaca;
}
.obj-card.active-highlight {
  box-shadow: 0 0 0 2px var(--primary), 0 8px 20px rgba(37,99,235,0.18);
  transition: box-shadow 0.2s ease;
}
.human-badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11px;
  font-weight: 700;
  padding: 2px 7px;
  border-radius: 6px;
  background: #dbeafe;
  color: #1d4ed8;
  border: 1px solid #93c5fd;
}
.human-badge-dark {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 10.5px;
  font-weight: 700;
  padding: 2px 6px;
  border-radius: 5px;
  background: rgba(37,99,235,0.28);
  color: #93c5fd;
  border: 1px solid rgba(96,165,250,0.45);
}
.edit-toggle-btn {
  padding: 3px 9px;
  border-radius: 6px;
  border: 1px solid #93c5fd;
  background: #eff6ff;
  color: #1d4ed8;
  font-size: 11.5px;
  font-weight: 700;
  cursor: pointer;
  transition: all 0.14s ease;
}
.edit-toggle-btn:hover { background: #2563eb; color: #fff; border-color: #2563eb; }
.override-editor {
  margin-top: 6px;
  padding: 12px;
  border-radius: 10px;
  background: #ffffff;
  border: 1.5px solid #93c5fd;
  box-shadow: 0 4px 14px rgba(37, 99, 235, 0.10);
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.override-quick-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.qfix-btn {
  padding: 4px 9px;
  border-radius: 6px;
  border: 1px solid #a7f3d0;
  background: #ecfdf5;
  color: #047857;
  font-size: 11.5px;
  font-weight: 700;
  cursor: pointer;
}
.qfix-btn:hover { background: #059669; color: #fff; border-color: #059669; }
.ov-slider-row {
  display: grid;
  grid-template-columns: 98px 1fr 56px;
  align-items: center;
  gap: 8px;
  font-size: 12px;
}
.ov-slider-row input[type="range"] { width: 100%; accent-color: var(--primary); }
.ov-slider-row input[type="number"] {
  width: 56px;
  padding: 3px 5px;
  border: 1px solid var(--border-strong);
  border-radius: 6px;
  font-family: var(--mono);
  font-size: 12px;
  font-weight: 700;
  text-align: center;
}
.ov-tag-pool {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}
.ov-tag-chip {
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  border: 1px solid var(--border-strong);
  background: var(--surface-2);
  color: var(--text-muted);
  cursor: pointer;
  user-select: none;
}
.ov-tag-chip.on {
  background: #fef2f2;
  color: #b91c1c;
  border-color: #f87171;
}
.ov-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding-top: 6px;
  border-top: 1px dashed var(--border);
}
.ov-preview {
  font-size: 12.5px;
  font-weight: 800;
  font-family: var(--mono);
}
.toast-msg {
  position: fixed;
  right: 22px;
  bottom: 22px;
  z-index: 300;
  background: #0f172a;
  color: #f8fafc;
  border: 1px solid #38bdf8;
  padding: 10px 16px;
  border-radius: 10px;
  font-size: 13px;
  font-weight: 600;
  box-shadow: 0 12px 30px rgba(0,0,0,0.35);
  opacity: 0;
  transform: translateY(10px);
  pointer-events: none;
  transition: all 0.2s ease;
}
.toast-msg.show { opacity: 1; transform: translateY(0); }
.split-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
  width: 100%;
}
.split-pane { text-align: center; background: #020617; border-radius: 8px; padding: 8px; }
.split-pane img { width: 100%; max-height: 62vh; object-fit: contain; border-radius: 6px; cursor: zoom-in; }
.split-cap { color: #94a3b8; font-size: 12px; margin-top: 6px; }
/* Fullscreen Image Zoom Lightbox */
.zoom-lightbox {
  position: fixed;
  inset: 0;
  background: rgba(2, 6, 23, 0.9);
  backdrop-filter: blur(4px);
  z-index: 200;
  display: none;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 20px;
  gap: 10px;
  cursor: zoom-out;
}
.zoom-lightbox.open { display: flex; }
.zoom-lightbox img {
  max-width: 92vw;
  max-height: 86vh;
  object-fit: contain;
  border-radius: 8px;
  box-shadow: 0 20px 60px rgba(0,0,0,0.6);
}
.zoom-lightbox-cap {
  color: #e2e8f0;
  font-size: 13px;
  font-weight: 600;
  background: rgba(15,23,42,0.8);
  padding: 6px 14px;
  border-radius: 999px;
}

/* Before-After Slider */
.ba-wrap {
  position: relative;
  display: inline-block;
  max-width: 100%;
  max-height: 62vh;
  user-select: none;
  overflow: hidden;
  border-radius: 8px;
}
.ba-wrap img { display: block; max-width: 100%; max-height: 62vh; width: auto; height: auto; }
.ba-after {
  position: absolute;
  inset: 0;
  overflow: hidden;
}
.ba-after img { width: 100%; height: 100%; object-fit: cover; }
.ba-divider {
  position: absolute;
  top: 0; bottom: 0;
  width: 2px;
  background: #38bdf8;
  box-shadow: 0 0 8px rgba(56,189,248,0.8);
  pointer-events: none;
}
.ba-knob {
  position: absolute;
  top: 50%;
  transform: translate(-50%, -50%);
  width: 34px; height: 34px;
  border-radius: 999px;
  background: #0ea5e9;
  color: #fff;
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: 13px;
  box-shadow: 0 2px 10px rgba(0,0,0,0.45);
  pointer-events: none;
}
.ba-range {
  position: absolute;
  inset: 0;
  width: 100%; height: 100%;
  opacity: 0;
  cursor: ew-resize;
  margin: 0;
}
.ba-tag {
  position: absolute;
  top: 10px;
  padding: 3px 9px;
  border-radius: 6px;
  background: rgba(15,23,42,0.75);
  color: #f8fafc;
  font-size: 11.5px;
  font-weight: 700;
  pointer-events: none;
}
.ba-tag.left { left: 10px; }
.ba-tag.right { right: 10px; }

.modal-right {
  padding: 18px 20px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.section-lbl {
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--text-soft);
  margin-bottom: 8px;
}
.summary-box {
  background: var(--primary-soft);
  border: 1px solid #bfdbfe;
  border-radius: 10px;
  padding: 12px 14px;
  font-size: 13.5px;
  color: #1e3a8a;
}
.dim-detail-row { margin-bottom: 9px; }
.dim-detail-top { display: flex; justify-content: space-between; font-size: 12.5px; margin-bottom: 4px; }
.dim-track { height: 9px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
.dim-fill { height: 100%; border-radius: 999px; }
.kv-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
.kv-box {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 7px 10px;
}
.kv-k { font-size: 11px; color: var(--text-soft); }
.kv-v { font-size: 13px; font-weight: 700; font-family: var(--mono); word-break: break-all; }
.review-box {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.review-btns { display: flex; gap: 8px; }
.rbtn {
  flex: 1;
  padding: 7px 10px;
  border-radius: 8px;
  border: 1px solid var(--border-strong);
  background: var(--surface);
  font-weight: 700;
  font-size: 12.5px;
  cursor: pointer;
}
.rbtn.sel-PASS { background: var(--pass); color: #fff; border-color: var(--pass); }
.rbtn.sel-WARN { background: var(--warn); color: #fff; border-color: var(--warn); }
.rbtn.sel-FAIL { background: var(--fail); color: #fff; border-color: var(--fail); }

.obj-table { width: 100%; border-collapse: collapse; font-size: 12px; }
.obj-table th, .obj-table td { padding: 6px 8px; border-bottom: 1px solid var(--border); }
.obj-cards { display: flex; flex-direction: column; gap: 10px; }
.obj-card {
  border: 1px solid var(--border);
  border-left: 4px solid var(--pass);
  border-radius: 10px;
  padding: 10px 12px;
  background: var(--surface-2);
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.obj-card.obj-WARN { border-left-color: var(--warn); background: #fffdf5; }
.obj-card.obj-FAIL { border-left-color: var(--fail); background: #fff7f7; }
.obj-card-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
}
.obj-card-title { display: flex; align-items: center; gap: 6px; font-size: 13px; font-weight: 700; font-family: var(--mono); }
.obj-card-score { font-size: 14px; font-weight: 800; font-family: var(--mono); }
.obj-dim-list { display: flex; flex-direction: column; gap: 5px; }
.obj-dim-row { display: grid; grid-template-columns: 96px 1fr 94px; align-items: center; gap: 8px; font-size: 11.5px; }
.obj-dim-track { height: 7px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
.obj-dim-fill { height: 100%; border-radius: 999px; }
.obj-tele {
  display: flex; flex-wrap: wrap; gap: 6px;
  font-size: 11px; font-family: var(--mono); color: var(--text-soft);
}
.obj-tele span {
  background: var(--surface); border: 1px solid var(--border);
  padding: 1px 6px; border-radius: 5px;
}
.obj-tele span.alert { background: #fef2f2; border-color: #fecaca; color: #b91c1c; font-weight: 700; }
.obj-issue { font-size: 12px; color: var(--text-muted); line-height: 1.45; }
.obj-chip-row { display: flex; flex-wrap: wrap; gap: 5px; }
.obj-mini-chip {
  font-size: 11px; font-family: var(--mono); font-weight: 700;
  padding: 2px 6px; border-radius: 5px;
  border: 1px solid var(--border); background: var(--surface-2);
}
.obj-mini-chip.c-PASS { color: var(--pass); background: var(--pass-bg); border-color: var(--pass-bd); }
.obj-mini-chip.c-WARN { color: var(--warn); background: var(--warn-bg); border-color: var(--warn-bd); }
.obj-mini-chip.c-FAIL { color: var(--fail); background: var(--fail-bg); border-color: var(--fail-bd); }
.empty-state {
  text-align: center;
  padding: 48px 20px;
  color: var(--text-soft);
  background: var(--surface);
  border-radius: var(--radius);
  border: 1px dashed var(--border-strong);
}
@media print {
  .toolbar, .top-actions, .modal-backdrop { display: none !important; }
}
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div>
      <div class="eyebrow">
        <span class="scenario-pill" id="scenarioPill">场景</span>
        <span class="mode-pill" id="modePill">评测模式</span>
        <span id="createdAt"></span>
      </div>
      <h1 id="reportTitle">图像生成质量自动化评测报告</h1>
      <p class="topbar-sub" id="scenarioDesc"></p>
      <div class="meta-row" id="metaRow"></div>
    </div>
    <div class="top-actions">
      <button class="btn ghost-dark" id="exportObjCsvBtn" style="display:none;">⬇ 导出逐目标五维 CSV</button>
      <button class="btn ghost-dark" id="exportCsvBtn">⬇ 导出含复核 CSV</button>
      <button class="btn ghost-dark" id="printBtn">🖨 打印 / 存PDF</button>
    </div>
  </div>
</header>

<main class="container">
  <section class="kpi-grid" id="kpiGrid"></section>
  <section id="refBannerHost"></section>

  <section class="charts-grid">
    <div class="card">
      <div class="card-head">
        <h3 class="card-title">五维核心质量雷达图</h3>
        <span class="card-hint">批次平均分 (0–100)</span>
      </div>
      <div id="radarHost" style="display:flex;justify-content:center;"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <h3 class="card-title">综合得分与判定分布</h3>
        <span class="card-hint" id="thrHint"></span>
      </div>
      <div id="distHost"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <h3 class="card-title">高频缺陷诊断分布</h3>
        <span class="card-hint">点击标签快速筛图</span>
      </div>
      <div id="defectHost"></div>
    </div>
  </section>

  <section class="toolbar">
    <div class="filter-group" id="verdictChips">
      <button class="chip active" data-v="ALL">全部</button>
      <button class="chip pass" data-v="PASS">PASS 通过</button>
      <button class="chip warn" data-v="WARN">WARN 复核</button>
      <button class="chip fail" data-v="FAIL">FAIL 拦截</button>
    </div>
    <div class="filter-group">
      <select id="defectFilter" class="ctrl-select"><option value="">全部缺陷标签</option></select>
      <select id="sortSelect" class="ctrl-select">
        <option value="score_asc">综合分：低 → 高（先看问题图）</option>
        <option value="score_desc">综合分：高 → 低（先看样板图）</option>
        <option value="index_asc">原始顺序</option>
        <option value="cv_asc">客观分：低 → 高</option>
      </select>
      <input id="searchInput" class="ctrl-input" placeholder="搜索文件名 / 诊断..." />
      <button id="toggleViewBtn" class="btn">☰ 表格视图</button>
      <span id="countLabel" style="font-size:12.5px;color:var(--text-soft);font-weight:600;"></span>
    </div>
  </section>

  <section id="listHost"></section>
</main>

<div class="modal-backdrop" id="modalBackdrop">
  <div class="modal" role="dialog" aria-modal="true">
    <div class="modal-head">
      <div class="modal-title" id="modalTitle"></div>
      <div style="display:flex;gap:8px;align-items:center;">
        <button class="btn" id="prevBtn">← 上一张</button>
        <button class="btn" id="nextBtn">下一张 →</button>
        <button class="btn primary" id="closeModalBtn">✕ 关闭</button>
      </div>
    </div>
    <div class="modal-body">
      <div class="modal-left">
        <div class="view-tabs" id="modalTabs"></div>
        <div class="stage-box" id="modalStage"></div>
      </div>
      <div class="modal-right" id="modalRight"></div>
    </div>
  </div>
</div>

<div class="zoom-lightbox" id="imgLightbox">
  <img id="zoomLightboxImg" src="" alt="zoom" />
  <div class="zoom-lightbox-cap" id="zoomLightboxCap">点击任意位置或按 ESC 退出放大</div>
</div>
<div class="toast-msg" id="toastMsg"></div>

<script id="reportData" type="application/json">__REPORT_DATA_JSON__</script>
<script>
(() => {
  const DATA = JSON.parse(document.getElementById("reportData").textContent);
  let S = DATA.summary;
  const RECORDS = DATA.records || [];
  const DIMS = S.dimensions || [];
  const STORAGE_KEY = "iqe_reviews_" + (S.run_id || "default");
  const OVERRIDE_KEY = "iqe_overrides_" + (S.run_id || "default");

  const SCENARIO_TAG_POOL = {
    small_target: ["黑边/轮廓光晕", "白边/抠图毛刺", "贴图边缘光晕", "放置不合理", "光照色温冲突", "锐度噪点断层", "尺度比例失调", "缺失阴影", "阴影方向冲突", "目标畸变模糊", "目标边缘截断", "框内漏目标"],
    weather_edit: ["天气未生效", "均匀滤镜感", "物理光影违背", "景深雾效失真", "背景结构变形", "前景目标丢失", "目标移位变形", "局部AI伪影"],
    infrared: ["伪红外灰度滤镜", "热极性错误", "阴影光学泄漏", "纹理涂装泄漏", "LED反光泄漏", "几何错位漂移", "目标遗漏幻觉", "过灰低对比度", "伪影涂抹感", "彩色残留"]
  };
  const SURFACE_OPTIONS = [
    "正常空地/草地/泥地",
    "正常公路/道路/水泥坪",
    "建筑屋顶/厂房顶",
    "铁塔/高空构筑物",
    "交通环岛花坛",
    "水面/河流",
    "围墙/建筑或树木穿模",
    "其他异常表面"
  ];
  const HARD_FAIL_SET = new Set(["黑边/轮廓光晕","白边/抠图毛刺","放置不合理","阴影方向冲突","框内漏目标","前景目标丢失","天气未生效","伪红外灰度滤镜","热极性错误","彩色残留"]);

  let reviews = {};
  try { reviews = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}"); } catch {}

  let state = {
    verdict: "ALL",
    defect: "",
    sort: "score_asc",
    q: "",
    view: "grid", // grid | table
    filtered: [],
    modalIdx: -1,
    modalRecordId: "",
    modalTab: "primary",
    editingKey: "", // "" | "img" | "obj_1" ...
    imgCacheBust: 0
  };

  function esc(str) {
    return String(str ?? "").replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));
  }
  function imgUrl(rel) {
    if (!rel) return "";
    if (!state.imgCacheBust) return rel;
    return rel + (rel.includes("?") ? "&" : "?") + "t=" + state.imgCacheBust;
  }
  function scoreColor(v) {
    if (v >= (S.config.pass_threshold || 80)) return "#059669";
    if (v >= (S.config.warn_threshold || 65)) return "#d97706";
    return "#dc2626";
  }
  let toastTimer = null;
  function showToast(msg) {
    const el = document.getElementById("toastMsg");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
  }

  function computeWeightedJS(dimScores) {
    let total = 0, wSum = 0, minV = 100;
    let cnt = 0;
    DIMS.forEach(d => {
      const v = dimScores[d.key];
      if (v !== null && v !== undefined && !Number.isNaN(Number(v))) {
        const fv = Math.max(0, Math.min(100, Number(v)));
        total += fv * Number(d.weight || 0.2);
        wSum += Number(d.weight || 0.2);
        if (fv < minV) minV = fv;
        cnt++;
      }
    });
    if (!cnt) return 0;
    let avg = total / Math.max(wSum, 1e-6);
    if (minV < 55) avg = Math.min(avg, minV + 16);
    return Math.round(Math.max(0, Math.min(100, avg)) * 10) / 10;
  }
  function decideVerdictJS(score, tags, dimScores) {
    const passThr = S.config.pass_threshold || 80;
    const warnThr = S.config.warn_threshold || 65;
    let v = score >= passThr ? "PASS" : (score >= warnThr ? "WARN" : "FAIL");
    if ((tags || []).some(t => HARD_FAIL_SET.has(t))) v = score < passThr ? "FAIL" : "WARN";
    if (dimScores) {
      const vals = Object.values(dimScores).filter(x => x !== null && x !== undefined).map(Number);
      if (vals.length) {
        const mv = Math.min(...vals);
        if (mv < 45) v = "FAIL";
        else if (mv < 55 && v === "PASS") v = "WARN";
      }
    }
    return v;
  }
  function previewObjectScoreJS(dimScores, tags, explicitVerdict) {
    let sc = computeWeightedJS(dimScores);
    const tset = new Set(tags || []);
    if (tset.has("放置不合理") || (dimScores.placement_rationality != null && Number(dimScores.placement_rationality) <= 25)) sc = Math.min(sc, 32);
    if (tset.has("黑边/轮廓光晕") || tset.has("框内漏目标")) sc = Math.min(sc, 38);
    if (tset.has("白边/抠图毛刺")) sc = Math.min(sc, 48);
    sc = Math.round(sc * 10) / 10;
    const v = (explicitVerdict && ["PASS","WARN","FAIL"].includes(explicitVerdict)) ? explicitVerdict : decideVerdictJS(sc, tags, dimScores);
    return { score: sc, verdict: v };
  }
  function recomputeSummaryOfflineJS() {
    const n = RECORDS.length;
    let passC = 0, warnC = 0, failC = 0, ovImgs = 0, ovObjs = 0;
    const scores = [], cvs = [], vlms = [];
    const defMap = {};
    const hist = new Array(10).fill(0);
    RECORDS.forEach(r => {
      if (r.verdict === "PASS") passC++;
      else if (r.verdict === "WARN") warnC++;
      else failC++;
      if (r.human_modified) ovImgs++;
      (r.objects || []).forEach(o => { if (o.human_override) ovObjs++; });
      const fs = Number(r.final_score || 0);
      scores.push(fs);
      cvs.push(Number(r.cv_overall || 0));
      if (r.vlm_overall != null) vlms.push(Number(r.vlm_overall));
      hist[Math.min(9, Math.max(0, Math.floor(fs / 10)))]++;
      (r.defect_tags || []).forEach(t => { defMap[t] = (defMap[t] || 0) + 1; });
    });
    const sorted = [...scores].sort((a, b) => a - b);
    const med = sorted.length ? (sorted.length % 2 ? sorted[(sorted.length - 1) / 2] : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2) : 0;
    const avg = arr => arr.length ? Math.round((arr.reduce((a, b) => a + b, 0) / arr.length) * 10) / 10 : 0;
    S.kpis.pass_count = passC;
    S.kpis.warn_count = warnC;
    S.kpis.fail_count = failC;
    S.kpis.pass_rate = Math.round((1000 * passC) / Math.max(n, 1)) / 10;
    S.kpis.mean_score = avg(scores);
    S.kpis.median_score = Math.round(med * 10) / 10;
    S.kpis.min_score = sorted.length ? sorted[0] : 0;
    S.kpis.max_score = sorted.length ? sorted[sorted.length - 1] : 0;
    S.kpis.human_override_images = ovImgs;
    S.kpis.human_override_objects = ovObjs;
    DIMS.forEach(d => {
      const vals = RECORDS.map(r => (r.dim_scores || {})[d.key]).filter(v => v !== null && v !== undefined).map(Number);
      S.dim_averages[d.key] = vals.length ? avg(vals) : null;
    });
    S.score_histogram = hist;
    S.defect_ranking = Object.entries(defMap).sort((a, b) => b[1] - a[1]).slice(0, 12).map(([tag, count]) => ({ tag, count }));
  }

  function applyOfflineOverrideJS(payload) {
    const rec = RECORDS.find(r => r.id === payload.record_id);
    if (!rec) return null;
    const nowIso = new Date().toISOString();
    if (!rec.auto_snapshot) {
      rec.auto_snapshot = {
        final_score: rec.final_score,
        verdict: rec.verdict,
        dim_scores: { ...(rec.dim_scores || {}) },
        defect_tags: [...(rec.defect_tags || [])],
        summary: rec.summary || ""
      };
    }
    if (S.scenario === "small_target" && payload.obj_index != null && rec.objects) {
      const obj = rec.objects.find(o => Number(o.index) === Number(payload.obj_index));
      if (!obj) return null;
      if (!obj.auto_snapshot) {
        obj.auto_snapshot = {
          final_score: obj.final_score,
          verdict: obj.verdict,
          dim_scores: { ...(obj.dim_scores || {}) },
          defect_tags: [...(obj.defect_tags || [])],
          underfoot_surface: obj.underfoot_surface || "",
          issue: obj.issue || ""
        };
      }
      if (payload.reset) {
        Object.assign(obj, {
          dim_scores: { ...obj.auto_snapshot.dim_scores },
          defect_tags: [...obj.auto_snapshot.defect_tags],
          underfoot_surface: obj.auto_snapshot.underfoot_surface || "",
          final_score: obj.auto_snapshot.final_score,
          verdict: obj.auto_snapshot.verdict,
          issue: obj.auto_snapshot.issue || ""
        });
        delete obj.human_override;
      } else {
        obj.dim_scores = { ...(obj.dim_scores || {}), ...(payload.dim_scores || {}) };
        obj.defect_tags = [...(payload.defect_tags || [])];
        if (payload.underfoot_surface !== undefined) obj.underfoot_surface = payload.underfoot_surface;
        const pv = previewObjectScoreJS(obj.dim_scores, obj.defect_tags, payload.verdict);
        obj.final_score = pv.score;
        obj.verdict = pv.verdict;
        obj.human_override = { reason: payload.reason || "人工修正", updated_at: nowIso, auto_score: obj.auto_snapshot.final_score, auto_verdict: obj.auto_snapshot.verdict };
        obj.issue = `【人工已修正 ${obj.auto_snapshot.final_score}→${pv.score}分】${payload.reason || "已按人工目检纠偏"}。`;
      }
      const objs = rec.objects;
      const anyH = objs.some(o => o.human_override);
      if (!anyH && !rec.human_override) {
        Object.assign(rec, {
          dim_scores: { ...rec.auto_snapshot.dim_scores },
          defect_tags: [...rec.auto_snapshot.defect_tags],
          final_score: rec.auto_snapshot.final_score,
          verdict: rec.auto_snapshot.verdict,
          summary: rec.auto_snapshot.summary,
          human_modified: false
        });
      } else {
        DIMS.forEach(d => {
          const vals = objs.map(o => (o.dim_scores || {})[d.key]).filter(v => v != null).map(Number);
          rec.dim_scores[d.key] = vals.length ? Math.round((0.55 * (vals.reduce((a, b) => a + b, 0) / vals.length) + 0.45 * Math.min(...vals)) * 10) / 10 : null;
        });
        const ofs = objs.map(o => Number(o.final_score || 0));
        const minO = Math.min(...ofs);
        let bov = 0.55 * (ofs.reduce((a, b) => a + b, 0) / ofs.length) + 0.45 * minO;
        const hasBP = objs.some(o => (o.defect_tags || []).includes("放置不合理"));
        const hasBH = objs.some(o => (o.defect_tags || []).includes("黑边/轮廓光晕"));
        if (hasBP) bov = Math.min(bov, minO + 14);
        else if (hasBH) bov = Math.min(bov, minO + 16);
        rec.final_score = Math.round(Math.max(0, Math.min(100, bov)) * 10) / 10;
        const mt = [];
        objs.forEach(o => (o.defect_tags || []).forEach(t => { if (!mt.includes(t)) mt.push(t); }));
        rec.defect_tags = mt;
        let rv = decideVerdictJS(rec.final_score, mt, null);
        if ((hasBP || hasBH) && rv !== "FAIL") rv = "FAIL";
        else if (objs.some(o => o.verdict === "FAIL") && rv === "PASS") rv = rec.final_score >= (S.config.pass_threshold || 80) ? "WARN" : "FAIL";
        rec.verdict = rv;
        rec.human_modified = true;
      }
    } else {
      if (payload.reset) {
        (rec.objects || []).forEach(o => {
          if (o.auto_snapshot) {
            Object.assign(o, {
              dim_scores: { ...o.auto_snapshot.dim_scores },
              defect_tags: [...o.auto_snapshot.defect_tags],
              underfoot_surface: o.auto_snapshot.underfoot_surface || "",
              final_score: o.auto_snapshot.final_score,
              verdict: o.auto_snapshot.verdict,
              issue: o.auto_snapshot.issue || ""
            });
            delete o.human_override;
          }
        });
        Object.assign(rec, {
          dim_scores: { ...rec.auto_snapshot.dim_scores },
          defect_tags: [...rec.auto_snapshot.defect_tags],
          final_score: rec.auto_snapshot.final_score,
          verdict: rec.auto_snapshot.verdict,
          summary: rec.auto_snapshot.summary,
          human_modified: false
        });
        delete rec.human_override;
      } else {
        rec.dim_scores = { ...(rec.dim_scores || {}), ...(payload.dim_scores || {}) };
        rec.defect_tags = [...(payload.defect_tags || [])];
        const pv = previewObjectScoreJS(rec.dim_scores, rec.defect_tags, payload.verdict);
        rec.final_score = pv.score;
        rec.verdict = pv.verdict;
        rec.human_override = { reason: payload.reason || "人工修正", updated_at: nowIso, auto_score: rec.auto_snapshot.final_score, auto_verdict: rec.auto_snapshot.verdict };
        rec.human_modified = true;
        rec.summary = `【人工已修正 ${rec.auto_snapshot.final_score}→${pv.score}分】${payload.reason || "已按人工目检纠偏"}。`;
      }
    }
    recomputeSummaryOfflineJS();
    try {
      const saved = JSON.parse(localStorage.getItem(OVERRIDE_KEY) || "{}");
      const k = payload.obj_index != null ? `${payload.record_id}#obj${payload.obj_index}` : payload.record_id;
      if (payload.reset) delete saved[k];
      else saved[k] = payload;
      localStorage.setItem(OVERRIDE_KEY, JSON.stringify(saved));
    } catch {}
    return rec;
  }

  async function submitHumanOverride(payload) {
    const canSync = location.protocol.startsWith("http") && S.run_id;
    let syncedServer = false;
    if (canSync) {
      try {
        const resp = await fetch(`/api/runs/${encodeURIComponent(S.run_id)}/overrides`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        if (resp.ok) {
          const data = await resp.json();
          if (data.ok && data.record && data.summary) {
            const idx = RECORDS.findIndex(r => r.id === data.record.id);
            if (idx >= 0) RECORDS[idx] = data.record;
            S = data.summary;
            if (data.cache_bust) state.imgCacheBust = data.cache_bust;
            syncedServer = true;
          }
        }
      } catch {}
    }
    if (!syncedServer) {
      applyOfflineOverrideJS(payload);
    }
    state.editingKey = "";
    renderDashboard();
    if (state.modalRecordId) {
      const newIdx = state.filtered.findIndex(x => x.id === state.modalRecordId);
      if (newIdx >= 0) {
        openModal(newIdx, true);
      } else {
        const directRec = RECORDS.find(x => x.id === state.modalRecordId);
        if (directRec) refreshOpenModalWithRecord(directRec);
      }
    }
    showToast(
      payload.reset
        ? (syncedServer ? "↺ 已恢复自动评分并同步更新报告与 CSV" : "↺ 已在本地恢复自动评分")
        : (syncedServer ? "✓ 已保存人工修正，全盘 KPI/图表/CSV/报告已永久同步！" : "✓ 已保存人工修正并实时重算（离线模式可点击导出 CSV 留档）")
    );
  }

  // Header
  document.getElementById("reportTitle").textContent = S.title || "图像生成质量评测报告";
  document.getElementById("scenarioPill").textContent = S.scenario_name || S.scenario;
  document.getElementById("scenarioDesc").textContent = S.scenario_desc || "";
  document.getElementById("createdAt").textContent = S.created_at || "";
  const mp = document.getElementById("modePill");
  if (S.config.use_vlm && S.kpis.vlm_ok_count > 0) {
    mp.textContent = `VLM (${S.config.model}) + CV 联合评测`;
  } else if (S.config.use_vlm) {
    mp.textContent = `VLM 回退模式 (${S.config.model} 不可达 -> 客观CV)`;
    mp.classList.add("cv-only");
  } else {
    mp.textContent = "本地客观 CV / 物理指标模式";
    mp.classList.add("cv-only");
  }

  const metaItems = [`目录: ${S.config.input_dir}`];
  if (S.config.source_dir) metaItems.push(`源/配对图: ${S.config.source_dir}`);
  if (S.config.target_weather) metaItems.push(`目标天气: ${S.config.target_weather}`);
  if (S.config.polarity) metaItems.push(`红外极性: ${S.config.polarity}`);
  document.getElementById("metaRow").innerHTML = metaItems.map(x => `<span>${esc(x)}</span>`).join("");

  // Dynamic KPIs (re-renders live after human overrides!)
  function renderKPIs() {
    const k = S.kpis;
    const ex = S.batch_extras || {};
    const ovImgs = k.human_override_images || RECORDS.filter(r => r.human_modified).length;
    const ovObjs = k.human_override_objects || RECORDS.reduce((a, r) => a + (r.objects || []).filter(o => o.human_override).length, 0);
    const ovNote = ovImgs > 0 ? ` · ✎ 已人工修正 ${ovImgs} 图${ovObjs ? "/" + ovObjs + " 目标" : ""}` : "";
    let extraKpi = { label: "评测耗时", val: `${k.elapsed_sec}s`, sub: `目录共 ${k.available_in_dir} 张${ovNote}`, cls: "" };
    if (S.scenario === "small_target") {
      extraKpi = {
        label: ovImgs > 0 ? "小目标统计 / 人工修正" : "小目标统计 / 多样性",
        val: `${ex.total_objects ?? 0} 个`,
        sub: ovImgs > 0
          ? `✎ 已人工纠偏 ${ovObjs || ovImgs} 项 · 多样性 ${ex.crop_diversity_index ?? "-"}`
          : `中位占比 ${ex.median_obj_area_pct ?? "-"}% · 多样性 ${ex.crop_diversity_index ?? "-"}`,
        cls: ovImgs > 0 ? "pass" : ""
      };
    } else if (S.scenario === "infrared") {
      extraKpi = {
        label: "真实红外域匹配",
        val: `WD ${ex.mean_hist_wasserstein ?? "-"}`,
        sub: `伪红外拦截 ${ex.pseudo_ir_flagged ?? 0} 张${ovNote}`,
        cls: (ex.pseudo_ir_flagged || 0) > 0 ? "fail" : "pass"
      };
    } else if (S.scenario === "weather_edit") {
      extraKpi = {
        label: "平均结构保持率",
        val: ex.mean_edge_preservation != null ? `${(ex.mean_edge_preservation * 100).toFixed(1)}%` : "-",
        sub: `目标天气：${ex.target_weather || "-"}${ovNote}`,
        cls: ""
      };
    }

    const kpiList = [
      { label: "批次综合均分", val: Number(k.mean_score).toFixed(1), sub: `中位数 ${k.median_score} · 区间 [${k.min_score}, ${k.max_score}]`, cls: k.mean_score >= S.config.pass_threshold ? "pass" : (k.mean_score >= S.config.warn_threshold ? "warn" : "fail") },
      { label: "准入通过率", val: `${k.pass_rate}%`, sub: `PASS ${k.pass_count} / WARN ${k.warn_count} / FAIL ${k.fail_count}`, cls: k.pass_rate >= 75 ? "pass" : (k.pass_rate >= 50 ? "warn" : "fail") },
      { label: "多模态 VLM 均分", val: k.mean_vlm_score != null ? Number(k.mean_vlm_score).toFixed(1) : "未启用", sub: `成功 ${k.vlm_ok_count} · 失败 ${k.vlm_error_count} · 跳过 ${k.vlm_skipped_count}`, cls: "" },
      { label: "客观 CV / 物理均分", val: Number(k.mean_cv_score).toFixed(1), sub: `共评测 ${k.total_images} 张 · 耗时 ${k.elapsed_sec}s`, cls: "" },
      extraKpi
    ];
    document.getElementById("kpiGrid").innerHTML = kpiList.map(c => `
      <div class="kpi-card ${c.cls}">
        <div class="kpi-label">${esc(c.label)}</div>
        <div class="kpi-val">${esc(c.val)}</div>
        <div class="kpi-sub">${esc(c.sub)}</div>
      </div>
    `).join("");
  }

  // Infrared Ref Profile Banner
  const exInit = S.batch_extras || {};
  if (S.scenario === "infrared" && exInit.ref_profile) {
    const rp = exInit.ref_profile;
    document.getElementById("refBannerHost").innerHTML = `
      <div class="ref-banner">
        <div>
          <strong style="font-size:13.5px;">📡 真实红外参考基线 Profile</strong>
          <div style="font-size:12px;color:var(--text-soft);font-family:var(--mono);margin-top:2px;">${esc(rp.source)} (采样 ${rp.sample_count} 张)</div>
        </div>
        <div class="ref-stats">
          <div class="ref-stat">灰度中位值 <strong>${rp.mean_med}</strong> (${rp.mean_iqr[0]}–${rp.mean_iqr[1]})</div>
          <div class="ref-stat">对比度 STD <strong>${rp.std_med}</strong> (${rp.std_iqr[0]}–${rp.std_iqr[1]})</div>
          <div class="ref-stat">空间频率 SF <strong>${rp.sf_med}</strong> (${rp.sf_iqr[0]}–${rp.sf_iqr[1]})</div>
          <div class="ref-stat">信息熵 <strong>${rp.entropy_med}</strong></div>
        </div>
      </div>`;
  }

  // Radar Chart SVG (supports null/unmeasured semantic dimensions cleanly without plotting bogus 0s)
  function renderRadar() {
    const size = 300, cx = 150, cy = 152, R = 95, n = DIMS.length;
    const angles = DIMS.map((_, i) => -Math.PI / 2 + (2 * Math.PI * i) / n);
    let svg = `<svg viewBox="-55 0 410 300" width="350" height="275">`;
    [20, 40, 60, 80, 100].forEach(lv => {
      const r = (R * lv) / 100;
      const pts = angles.map(a => `${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`).join(" ");
      svg += `<polygon points="${pts}" fill="none" stroke="${lv === 80 ? '#93c5fd' : '#e2e8f0'}" stroke-width="${lv === 80 ? 1.3 : 1}" stroke-dasharray="${lv === 80 ? '4 3' : ''}"/>`;
    });
    angles.forEach(a => {
      svg += `<line x1="${cx}" y1="${cy}" x2="${(cx + R * Math.cos(a)).toFixed(1)}" y2="${(cy + R * Math.sin(a)).toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    });
    const dataPts = DIMS.map((d, i) => {
      const raw = S.dim_averages[d.key];
      const measured = raw !== null && raw !== undefined;
      const val = measured ? Math.max(0, Math.min(100, Number(raw))) : null;
      const r = measured ? (R * val) / 100 : 0;
      return { x: cx + r * Math.cos(angles[i]), y: cy + r * Math.sin(angles[i]), val, label: d.label, measured };
    });
    const validPts = dataPts.filter(p => p.measured);
    if (validPts.length >= 3) {
      svg += `<polygon points="${validPts.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ")}" fill="rgba(37,99,235,0.2)" stroke="#2563eb" stroke-width="2.4"/>`;
    } else if (validPts.length === 2) {
      svg += `<line x1="${validPts[0].x.toFixed(1)}" y1="${validPts[0].y.toFixed(1)}" x2="${validPts[1].x.toFixed(1)}" y2="${validPts[1].y.toFixed(1)}" stroke="#2563eb" stroke-width="2.4"/>`;
    }
    dataPts.forEach((p, i) => {
      if (p.measured) {
        svg += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="4" fill="#2563eb" stroke="#fff" stroke-width="1.5"/>`;
      }
      const lx = cx + (R + 24) * Math.cos(angles[i]);
      const ly = cy + (R + 22) * Math.sin(angles[i]);
      const anchor = Math.abs(Math.cos(angles[i])) < 0.2 ? "middle" : (Math.cos(angles[i]) > 0 ? "start" : "end");
      svg += `<text x="${lx.toFixed(1)}" y="${(ly - 2).toFixed(1)}" text-anchor="${anchor}" font-size="11.5" font-weight="600" fill="#334155">${esc(p.label)}</text>`;
      if (p.measured) {
        svg += `<text x="${lx.toFixed(1)}" y="${(ly + 12).toFixed(1)}" text-anchor="${anchor}" font-size="11.5" font-weight="800" fill="${scoreColor(p.val)}">${p.val.toFixed(1)}</text>`;
      } else {
        svg += `<text x="${lx.toFixed(1)}" y="${(ly + 12).toFixed(1)}" text-anchor="${anchor}" font-size="10.5" font-weight="600" fill="#94a3b8">待VLM</text>`;
      }
    });
    svg += `</svg>`;
    document.getElementById("radarHost").innerHTML = svg;
  }

  // Donut + Histogram
  function renderDistribution() {
    const k = S.kpis;
    document.getElementById("thrHint").textContent = `阈值：PASS ≥ ${S.config.pass_threshold} / WARN ≥ ${S.config.warn_threshold}`;
    const tot = Math.max(k.total_images, 1);
    const segs = [
      { lbl: "PASS", cnt: k.pass_count, col: "#059669" },
      { lbl: "WARN", cnt: k.warn_count, col: "#d97706" },
      { lbl: "FAIL", cnt: k.fail_count, col: "#dc2626" },
    ];
    const r = 42, C = 2 * Math.PI * r;
    let offset = 0;
    let arcs = "";
    segs.forEach(s => {
      const len = (s.cnt / tot) * C;
      if (len > 0) {
        arcs += `<circle cx="56" cy="56" r="${r}" fill="none" stroke="${s.col}" stroke-width="15" stroke-dasharray="${len.toFixed(2)} ${C.toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 56 56)"/>`;
        offset += len;
      }
    });

    const hist = S.score_histogram || new Array(10).fill(0);
    const maxH = Math.max(...hist, 1);
    let bars = "";
    hist.forEach((v, i) => {
      const bh = Math.round((v / maxH) * 95);
      const x = 14 + i * 31;
      const col = i * 10 >= S.config.pass_threshold ? "#10b981" : (i * 10 >= S.config.warn_threshold ? "#f59e0b" : "#ef4444");
      bars += `<rect x="${x}" y="${110 - bh}" width="22" height="${bh}" rx="4" fill="${col}" opacity="0.88"/>`;
      if (v > 0) bars += `<text x="${x + 11}" y="${106 - bh}" text-anchor="middle" font-size="10" font-weight="700" fill="#334155">${v}</text>`;
      bars += `<text x="${x + 11}" y="125" text-anchor="middle" font-size="9.5" fill="#64748b">${i*10}</text>`;
    });

    document.getElementById("distHost").innerHTML = `
      <div style="display:flex;align-items:center;gap:18px;margin-bottom:10px;">
        <svg viewBox="0 0 112 112" width="112" height="112">
          <circle cx="56" cy="56" r="${r}" fill="none" stroke="#e2e8f0" stroke-width="15"/>
          ${arcs}
          <text x="56" y="53" text-anchor="middle" font-size="17" font-weight="800" fill="#0f172a">${k.pass_rate}%</text>
          <text x="56" y="68" text-anchor="middle" font-size="10" fill="#64748b">通过率</text>
        </svg>
        <div style="display:flex;flex-direction:column;gap:6px;font-size:13px;flex:1;">
          ${segs.map(s => `<div style="display:flex;justify-content:space-between;"><span><span style="display:inline-block;width:10px;height:10px;border-radius:3px;background:${s.col};margin-right:6px;"></span>${s.lbl}</span><strong>${s.cnt} 张 (${((s.cnt/tot)*100).toFixed(1)}%)</strong></div>`).join("")}
        </div>
      </div>
      <svg viewBox="0 0 330 132" width="100%" height="132">${bars}</svg>
    `;
  }

  // Defects Pareto
  function renderDefects() {
    const k = S.kpis;
    const list = S.defect_ranking || [];
    const host = document.getElementById("defectHost");
    const sel = document.getElementById("defectFilter");
    const prevVal = state.defect;
    sel.innerHTML = `<option value="">全部缺陷标签</option>`;
    list.forEach(d => {
      const opt = document.createElement("option");
      opt.value = d.tag;
      opt.textContent = `${d.tag} (${d.count})`;
      sel.appendChild(opt);
    });
    if (prevVal && list.some(d => d.tag === prevVal)) {
      sel.value = prevVal;
    } else if (prevVal) {
      state.defect = "";
      sel.value = "";
    }
    if (!list.length) {
      host.innerHTML = `<div class="empty-state" style="padding:36px 12px;">🎉 暂未检出明显缺陷标签</div>`;
      return;
    }
    const maxC = Math.max(...list.map(d => d.count), 1);
    host.innerHTML = `<div class="defect-list">${list.slice(0, 8).map(d => `
      <div class="defect-item" data-tag="${esc(d.tag)}">
        <div class="defect-row"><span>${esc(d.tag)}</span><strong>${d.count} 张 (${((d.count/Math.max(k.total_images,1))*100).toFixed(0)}%)</strong></div>
        <div class="defect-bar-bg"><div class="defect-bar-fg" style="width:${(d.count/maxC*100).toFixed(1)}%"></div></div>
      </div>
    `).join("")}</div>`;
    host.querySelectorAll(".defect-item").forEach(el => {
      el.addEventListener("click", () => {
        state.defect = el.dataset.tag;
        sel.value = state.defect;
        applyFilter();
      });
    });
  }

  function renderDashboard() {
    renderKPIs();
    renderRadar();
    renderDistribution();
    renderDefects();
    applyFilter();
  }

  function applyFilter() {
    let arr = RECORDS.filter(r => {
      if (state.verdict !== "ALL" && r.verdict !== state.verdict) return false;
      if (state.defect && !(r.defect_tags || []).includes(state.defect)) return false;
      if (state.q) {
        const hay = `${r.filename} ${r.summary} ${(r.defect_tags || []).join(" ")}`.toLowerCase();
        if (!hay.includes(state.q.toLowerCase())) return false;
      }
      return true;
    });
    if (state.sort === "score_asc") arr.sort((a, b) => a.final_score - b.final_score);
    else if (state.sort === "score_desc") arr.sort((a, b) => b.final_score - a.final_score);
    else if (state.sort === "cv_asc") arr.sort((a, b) => a.cv_overall - b.cv_overall);
    else arr.sort((a, b) => a.index - b.index);

    state.filtered = arr;
    document.getElementById("countLabel").textContent = `显示 ${arr.length} / ${RECORDS.length} 张`;
    renderList();
  }

  function renderList() {
    const host = document.getElementById("listHost");
    if (!state.filtered.length) {
      host.innerHTML = `<div class="empty-state">当前筛选条件下没有匹配样本，请清空筛选重试。</div>`;
      return;
    }
    if (state.view === "grid") {
      host.innerHTML = `<div class="gallery">${state.filtered.map((r, idx) => {
        const rev = reviews[r.id];
        const tagsHtml = (r.defect_tags && r.defect_tags.length)
          ? r.defect_tags.slice(0, 3).map(t => `<span class="dtag">${esc(t)}</span>`).join("")
          : `<span class="dtag ok">无明显缺陷</span>`;
        const mini = DIMS.map(d => {
          const raw = (r.dim_scores || {})[d.key];
          if (raw === null || raw === undefined) {
            return `<div class="mini-bar-col" title="${esc(d.label)}: 待VLM复核">
              <div class="mini-bar-track" style="background:repeating-linear-gradient(45deg,#e2e8f0,#e2e8f0 3px,#f8fafc 3px,#f8fafc 6px);"></div>
              <div class="mini-bar-lbl" style="color:#94a3b8;">${esc(d.label.slice(0, 4))}</div>
            </div>`;
          }
          const val = Number(raw);
          return `<div class="mini-bar-col" title="${esc(d.label)}: ${val}">
            <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${val}%;background:${scoreColor(val)}"></div></div>
            <div class="mini-bar-lbl">${esc(d.label.slice(0, 4))}</div>
          </div>`;
        }).join("");
        return `
          <article class="sample-card" data-idx="${idx}">
            <div class="thumb-wrap">
              <img src="${esc(imgUrl(r.visuals.primary))}" loading="lazy" alt="${esc(r.filename)}" />
              <div class="thumb-overlay-top">
                <span class="verdict-badge verdict-${r.verdict}">${r.verdict}</span>
                <span class="score-pill">${Number(r.final_score).toFixed(1)}</span>
              </div>
              ${r.human_modified ? `<span class="review-mark" style="left:10px;right:auto;background:rgba(37,99,235,0.92);">✎ 人工已修正</span>` : ""}
              ${rev && rev.decision ? `<span class="review-mark">复核:${esc(rev.decision)}</span>` : ""}
            </div>
            <div class="card-body">
              <div class="card-fn" title="${esc(r.filename)}">#${r.index} ${esc(r.filename)}</div>
              <div class="sub-scores-line">
                <span>VLM: ${r.vlm_overall != null ? r.vlm_overall : "-"}</span>
                <span>CV: ${r.cv_overall}</span>
                ${r.object_count ? `<span>目标: ${r.object_count}</span>` : ""}
              </div>
              ${S.scenario === "small_target" && r.objects && r.objects.length ? `<div class="obj-chip-row">${r.objects.map(o => {
                const sc = o.final_score ?? o.obj_cv_score ?? 0;
                const ov = o.verdict || "WARN";
                const otags = o.defect_tags || [];
                const hAlert = otags.includes("放置不合理") ? " · 错放" : (otags.includes("黑边/轮廓光晕") ? " · 黑边" : (otags.includes("白边/抠图毛刺") ? " · 毛刺" : ""));
                const hMark = o.human_override ? "✎" : "";
                return `<span class="obj-mini-chip c-${ov}">${hMark}#${o.index} ${Number(sc).toFixed(0)}分${hAlert}</span>`;
              }).join("")}</div>` : ""}
              <div class="tags-wrap">${tagsHtml}</div>
              <div style="font-size:12px;color:var(--text-muted);display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;">${esc(r.summary)}</div>
              <div class="mini-bars">${mini}</div>
            </div>
          </article>`;
      }).join("")}</div>`;
      host.querySelectorAll(".sample-card").forEach(el => {
        el.addEventListener("click", () => openModal(Number(el.dataset.idx)));
      });
    } else {
      host.innerHTML = `<div class="table-wrap"><table>
        <thead><tr>
          <th>#</th><th>文件名</th><th>判定</th><th>综合分</th><th>VLM分</th><th>CV分</th>
          ${DIMS.map(d => `<th>${esc(d.label)}</th>`).join("")}
          <th>缺陷标签</th><th>人工复核</th>
        </tr></thead>
        <tbody>${state.filtered.map((r, idx) => {
          const rev = reviews[r.id];
          return `<tr data-idx="${idx}">
            <td>${r.index}</td>
            <td style="font-family:var(--mono);font-weight:600;">${esc(r.filename)}</td>
            <td><span class="verdict-badge verdict-${r.verdict}">${r.verdict}</span></td>
            <td><strong style="color:${scoreColor(r.final_score)}">${r.final_score}</strong></td>
            <td>${r.vlm_overall != null ? r.vlm_overall : "-"}</td>
            <td>${r.cv_overall}</td>
            ${DIMS.map(d => {
              const dv = (r.dim_scores || {})[d.key];
              return dv == null ? `<td style="color:#94a3b8;font-size:11.5px;">待VLM</td>` : `<td>${dv}</td>`;
            }).join("")}
            <td>${(r.defect_tags || []).map(t => `<span class="dtag">${esc(t)}</span>`).join(" ") || "-"}</td>
            <td>${rev && rev.decision ? `<strong>${esc(rev.decision)}</strong>` : "-"}</td>
          </tr>`;
        }).join("")}</tbody>
      </table></div>`;
      host.querySelectorAll("tbody tr").forEach(el => {
        el.addEventListener("click", () => openModal(Number(el.dataset.idx)));
      });
    }
  }

  function openZoomLightbox(src, cap) {
    const lb = document.getElementById("imgLightbox");
    document.getElementById("zoomLightboxImg").src = src;
    document.getElementById("zoomLightboxCap").textContent = (cap ? cap + " · " : "") + "点击任意位置或按 ESC 退出放大";
    lb.classList.add("open");
  }
  function closeZoomLightbox() {
    document.getElementById("imgLightbox").classList.remove("open");
  }
  document.getElementById("imgLightbox").addEventListener("click", closeZoomLightbox);

  function isAbnormalSurf(s) {
    if (!s || s.startsWith("正常")) return false;
    return /(屋顶|房顶|厂房|铁塔|环岛|花坛|水面|河流|穿模|围墙|异常)/.test(s);
  }

  function highlightObjCard(objIdx) {
    const right = document.getElementById("modalRight");
    right.querySelectorAll(".obj-card.active-highlight").forEach(el => el.classList.remove("active-highlight"));
    const target = right.querySelector(`.obj-card[data-obj-idx="${objIdx}"]`);
    if (target) {
      target.classList.add("active-highlight");
      target.scrollIntoView({ behavior: "smooth", block: "nearest" });
      setTimeout(() => target.classList.remove("active-highlight"), 2200);
    }
  }

  function buildObjectCropCardsHtml(r, largeMode) {
    const objs = r.objects || [];
    const hasIndividual = objs.some(o => o.crop_visual);
    if (!hasIndividual) {
      if (!r.visuals.secondary) return "";
      const secUrl = imgUrl(r.visuals.secondary);
      return `<div class="overview-panel">
        <div class="panel-bar"><span>🔍 小目标高清放大拼图</span><span class="sub">点击图片可全屏放大</span></div>
        <img src="${esc(secUrl)}" data-zoom-src="${esc(secUrl)}" data-zoom-cap="${esc(r.filename)} · 局部放大拼图" />
      </div>`;
    }
    return `<div class="crop-section">
      <div class="panel-bar">
        <span>🔍 逐目标高清局部放大 (${objs.length} 个目标)</span>
        <span class="sub">点击卡片定位右侧五维打分 · 点击放大全屏查看细节</span>
      </div>
      <div class="crop-grid ${largeMode ? "large" : ""}">
        ${objs.map(o => {
          const osc = Number(o.final_score ?? o.obj_cv_score ?? 0);
          const ov = o.verdict || (osc >= S.config.pass_threshold ? "PASS" : (osc >= S.config.warn_threshold ? "WARN" : "FAIL"));
          const surf = o.underfoot_surface || "";
          const badSurf = isAbnormalSurf(surf);
          const cap = `#${o.index} ${o.name} (${osc.toFixed(1)}分 ${ov}${surf ? " · " + surf : ""})`;
          const cropSrc = imgUrl(o.crop_visual || r.visuals.secondary || r.visuals.primary);
          return `<div class="crop-tile t-${ov}" data-obj-idx="${o.index}">
            <div class="crop-tile-imgwrap">
              <img src="${esc(cropSrc)}" alt="#${o.index}" data-zoom-src="${esc(cropSrc)}" data-zoom-cap="${esc(cap)}" />
              <button type="button" class="crop-zoom-btn" data-zoom-src="${esc(cropSrc)}" data-zoom-cap="${esc(cap)}">🔍 放大</button>
            </div>
            <div class="crop-tile-meta">
              <div class="crop-tile-row">
                <span>#${o.index} ${esc(o.name)}</span>
                <span style="color:${scoreColor(osc)}">${osc.toFixed(1)}分 · ${ov}</span>
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:4px;">
                ${surf ? `<span class="surf-pill ${badSurf ? "bad" : ""}">📍 ${esc(surf)}</span>` : ""}
                ${o.human_override ? `<span class="human-badge-dark">✎ 人工修正</span>` : ""}
              </div>
              <div style="font-size:11px;color:#94a3b8;font-family:var(--mono);">黑边:${o.dark_halo_index ?? 0} · 毛刺:${o.bright_fringe_index ?? 0} · dL:${o.body_delta_l ?? 0}</div>
            </div>
          </div>`;
        }).join("")}
      </div>
    </div>`;
  }

  function buildTabsForRecord(r) {
    const tabs = [];
    if (r.visuals.mode === "before_after" && r.visuals.source) {
      tabs.push({ id: "slider", label: "⇄ 滑动对比 (原图 / 生成图)" });
      tabs.push({ id: "split", label: "◫ 并排对比" });
      if (r.visuals.secondary) tabs.push({ id: "secondary", label: "✦ 跨模态边缘配准叠加" });
    } else if (r.visuals.mode === "small_target_dual") {
      if (r.visuals.secondary || (r.objects && r.objects.length)) {
        tabs.push({ id: "stack", label: "◫ 总览 + 逐目标放大" });
        tabs.push({ id: "secondary", label: "🔍 仅看逐目标高清放大" });
      }
      tabs.push({ id: "primary", label: "🎯 仅看全图红框总览" });
    } else {
      tabs.push({ id: "primary", label: "🖼 生成图预览" });
    }
    return tabs;
  }

  function refreshOpenModalWithRecord(r) {
    state.modalRecordId = r.id;
    const autoBadge = r.human_modified && r.auto_snapshot
      ? `<span class="human-badge">✎ 人工已修正 (原 ${r.auto_snapshot.final_score}→${r.final_score})</span>`
      : "";
    document.getElementById("modalTitle").innerHTML = `
      <span class="verdict-badge verdict-${r.verdict}">${r.verdict}</span>
      <span>#${r.index} ${esc(r.filename)}</span>
      <span style="color:${scoreColor(r.final_score)};font-weight:800;">综合 ${r.final_score} 分</span>
      ${autoBadge}`;
    const tabs = buildTabsForRecord(r);
    if (!tabs.some(t => t.id === state.modalTab)) state.modalTab = tabs[0].id;
    renderModalTabsAndStage(r, tabs);
    renderModalRight(r);
  }

  // Modal Detail Inspector
  function openModal(idx, keepTab = false) {
    if (idx < 0 || idx >= state.filtered.length) return;
    state.modalIdx = idx;
    const r = state.filtered[idx];
    if (!keepTab) {
      state.editingKey = "";
      state.modalTab = buildTabsForRecord(r)[0].id;
    }
    document.getElementById("modalBackdrop").classList.add("open");
    refreshOpenModalWithRecord(r);
  }

  function renderModalTabsAndStage(r, tabs) {
    const tabHost = document.getElementById("modalTabs");
    tabHost.innerHTML = tabs.map(t => `<button class="vtab ${t.id === state.modalTab ? "active" : ""}" data-tab="${t.id}">${t.label}</button>`).join("")
      + `<span class="view-hint">点击任意图可全屏放大 · ←/→ 切换样本</span>`;
    tabHost.querySelectorAll(".vtab").forEach(btn => {
      btn.addEventListener("click", () => {
        state.modalTab = btn.dataset.tab;
        renderModalTabsAndStage(r, tabs);
      });
    });

    const stage = document.getElementById("modalStage");
    stage.scrollTop = 0;
    stage.classList.remove("centered-stage");
    const priUrl = imgUrl(r.visuals.primary);
    const secUrl = imgUrl(r.visuals.secondary);
    const srcUrl = imgUrl(r.visuals.source);

    if (state.modalTab === "slider" && r.visuals.source) {
      stage.classList.add("centered-stage");
      const leftLbl = S.scenario === "infrared" ? "原始可见光" : "编辑前原图";
      const rightLbl = S.scenario === "infrared" ? "生成红外图" : "天气编辑图";
      stage.innerHTML = `
        <div class="ba-wrap" id="baWrap">
          <img src="${esc(priUrl)}" alt="after" />
          <div class="ba-after" id="baAfter" style="clip-path: inset(0 50% 0 0);">
            <img src="${esc(srcUrl)}" alt="before" />
          </div>
          <div class="ba-divider" id="baDiv" style="left:50%;"></div>
          <div class="ba-knob" id="baKnob" style="left:50%;">⇄</div>
          <span class="ba-tag left">${leftLbl}</span>
          <span class="ba-tag right">${rightLbl}</span>
          <input type="range" min="0" max="100" value="50" class="ba-range" id="baRange" />
        </div>`;
      const rng = document.getElementById("baRange");
      rng.addEventListener("input", () => {
        const p = Number(rng.value);
        document.getElementById("baAfter").style.clipPath = `inset(0 ${100 - p}% 0 0)`;
        document.getElementById("baDiv").style.left = `${p}%`;
        document.getElementById("baKnob").style.left = `${p}%`;
      });
    } else if (state.modalTab === "stack") {
      stage.innerHTML = `
        <div class="overview-panel">
          <div class="panel-bar">
            <span>🎯 全图红框总览 (${esc(r.filename)})</span>
            <span class="sub">点击图片全屏放大</span>
          </div>
          <img src="${esc(priUrl)}" data-zoom-src="${esc(priUrl)}" data-zoom-cap="${esc(r.filename)} · 全图总览" />
        </div>
        ${buildObjectCropCardsHtml(r, false)}`;
    } else if (state.modalTab === "split") {
      stage.classList.add("centered-stage");
      const leftSrc = r.visuals.source ? srcUrl : priUrl;
      const rightSrc = r.visuals.source ? priUrl : secUrl;
      const leftCap = r.visuals.source ? (S.scenario === "infrared" ? "原始可见光" : "编辑前原图") : "全图红框总览";
      const rightCap = r.visuals.source ? (S.scenario === "infrared" ? "生成红外图" : "天气编辑图") : "小目标放大拼图";
      stage.innerHTML = `
        <div class="split-grid">
          <div class="split-pane"><img src="${esc(leftSrc)}" data-zoom-src="${esc(leftSrc)}" data-zoom-cap="${leftCap}" /><div class="split-cap">${leftCap}</div></div>
          <div class="split-pane"><img src="${esc(rightSrc)}" data-zoom-src="${esc(rightSrc)}" data-zoom-cap="${rightCap}" /><div class="split-cap">${rightCap}</div></div>
        </div>`;
    } else if (state.modalTab === "secondary") {
      if (r.visuals.mode === "small_target_dual") {
        stage.innerHTML = buildObjectCropCardsHtml(r, true);
      } else if (r.visuals.secondary) {
        stage.classList.add("centered-stage");
        stage.innerHTML = `<div style="text-align:center;width:100%;">
          <img class="solo-img" src="${esc(secUrl)}" data-zoom-src="${esc(secUrl)}" data-zoom-cap="跨模态边缘配准叠加" />
          ${r.visuals.mode === "before_after" ? '<div class="split-cap">青色=原图边缘 · 橙色=生成图边缘 · 亮绿=精准重合边缘</div>' : ''}
        </div>`;
      }
    } else {
      stage.innerHTML = `<div class="overview-panel" style="flex:1;">
        <div class="panel-bar"><span>🎯 全图红框总览 (${esc(r.filename)})</span><span class="sub">点击图片全屏放大</span></div>
        <img class="solo-img" style="max-height:74vh;" src="${esc(priUrl)}" data-zoom-src="${esc(priUrl)}" data-zoom-cap="${esc(r.filename)}" />
      </div>`;
    }

    stage.querySelectorAll("[data-zoom-src]").forEach(el => {
      el.addEventListener("click", e => {
        e.stopPropagation();
        openZoomLightbox(el.dataset.zoomSrc, el.dataset.zoomCap || "");
      });
    });
    stage.querySelectorAll(".crop-tile[data-obj-idx]").forEach(tile => {
      tile.addEventListener("click", () => highlightObjCard(tile.dataset.objIdx));
    });
  }

  function buildOverrideEditorHtml(opts) {
    const { editorId, isObject, dimScores, tags, surface, existingOverride, hasAutoSnap } = opts;
    const tagPool = [...(SCENARIO_TAG_POOL[S.scenario] || [])];
    (tags || []).forEach(t => { if (t && !tagPool.includes(t)) tagPool.push(t); });
    const tagSet = new Set(tags || []);
    const reasonVal = (existingOverride && existingOverride.reason) || "";
    const expVerdict = (existingOverride && existingOverride.explicit_verdict) || "";
    const quickBtns = isObject ? `
      <div class="override-quick-row">
        <button type="button" class="qfix-btn" data-qfix="false_halo">✓ 并非黑边/毛刺误判</button>
        <button type="button" class="qfix-btn" data-qfix="false_place">✓ 并未压顶/未碰铁塔</button>
        <button type="button" class="qfix-btn" data-qfix="all_good">✓ 整体正常（清除误判）</button>
      </div>` : `
      <div class="override-quick-row">
        <button type="button" class="qfix-btn" data-qfix="all_good">✓ 目检正常（清除误报标签）</button>
      </div>`;
    const surfRow = isObject ? `
      <div style="display:flex;align-items:center;gap:8px;font-size:12px;">
        <span style="font-weight:700;color:var(--text-muted);white-space:nowrap;">📍 修正底面:</span>
        <select class="ctrl-select ov-surf-sel" style="flex:1;padding:4px 8px;font-size:12px;">
          ${SURFACE_OPTIONS.map(s => `<option value="${esc(s)}" ${s === surface ? "selected" : ""}>${esc(s)}</option>`).join("")}
        </select>
      </div>` : "";
    const sliderRows = DIMS.map(d => {
      const cur = (dimScores && dimScores[d.key] != null) ? Math.round(Number(dimScores[d.key])) : 80;
      return `<div class="ov-slider-row">
        <span style="font-weight:600;color:var(--text-muted);">${esc(d.label)}</span>
        <input type="range" min="0" max="100" step="1" value="${cur}" data-dim-range="${d.key}" />
        <input type="number" min="0" max="100" step="1" value="${cur}" data-dim-num="${d.key}" />
      </div>`;
    }).join("");
    return `<div class="override-editor" id="${editorId}">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong style="font-size:12.5px;color:#1d4ed8;">✎ 人工介入修正评分与误判标签</strong>
        <span class="ov-preview" data-ov-preview></span>
      </div>
      ${quickBtns}
      ${surfRow}
      <div style="display:flex;flex-direction:column;gap:6px;">${sliderRows}</div>
      <div>
        <div style="font-size:11.5px;font-weight:700;color:var(--text-soft);margin-bottom:5px;">点击切换缺陷标签（红色=命中，灰色=排除误判）:</div>
        <div class="ov-tag-pool">
          ${tagPool.map(t => `<span class="ov-tag-chip ${tagSet.has(t) ? "on" : ""}" data-ov-tag="${esc(t)}">${esc(t)}</span>`).join("")}
        </div>
      </div>
      <div style="display:flex;gap:8px;align-items:center;">
        <select class="ctrl-select ov-verdict-sel" style="padding:5px 8px;font-size:12px;">
          <option value="" ${!expVerdict ? "selected" : ""}>判定: 自动重算</option>
          <option value="PASS" ${expVerdict === "PASS" ? "selected" : ""}>强判 PASS</option>
          <option value="WARN" ${expVerdict === "WARN" ? "selected" : ""}>强判 WARN</option>
          <option value="FAIL" ${expVerdict === "FAIL" ? "selected" : ""}>强判 FAIL</option>
        </select>
        <input class="ctrl-input ov-reason-inp" style="flex:1;padding:5px 8px;font-size:12px;" placeholder="填写人工修正依据（如：背景水泥缝误判黑边 / 实际未碰铁塔）..." value="${esc(reasonVal)}" />
      </div>
      <div class="ov-actions">
        <div style="display:flex;gap:6px;">
          <button type="button" class="btn primary ov-save-btn" style="padding:5px 12px;font-size:12px;">💾 保存修正并重算全盘</button>
          <button type="button" class="btn ov-cancel-btn" style="padding:5px 10px;font-size:12px;">取消</button>
        </div>
        ${(existingOverride || hasAutoSnap) ? `<button type="button" class="btn ov-reset-btn" style="padding:5px 10px;font-size:12px;color:#b91c1c;border-color:#fecaca;">↺ 恢复自动原分</button>` : ""}
      </div>
    </div>`;
  }

  function bindOverrideEditor(container, recordId, objIndex, isObject) {
    if (!container) return;
    const readState = () => {
      const dimScores = {};
      DIMS.forEach(d => {
        const num = container.querySelector(`[data-dim-num="${d.key}"]`);
        if (num) dimScores[d.key] = Math.max(0, Math.min(100, Number(num.value || 0)));
      });
      const tags = [...container.querySelectorAll(".ov-tag-chip.on")].map(el => el.dataset.ovTag);
      const surfEl = container.querySelector(".ov-surf-sel");
      const verdictEl = container.querySelector(".ov-verdict-sel");
      const reasonEl = container.querySelector(".ov-reason-inp");
      return {
        dim_scores: dimScores,
        defect_tags: tags,
        underfoot_surface: surfEl ? surfEl.value : undefined,
        verdict: verdictEl ? verdictEl.value : "",
        reason: reasonEl ? reasonEl.value.trim() : ""
      };
    };
    const setDim = (key, val) => {
      const v = Math.max(0, Math.min(100, Math.round(val)));
      const rng = container.querySelector(`[data-dim-range="${key}"]`);
      const num = container.querySelector(`[data-dim-num="${key}"]`);
      if (rng) rng.value = v;
      if (num) num.value = v;
    };
    const updatePreview = () => {
      const st = readState();
      const pv = isObject ? previewObjectScoreJS(st.dim_scores, st.defect_tags, st.verdict) : {
        score: computeWeightedJS(st.dim_scores),
        verdict: st.verdict || decideVerdictJS(computeWeightedJS(st.dim_scores), st.defect_tags, st.dim_scores)
      };
      const el = container.querySelector("[data-ov-preview]");
      if (el) {
        el.innerHTML = `修正后预览: <span style="color:${scoreColor(pv.score)}">${pv.score.toFixed(1)} 分 · ${pv.verdict}</span>`;
      }
    };

    DIMS.forEach(d => {
      const rng = container.querySelector(`[data-dim-range="${d.key}"]`);
      const num = container.querySelector(`[data-dim-num="${d.key}"]`);
      if (rng && num) {
        rng.addEventListener("input", () => { num.value = rng.value; updatePreview(); });
        num.addEventListener("input", () => { rng.value = Math.max(0, Math.min(100, Number(num.value || 0))); updatePreview(); });
      }
    });
    container.querySelectorAll(".ov-tag-chip").forEach(chip => {
      chip.addEventListener("click", () => { chip.classList.toggle("on"); updatePreview(); });
    });
    const verdictSel = container.querySelector(".ov-verdict-sel");
    if (verdictSel) verdictSel.addEventListener("change", updatePreview);

    container.querySelectorAll("[data-qfix]").forEach(btn => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.qfix;
        const reasonEl = container.querySelector(".ov-reason-inp");
        const surfEl = container.querySelector(".ov-surf-sel");
        if (mode === "false_halo") {
          ["黑边/轮廓光晕", "白边/抠图毛刺", "贴图边缘光晕"].forEach(t => {
            const c = container.querySelector(`.ov-tag-chip[data-ov-tag="${CSS.escape(t)}"]`);
            if (c) c.classList.remove("on");
          });
          const curE = Number(container.querySelector('[data-dim-num="edge_blending"]')?.value || 0);
          const curL = Number(container.querySelector('[data-dim-num="lighting_shadow"]')?.value || 0);
          setDim("edge_blending", Math.max(curE, 85));
          setDim("lighting_shadow", Math.max(curL, 82));
          if (reasonEl && !reasonEl.value) reasonEl.value = "背景结构线条误判为黑边/毛刺，目检边缘融合正常";
        } else if (mode === "false_place") {
          const c = container.querySelector(`.ov-tag-chip[data-ov-tag="${CSS.escape("放置不合理")}"]`);
          if (c) c.classList.remove("on");
          if (surfEl) surfEl.value = "正常公路/道路/水泥坪";
          const curP = Number(container.querySelector('[data-dim-num="placement_rationality"]')?.value || 0);
          const curS = Number(container.querySelector('[data-dim-num="scale_perspective"]')?.value || 0);
          setDim("placement_rationality", Math.max(curP, 88));
          setDim("scale_perspective", Math.max(curS, 85));
          if (reasonEl && !reasonEl.value) reasonEl.value = "目标实际停放于正常地面，并未与铁塔/屋顶重合";
        } else if (mode === "all_good") {
          container.querySelectorAll(".ov-tag-chip.on").forEach(c => c.classList.remove("on"));
          if (surfEl && isAbnormalSurf(surfEl.value)) surfEl.value = "正常公路/道路/水泥坪";
          DIMS.forEach(d => {
            const cur = Number(container.querySelector(`[data-dim-num="${d.key}"]`)?.value || 0);
            setDim(d.key, Math.max(cur, 85));
          });
          if (reasonEl && !reasonEl.value) reasonEl.value = "人工目检整体自然无明显瑕疵，清除自动误判";
        }
        updatePreview();
      });
    });

    container.querySelector(".ov-save-btn").addEventListener("click", () => {
      const st = readState();
      submitHumanOverride({ record_id: recordId, obj_index: objIndex, reset: false, ...st });
    });
    container.querySelector(".ov-cancel-btn").addEventListener("click", () => {
      state.editingKey = "";
      const rec = RECORDS.find(x => x.id === recordId);
      if (rec) renderModalRight(rec);
    });
    const resetBtn = container.querySelector(".ov-reset-btn");
    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        submitHumanOverride({ record_id: recordId, obj_index: objIndex, reset: true });
      });
    }
    updatePreview();
  }

  function renderModalRight(r) {
    const rev = reviews[r.id] || { decision: "", note: "" };
    const dimsHtml = DIMS.map(d => {
      const raw = (r.dim_scores || {})[d.key];
      const vs = r.vlm_dim_scores && r.vlm_dim_scores[d.key] != null ? r.vlm_dim_scores[d.key] : "-";
      const cs = r.cv_dim_scores && r.cv_dim_scores[d.key] != null ? r.cv_dim_scores[d.key] : "-";
      if (raw === null || raw === undefined) {
        return `<div class="dim-detail-row">
          <div class="dim-detail-top">
            <span><strong>${esc(d.label)}</strong></span>
            <span style="font-size:11.5px;color:#64748b;background:#f1f5f9;padding:1px 7px;border-radius:5px;font-weight:600;">待 VLM 语义复核</span>
          </div>
          <div class="dim-track" style="background:repeating-linear-gradient(45deg,#e2e8f0,#e2e8f0 4px,#f8fafc 4px,#f8fafc 8px);"></div>
        </div>`;
      }
      const f = Number(raw);
      return `<div class="dim-detail-row">
        <div class="dim-detail-top">
          <span><strong>${esc(d.label)}</strong></span>
          <span style="font-family:var(--mono);">
            <strong style="color:${scoreColor(f)}">${f}</strong>
            <span style="color:var(--text-soft);font-size:11.5px;"> (VLM:${vs} / CV:${cs})</span>
          </span>
        </div>
        <div class="dim-track"><div class="dim-fill" style="width:${f}%;background:${scoreColor(f)}"></div></div>
      </div>`;
    }).join("");

    const kvEntries = Object.entries(r.raw_metrics || {}).filter(([_, v]) => v !== null && v !== "");
    const kvHtml = kvEntries.map(([k, v]) => `<div class="kv-box"><div class="kv-k">${esc(k)}</div><div class="kv-v">${esc(v)}</div></div>`).join("");

    let objHtml = "";
    if (S.scenario === "small_target" && r.objects && r.objects.length) {
      objHtml = `<div>
        <div class="section-lbl">逐目标五维精细打分 (${r.objects.length} 个小目标，支持逐目标人工纠偏并自动重算整图)</div>
        <div class="obj-cards">${r.objects.map(o => {
          const osc = Number(o.final_score ?? o.obj_cv_score ?? 0);
          const ov = o.verdict || (osc >= S.config.pass_threshold ? "PASS" : (osc >= S.config.warn_threshold ? "WARN" : "FAIL"));
          const odims = o.dim_scores || o.cv_dim_scores || {};
          const ovlm = o.vlm_dim_scores || null;
          const ocv = o.cv_dim_scores || null;
          const otags = o.defect_tags || [];
          const haloVal = o.dark_halo_index ?? 0;
          const fringeVal = o.bright_fringe_index ?? 0;
          const editKey = `obj_${o.index}`;
          const isEditing = state.editingKey === editKey;
          const dimRows = DIMS.map(d => {
            const raw = odims[d.key];
            const vs = ovlm && ovlm[d.key] != null ? ovlm[d.key] : "-";
            const cs = ocv && ocv[d.key] != null ? ocv[d.key] : "-";
            if (raw === null || raw === undefined) {
              return `<div class="obj-dim-row">
                <span style="color:var(--text-muted);font-weight:600;">${esc(d.label)}</span>
                <div class="obj-dim-track" style="background:repeating-linear-gradient(45deg,#e2e8f0,#e2e8f0 4px,#f8fafc 4px,#f8fafc 8px);"></div>
                <span style="font-size:10.5px;color:#94a3b8;text-align:right;font-weight:600;">待VLM复核</span>
              </div>`;
            }
            const val = Number(raw);
            return `<div class="obj-dim-row">
              <span style="color:var(--text-muted);font-weight:600;">${esc(d.label)}</span>
              <div class="obj-dim-track"><div class="obj-dim-fill" style="width:${val}%;background:${scoreColor(val)}"></div></div>
              <span style="font-family:var(--mono);text-align:right;"><strong style="color:${scoreColor(val)}">${val.toFixed(0)}</strong> <span style="color:var(--text-soft);font-size:10.5px;">(${vs}/${cs})</span></span>
            </div>`;
          }).join("");
          const surf = o.underfoot_surface || "";
          const badSurf = isAbnormalSurf(surf);
          const ovBadge = o.human_override
            ? `<span class="human-badge">✎ 人工修正 (原 ${o.human_override.auto_score}→${osc.toFixed(1)})</span>`
            : "";
          const editorHtml = isEditing ? buildOverrideEditorHtml({
            editorId: `ovEd_${o.index}`,
            isObject: true,
            dimScores: odims,
            tags: otags,
            surface: surf,
            existingOverride: o.human_override,
            hasAutoSnap: Boolean(o.auto_snapshot)
          }) : "";
          return `<div class="obj-card obj-${ov}" data-obj-idx="${o.index}">
            <div class="obj-card-head">
              <div class="obj-card-title">
                <span class="verdict-badge verdict-${ov}">${ov}</span>
                <span>#${o.index} ${esc(o.name)}</span>
                <span style="font-weight:500;color:var(--text-soft);font-size:11.5px;">${o.w}×${o.h}px (${o.area_ratio_pct}%)</span>
              </div>
              <div style="display:flex;align-items:center;gap:8px;">
                <div class="obj-card-score" style="color:${scoreColor(osc)}">
                  ${osc.toFixed(1)} 分
                  <span style="font-size:11px;font-weight:500;color:var(--text-soft);">(VLM:${o.vlm_score ?? "-"} / CV:${o.obj_cv_score})</span>
                </div>
                <button type="button" class="edit-toggle-btn" data-toggle-edit="${editKey}">${isEditing ? "收起修正" : "✎ 人工修正"}</button>
              </div>
            </div>
            <div class="tags-wrap">
              ${ovBadge}
              ${surf ? `<span class="surf-pill-light ${badSurf ? "bad" : ""}">📍 底面: ${esc(surf)}</span>` : ""}
              ${otags.length ? otags.map(t => `<span class="dtag">${esc(t)}</span>`).join("") : '<span class="dtag ok">该目标未触发缺陷</span>'}
            </div>
            <div class="obj-dim-list">${dimRows}</div>
            <div class="obj-tele">
              <span class="${haloVal >= 55 ? 'alert' : ''}">黑边:${haloVal} (${esc(o.halo_sectors || '-')})</span>
              <span class="${fringeVal >= 58 ? 'alert' : ''}">毛刺/白边:${fringeVal} (${o.seam_fringe_ratio ?? '-'}×)</span>
              <span class="${(o.sharpness_ratio || 1) > 3.6 ? 'alert' : ''}">锐度比:${o.sharpness_ratio ?? '-'}×</span>
              <span class="${(o.body_delta_l || 0) > 42 ? 'alert' : ''}">曝光dL:${o.body_delta_l ?? '-'}</span>
              <span>清晰度:${o.internal_clarity ?? '-'}</span>
              <span>同图尺度:${o.sibling_scale_ratio ?? 1}×</span>
            </div>
            ${o.issue ? `<div class="obj-issue">${esc(o.issue)}</div>` : ""}
            ${editorHtml}
          </div>`;
        }).join("")}</div>
      </div>`;
    }

    const imgEditOpen = state.editingKey === "img";
    const imgEditorHtml = imgEditOpen ? buildOverrideEditorHtml({
      editorId: "ovEd_img",
      isObject: false,
      dimScores: r.dim_scores || {},
      tags: r.defect_tags || [],
      surface: "",
      existingOverride: r.human_override,
      hasAutoSnap: Boolean(r.auto_snapshot || r.human_modified)
    }) : "";

    document.getElementById("modalRight").innerHTML = `
      <div>
        <div class="section-lbl" style="display:flex;justify-content:space-between;align-items:center;">
          <span>诊断结论</span>
          <div style="display:flex;gap:6px;align-items:center;">
            ${r.human_modified ? `<button type="button" class="edit-toggle-btn" id="resetWholeImgBtn" style="color:#b91c1c;background:#fef2f2;border-color:#fecaca;">↺ 整图恢复自动分</button>` : ""}
            <button type="button" class="edit-toggle-btn" data-toggle-edit="img">${imgEditOpen ? "收起整图修正" : "✎ 修正整图分数"}</button>
          </div>
        </div>
        <div class="summary-box">${esc(r.summary)}</div>
        <div class="tags-wrap" style="margin-top:8px;">
          ${(r.defect_tags && r.defect_tags.length) ? r.defect_tags.map(t => `<span class="dtag">${esc(t)}</span>`).join("") : '<span class="dtag ok">未检出风险标签</span>'}
        </div>
        ${imgEditorHtml}
      </div>
      <div>
        <div class="section-lbl">五维评分拆解</div>
        ${dimsHtml}
      </div>
      ${objHtml}
      <div>
        <div class="section-lbl">客观物理 / CV 遥测指标</div>
        <div class="kv-grid">${kvHtml}</div>
      </div>
      <div class="review-box">
        <div class="section-lbl" style="margin-bottom:0;">人工快速复核结论（自动保存，支持导出 CSV）</div>
        <div class="review-btns">
          <button class="rbtn ${rev.decision === 'PASS' ? 'sel-PASS' : ''}" data-dec="PASS">✓ 人工通过</button>
          <button class="rbtn ${rev.decision === 'WARN' ? 'sel-WARN' : ''}" data-dec="WARN">! 需修改</button>
          <button class="rbtn ${rev.decision === 'FAIL' ? 'sel-FAIL' : ''}" data-dec="FAIL">✕ 驳回废图</button>
        </div>
        <input id="revNote" class="ctrl-input" placeholder="填写人工复核备注..." value="${esc(rev.note || "")}" />
      </div>
    `;

    // Bind override toggle buttons & active inline editor
    document.querySelectorAll("[data-toggle-edit]").forEach(btn => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.toggleEdit;
        state.editingKey = (state.editingKey === key) ? "" : key;
        renderModalRight(r);
      });
    });
    const resetWholeBtn = document.getElementById("resetWholeImgBtn");
    if (resetWholeBtn) {
      resetWholeBtn.addEventListener("click", () => {
        submitHumanOverride({ record_id: r.id, obj_index: null, reset: true });
      });
    }
    if (imgEditOpen) {
      bindOverrideEditor(document.getElementById("ovEd_img"), r.id, null, false);
    } else if (state.editingKey.startsWith("obj_")) {
      const oidx = Number(state.editingKey.replace("obj_", ""));
      bindOverrideEditor(document.getElementById(`ovEd_${oidx}`), r.id, oidx, true);
    }

    const saveRev = (dec) => {
      const note = document.getElementById("revNote").value.trim();
      reviews[r.id] = { decision: dec, note, updated_at: new Date().toISOString() };
      try { localStorage.setItem(STORAGE_KEY, JSON.stringify(reviews)); } catch {}
      if (location.protocol.startsWith("http") && S.run_id) {
        fetch(`/api/runs/${encodeURIComponent(S.run_id)}/reviews`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id: r.id, filename: r.filename, decision: dec, note })
        }).catch(() => {});
      }
      renderModalRight(r);
      renderList();
    };
    document.querySelectorAll(".rbtn").forEach(b => b.addEventListener("click", () => saveRev(b.dataset.dec)));
    document.getElementById("revNote").addEventListener("change", () => saveRev((reviews[r.id] || {}).decision || ""));
  }

  function closeModal() {
    document.getElementById("modalBackdrop").classList.remove("open");
    state.modalIdx = -1;
    state.modalRecordId = "";
    state.editingKey = "";
  }

  // Export per-object 5D CSV (small_target)
  const objCsvBtn = document.getElementById("exportObjCsvBtn");
  if (S.scenario === "small_target") {
    objCsvBtn.style.display = "inline-flex";
    objCsvBtn.addEventListener("click", () => {
      const dimKeys = DIMS.map(d => d.key);
      const cols = ["image_index","filename","obj_index","obj_name","size_px","area_ratio_pct","sibling_scale_ratio","obj_verdict","obj_final_score","obj_auto_score","obj_human_modified","obj_human_reason","obj_vlm_score","obj_cv_score","underfoot_surface","edge_visual_state",...dimKeys,"dark_halo_index","halo_sectors","halo_opp_pairs","shadow_dir_r","bright_fringe_index","seam_fringe_ratio","body_delta_l","delta_ab","internal_clarity","sharpness_ratio","grad95_ratio","obj_defect_tags","obj_issue"];
      const lines = [cols.join(",")];
      RECORDS.forEach(r => {
        (r.objects || []).forEach(o => {
          const od = o.dim_scores || o.cv_dim_scores || {};
          const vals = [
            r.index, r.filename, o.index, o.name, `${o.w}x${o.h}`, o.area_ratio_pct ?? "", o.sibling_scale_ratio ?? "",
            o.verdict || "", o.final_score ?? o.obj_cv_score ?? "", (o.auto_snapshot && o.auto_snapshot.final_score != null) ? o.auto_snapshot.final_score : (o.final_score ?? ""),
            o.human_override ? "是" : "", (o.human_override && o.human_override.reason) || "",
            o.vlm_score ?? "", o.obj_cv_score ?? "",
            o.underfoot_surface || "", o.edge_visual_state || "",
            ...dimKeys.map(k => od[k] ?? ""),
            o.dark_halo_index ?? "", o.halo_sectors ?? "", o.halo_opp_pairs ?? "", o.shadow_dir_r ?? "",
            o.bright_fringe_index ?? "", o.seam_fringe_ratio ?? "", o.body_delta_l ?? "", o.delta_ab ?? "", o.internal_clarity ?? "",
            o.sharpness_ratio ?? "", o.grad95_ratio ?? "",
            (o.defect_tags || []).join("; "), o.issue || ""
          ].map(v => `"${String(v).replace(/"/g, '""')}"`);
          lines.push(vals.join(","));
        });
      });
      const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${S.run_id || "eval"}_objects_5d.csv`;
      a.click();
    });
  }

  // Export CSV with human review overrides
  document.getElementById("exportCsvBtn").addEventListener("click", () => {
    const dimKeys = DIMS.map(d => d.key);
    const cols = ["index","filename","verdict","final_score","auto_score","human_modified","vlm_overall","cv_overall",...dimKeys,"defect_tags","human_decision","human_note","summary","path"];
    const lines = [cols.join(",")];
    RECORDS.forEach(r => {
      const rev = reviews[r.id] || {};
      const vals = [
        r.index, r.filename, r.verdict, r.final_score, (r.auto_snapshot && r.auto_snapshot.final_score != null) ? r.auto_snapshot.final_score : r.final_score,
        r.human_modified ? "是" : "", r.vlm_overall ?? "", r.cv_overall,
        ...dimKeys.map(k => (r.dim_scores || {})[k] ?? ""),
        (r.defect_tags || []).join("; "),
        rev.decision || "", rev.note || "", r.summary || "", r.path || ""
      ].map(v => `"${String(v).replace(/"/g, '""')}"`);
      lines.push(vals.join(","));
    });
    const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${S.run_id || "eval"}_reviewed.csv`;
    a.click();
  });

  document.getElementById("printBtn").addEventListener("click", () => window.print());
  document.getElementById("closeModalBtn").addEventListener("click", closeModal);
  document.getElementById("modalBackdrop").addEventListener("click", e => { if (e.target.id === "modalBackdrop") closeModal(); });
  document.getElementById("prevBtn").addEventListener("click", () => openModal(state.modalIdx - 1));
  document.getElementById("nextBtn").addEventListener("click", () => openModal(state.modalIdx + 1));
  document.addEventListener("keydown", e => {
    if (document.getElementById("imgLightbox").classList.contains("open")) {
      if (e.key === "Escape") closeZoomLightbox();
      return;
    }
    if (state.modalIdx < 0) return;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement && document.activeElement.tagName)) return;
    if (e.key === "Escape") closeModal();
    if (e.key === "ArrowLeft") openModal(state.modalIdx - 1);
    if (e.key === "ArrowRight") openModal(state.modalIdx + 1);
  });

  document.querySelectorAll("#verdictChips .chip").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#verdictChips .chip").forEach(x => x.classList.remove("active"));
      btn.classList.add("active");
      state.verdict = btn.dataset.v;
      applyFilter();
    });
  });
  document.getElementById("defectFilter").addEventListener("change", e => { state.defect = e.target.value; applyFilter(); });
  document.getElementById("sortSelect").addEventListener("change", e => { state.sort = e.target.value; applyFilter(); });
  document.getElementById("searchInput").addEventListener("input", e => { state.q = e.target.value.trim(); applyFilter(); });
  document.getElementById("toggleViewBtn").addEventListener("click", e => {
    state.view = state.view === "grid" ? "table" : "grid";
    e.target.textContent = state.view === "grid" ? "☰ 表格视图" : "▦ 卡片视图";
    renderList();
  });

  // Apply any offline localStorage overrides only when opened directly via file://
  if (!location.protocol.startsWith("http")) {
    try {
      const savedOv = JSON.parse(localStorage.getItem(OVERRIDE_KEY) || "{}");
      Object.values(savedOv).forEach(ov => { if (ov && ov.record_id) applyOfflineOverrideJS(ov); });
    } catch {}
  }

  renderDashboard();
})();
</script>
</body>
</html>
"""
