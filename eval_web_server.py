"""FastAPI web server for automated multimodal image generation quality evaluation.

Default port: 8780.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from evaluator import EvalConfig, apply_human_override, run_evaluation
from vlm_client import DEFAULT_API_KEY, DEFAULT_ENDPOINT, DEFAULT_MODEL, probe_endpoint
from vlm_prompts import SCENARIO_META

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
RUNS_DIR = BASE_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_PRESETS: dict[str, dict[str, str]] = {
    "small_target": {
        "input_dir": os.getenv("IQE_SMALL_TARGET_DIR", ""),
        "source_dir": "",
        "ref_dir": "",
        "xml_dir": "",
        "title": "小目标合成质量评测",
    },
    "weather_edit": {
        "input_dir": os.getenv("IQE_WEATHER_DIR", ""),
        "source_dir": os.getenv("IQE_WEATHER_SOURCE_DIR", ""),
        "ref_dir": "",
        "xml_dir": "",
        "target_weather": "大雾",
        "title": "天气编辑质量评测",
    },
    "infrared": {
        "input_dir": os.getenv("IQE_IR_DIR", ""),
        "source_dir": os.getenv("IQE_VISIBLE_DIR", ""),
        "ref_dir": os.getenv("IQE_IR_REF_DIR", ""),
        "xml_dir": "",
        "polarity": "白热 (White-Hot)",
        "title": "可见光转红外质量评测",
    },
}


class JobRequest(BaseModel):
    scenario: str = Field(..., pattern="^(small_target|weather_edit|infrared)$")
    input_dir: str
    source_dir: str = ""
    ref_dir: str = ""
    xml_dir: str = ""
    target_weather: str = "大雾"
    polarity: str = "白热 (White-Hot)"
    use_vlm: bool = True
    endpoint: str = DEFAULT_ENDPOINT
    model: str = DEFAULT_MODEL
    api_key: str = DEFAULT_API_KEY
    think: bool = False
    timeout: int = 180
    vlm_weight: float = 0.65
    max_images: int = 20
    sample_stride: int = 1
    workers: int = 2
    pass_threshold: float = 80.0
    warn_threshold: float = 65.0
    run_title: str = ""


class ReviewItem(BaseModel):
    id: str
    filename: str = ""
    decision: str = ""
    note: str = ""


class ScoreOverrideRequest(BaseModel):
    record_id: str
    obj_index: int | None = None
    reset: bool = False
    dim_scores: dict[str, float] | None = None
    defect_tags: list[str] | None = None
    underfoot_surface: str | None = None
    verdict: str | None = None
    reason: str = ""


app = FastAPI(title="多模态图像生成质量自动化评测平台", version="1.0.0")
app.mount("/runs", StaticFiles(directory=str(RUNS_DIR)), name="runs")

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_STOP_EVENTS: dict[str, threading.Event] = {}


def _scan_runs() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not RUNS_DIR.exists():
        return items
    for sub in sorted(RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not sub.is_dir():
            continue
        sfile = sub / "summary.json"
        rfile = sub / "report.html"
        if not sfile.exists():
            continue
        try:
            summary = json.loads(sfile.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        items.append(
            {
                "run_id": sub.name,
                "title": summary.get("title", sub.name),
                "scenario": summary.get("scenario", ""),
                "scenario_name": summary.get("scenario_name", ""),
                "created_at": summary.get("created_at", ""),
                "kpis": summary.get("kpis", {}),
                "use_vlm": summary.get("config", {}).get("use_vlm", False),
                "model": summary.get("config", {}).get("model", ""),
                "report_url": f"/runs/{sub.name}/report.html" if rfile.exists() else "",
                "csv_url": f"/runs/{sub.name}/results.csv",
            }
        )
    return items


@app.get("/")
def index_page() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/styles.css")
def styles_css() -> FileResponse:
    return FileResponse(WEB_DIR / "styles.css", media_type="text/css")


@app.get("/app.js")
def app_js() -> FileResponse:
    return FileResponse(WEB_DIR / "app.js", media_type="application/javascript")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "service": "image-quality-eval", "runs_dir": str(RUNS_DIR)}


@app.get("/api/presets")
def presets() -> dict[str, Any]:
    local_probe = probe_endpoint("http://127.0.0.1:18080", DEFAULT_API_KEY, timeout_s=2)
    if local_probe.get("ok") and local_probe.get("models"):
        default_vlm = {
            "endpoint": "http://127.0.0.1:18080",
            "model": local_probe["models"][0],
            "api_key": DEFAULT_API_KEY,
        }
    else:
        default_vlm = {
            "endpoint": DEFAULT_ENDPOINT,
            "model": DEFAULT_MODEL,
            "api_key": DEFAULT_API_KEY,
        }
    return {
        "scenarios": SCENARIO_META,
        "presets": DEFAULT_PRESETS,
        "default_vlm": default_vlm,
    }


@app.get("/api/models")
def api_models(endpoint: str = Query(...), apiKey: str = Query("")) -> dict[str, Any]:
    return probe_endpoint(endpoint=endpoint, api_key=apiKey, timeout_s=6)


@app.get("/api/runs")
def api_runs() -> dict[str, Any]:
    return {"runs": _scan_runs()}


@app.post("/api/runs/{run_id}/reviews")
def save_review(run_id: str, item: ReviewItem) -> dict[str, Any]:
    run_dir = RUNS_DIR / run_id
    if not run_dir.exists() or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail="Run not found")
    rev_file = run_dir / "human_reviews.json"
    data: dict[str, Any] = {}
    if rev_file.exists():
        try:
            data = json.loads(rev_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            data = {}
    data[item.id] = {
        "filename": item.filename,
        "decision": item.decision,
        "note": item.note,
        "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    rev_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "count": len(data)}


@app.get("/api/runs/{run_id}/overrides")
def get_overrides(run_id: str) -> dict[str, Any]:
    run_dir = RUNS_DIR / run_id
    if not run_dir.exists() or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail="Run not found")
    ov_file = run_dir / "human_overrides.json"
    data = {}
    if ov_file.exists():
        try:
            data = json.loads(ov_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            data = {}
    return {"ok": True, "run_id": run_id, "overrides": data, "count": len(data)}


@app.post("/api/runs/{run_id}/overrides")
def post_override(run_id: str, req: ScoreOverrideRequest) -> dict[str, Any]:
    run_dir = RUNS_DIR / run_id
    if not run_dir.exists() or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail="Run not found")
    try:
        return apply_human_override(run_dir, req.model_dump())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"人工修正保存失败: {exc}") from exc


@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    with _JOBS_LOCK:
        jobs = list(_JOBS.values())
    jobs.sort(key=lambda j: j.get("created_at", ""), reverse=True)
    return {"jobs": jobs}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.delete("/api/jobs/{job_id}")
def stop_job(job_id: str) -> dict[str, Any]:
    ev = _STOP_EVENTS.get(job_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Job not found")
    ev.set()
    with _JOBS_LOCK:
        if job_id in _JOBS and _JOBS[job_id]["status"] == "running":
            _JOBS[job_id]["status"] = "stopping"
    return {"ok": True, "job_id": job_id}


@app.post("/api/jobs")
def create_job(req: JobRequest) -> JSONResponse:
    input_path = Path(req.input_dir.strip())
    if not req.input_dir.strip() or not input_path.exists():
        raise HTTPException(status_code=400, detail=f"输入目录不存在: {req.input_dir}")

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    short_id = uuid.uuid4().hex[:6]
    run_id = f"{stamp}_{req.scenario}_{short_id}"
    out_dir = RUNS_DIR / run_id

    cfg = EvalConfig(
        scenario=req.scenario,
        input_dir=input_path,
        out_dir=out_dir,
        source_dir=Path(req.source_dir.strip()) if req.source_dir.strip() else None,
        ref_dir=Path(req.ref_dir.strip()) if req.ref_dir.strip() else None,
        xml_dir=Path(req.xml_dir.strip()) if req.xml_dir.strip() else None,
        target_weather=req.target_weather,
        polarity=req.polarity,
        use_vlm=req.use_vlm,
        endpoint=req.endpoint,
        model=req.model,
        api_key=req.api_key,
        think=req.think,
        timeout=req.timeout,
        vlm_weight=req.vlm_weight,
        max_images=req.max_images,
        sample_stride=req.sample_stride,
        workers=req.workers,
        pass_threshold=req.pass_threshold,
        warn_threshold=req.warn_threshold,
        run_title=req.run_title,
    )

    stop_ev = threading.Event()
    _STOP_EVENTS[run_id] = stop_ev
    job_state: dict[str, Any] = {
        "job_id": run_id,
        "run_id": run_id,
        "scenario": req.scenario,
        "scenario_name": SCENARIO_META[req.scenario]["name"],
        "title": req.run_title or f"{SCENARIO_META[req.scenario]['name']} · {input_path.name}",
        "status": "running",
        "created_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "done": 0,
        "total": 0,
        "recent_items": [],
        "report_url": "",
        "error": "",
        "kpis": {},
    }
    with _JOBS_LOCK:
        _JOBS[run_id] = job_state

    def _on_progress(ev: dict[str, Any]) -> None:
        with _JOBS_LOCK:
            st = _JOBS[run_id]
            kind = ev.get("event")
            if kind == "started":
                st["total"] = ev.get("total", 0)
            elif kind == "item":
                st["done"] = ev.get("done", st["done"])
                st["total"] = ev.get("total", st["total"])
                st["recent_items"] = (
                    [
                        {
                            "filename": ev.get("filename"),
                            "final_score": ev.get("final_score"),
                            "verdict": ev.get("verdict"),
                            "vlm_status": ev.get("vlm_status"),
                            "thumb": f"/runs/{run_id}/{ev.get('thumb')}" if ev.get("thumb") else "",
                        }
                    ]
                    + st["recent_items"]
                )[:12]
            elif kind == "done":
                st["kpis"] = ev.get("kpis", {})
                st["report_url"] = f"/runs/{run_id}/report.html"

    def _worker() -> None:
        try:
            run_evaluation(cfg, on_progress=_on_progress, stop_event=stop_ev)
            with _JOBS_LOCK:
                _JOBS[run_id]["status"] = "stopped" if stop_ev.is_set() else "done"
                _JOBS[run_id]["report_url"] = f"/runs/{run_id}/report.html"
        except Exception as exc:  # noqa: BLE001
            with _JOBS_LOCK:
                _JOBS[run_id]["status"] = "error"
                _JOBS[run_id]["error"] = str(exc)

    threading.Thread(target=_worker, daemon=True).start()
    return JSONResponse(status_code=202, content={"job_id": run_id, "run_id": run_id})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Image Quality Evaluation Web Console.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8780)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
