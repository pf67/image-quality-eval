"""Hybrid MLLM + CV/Physical evaluation orchestrator for the 3 generation scenarios."""

from __future__ import annotations

import csv
import datetime as dt
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from cv_metrics import (
    build_infrared_ref_profile,
    compute_crop_diversity,
    evaluate_infrared_cv,
    evaluate_small_target_cv,
    evaluate_weather_edit_cv,
    list_images,
    render_ir_reference_strip,
    rerender_small_target_visuals,
)
from vlm_client import DEFAULT_API_KEY, DEFAULT_ENDPOINT, DEFAULT_MODEL, VLMClient, image_to_base64_jpeg
from vlm_prompts import (
    SCENARIO_META,
    SMALL_TARGET_OBJECT_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_infrared_prompt,
    build_small_target_object_prompt,
    build_small_target_prompt,
    build_weather_edit_prompt,
)

HARD_FAIL_TAGS = {
    "黑边/轮廓光晕",
    "白边/抠图毛刺",
    "放置不合理",
    "阴影方向冲突",
    "框内漏目标",
    "前景目标丢失",
    "天气未生效",
    "伪红外灰度滤镜",
    "热极性错误",
    "彩色残留",
}

_ABNORMAL_SURFACE_KEYWORDS = (
    "建筑屋顶",
    "厂房顶",
    "屋顶",
    "房顶",
    "铁塔",
    "高空构筑物",
    "交通环岛",
    "环岛",
    "花坛",
    "水面",
    "河流",
    "穿模",
    "围墙",
    "其他异常",
)


def _is_abnormal_surface(surf: str) -> bool:
    s = (surf or "").strip()
    if not s or s.startswith("正常"):
        return False
    return any(k in s for k in _ABNORMAL_SURFACE_KEYWORDS)


def _parse_opp_pairs(raw: Any) -> int:
    if isinstance(raw, (int, float)):
        return int(raw)
    s = str(raw or "0").split("/")[0].strip()
    try:
        return int(s)
    except ValueError:
        return 0


@dataclass
class EvalConfig:
    scenario: str  # small_target | weather_edit | infrared
    input_dir: Path
    out_dir: Path
    source_dir: Path | None = None
    ref_dir: Path | None = None
    xml_dir: Path | None = None
    target_weather: str = "大雾"
    polarity: str = "白热 (White-Hot)"
    # VLM settings
    use_vlm: bool = True
    endpoint: str = DEFAULT_ENDPOINT
    model: str = DEFAULT_MODEL
    api_key: str = DEFAULT_API_KEY
    think: bool = False
    timeout: int = 180
    vlm_weight: float = 0.65
    # Execution settings
    max_images: int = 50
    sample_stride: int = 1
    workers: int = 2
    pass_threshold: float = 80.0
    warn_threshold: float = 65.0
    run_title: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _match_paired_file(stem: str, directory: Path | None) -> Path | None:
    if not directory or not directory.exists():
        return None
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".PNG"):
        cand = directory / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def _auto_detect_visible_sibling(ir_dir: Path) -> Path | None:
    """If infrared dir is e.g. .../infrared_new, auto-detect sibling visible_new."""
    parent = ir_dir.parent
    for name in ("visible_new", "visible", "rgb", "source", "vis"):
        cand = parent / name
        if cand.exists() and cand.is_dir() and cand.resolve() != ir_dir.resolve():
            return cand
    return None


def _compute_weighted_dim_score(dim_scores: dict[str, float | None], scenario: str) -> float:
    """Weighted average across measured (non-None) dimensions + single-dimension catastrophic floor cap."""
    dims = SCENARIO_META[scenario]["dimensions"]
    vals: list[tuple[float, float]] = []
    for d in dims:
        k = d["key"]
        v = dim_scores.get(k)
        if v is not None:
            vals.append((float(v), float(d["weight"])))
    if not vals:
        return 0.0
    total = sum(v * w for v, w in vals)
    w_sum = sum(w for _, w in vals)
    avg = total / max(w_sum, 1e-6)
    min_v = min(v for v, _ in vals)
    # Single-dimension catastrophic bucket cap: one fatal dimension (<55) drags down the entire object/image!
    if min_v < 55.0:
        avg = min(avg, min_v + 16.0)
    return round(float(np.clip(avg, 0.0, 100.0)), 1)


def _fuse_dim_value(
    vlm_val: float | None,
    cv_val: float | None,
    dim_meta: dict[str, Any],
    global_vlm_weight: float,
) -> float | None:
    """Fuse VLM and CV for one dimension using dimension-specific authority ratio (never dilutes semantic dims)."""
    if vlm_val is None and cv_val is None:
        return None
    if vlm_val is None:
        return round(float(cv_val), 1)  # type: ignore[arg-type]
    if cv_val is None:
        return round(float(vlm_val), 1)
    base_ratio = float(dim_meta.get("vlm_ratio", 0.65))
    # Respect global vlm_weight slider gently around default 0.65
    shift = float(global_vlm_weight) - 0.65
    eff_w = float(np.clip(base_ratio + shift * 0.6, 0.15, 0.95))
    return round(eff_w * float(vlm_val) + (1.0 - eff_w) * float(cv_val), 1)


def _decide_verdict(
    final_score: float,
    defect_tags: list[str],
    vlm_verdict: str | None,
    pass_thr: float,
    warn_thr: float,
) -> str:
    if any(t in HARD_FAIL_TAGS for t in defect_tags):
        return "FAIL" if final_score < pass_thr else "WARN"
    if vlm_verdict == "FAIL" and final_score < pass_thr:
        return "FAIL"
    if final_score >= pass_thr:
        return "PASS"
    if final_score >= warn_thr:
        return "WARN"
    return "FAIL"


def run_evaluation(
    cfg: EvalConfig,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    if cfg.scenario not in SCENARIO_META:
        raise ValueError(f"Unsupported scenario: {cfg.scenario}")

    t_start = time.perf_counter()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir = cfg.out_dir / "visuals"
    visuals_dir.mkdir(parents=True, exist_ok=True)

    all_images = list_images(cfg.input_dir)
    if not all_images:
        raise FileNotFoundError(f"输入目录中未找到图像文件: {cfg.input_dir}")

    stride = max(1, int(cfg.sample_stride))
    selected = all_images[::stride]
    if cfg.max_images and cfg.max_images > 0:
        selected = selected[: int(cfg.max_images)]

    # Auto-detect sibling visible_new for infrared if source_dir omitted
    effective_source_dir = cfg.source_dir
    if cfg.scenario == "infrared" and effective_source_dir is None:
        effective_source_dir = _auto_detect_visible_sibling(cfg.input_dir)

    # Infrared reference distribution profile
    ref_profile: dict[str, Any] | None = None
    ref_strip_pil = None
    ref_strip_rel = ""
    if cfg.scenario == "infrared":
        ref_dir = cfg.ref_dir if (cfg.ref_dir and cfg.ref_dir.exists()) else cfg.input_dir
        ref_profile = build_infrared_ref_profile(ref_dir)
        if cfg.use_vlm and ref_profile.get("sample_paths"):
            ref_strip_rel = "visuals/_ref_ir_strip.jpg"
            ref_strip_pil = render_ir_reference_strip(ref_profile["sample_paths"], visuals_dir / "_ref_ir_strip.jpg")

    vlm_client: VLMClient | None = None
    if cfg.use_vlm:
        vlm_client = VLMClient(
            endpoint=cfg.endpoint,
            model=cfg.model,
            api_key=cfg.api_key,
            timeout=cfg.timeout,
            think=cfg.think,
        )

    dims = SCENARIO_META[cfg.scenario]["dimensions"]
    dim_keys = [d["key"] for d in dims]

    def _emit(payload: dict[str, Any]) -> None:
        if on_progress:
            on_progress(payload)

    _emit(
        {
            "event": "started",
            "total": len(selected),
            "scenario": cfg.scenario,
            "use_vlm": cfg.use_vlm,
            "source_dir": str(effective_source_dir) if effective_source_dir else "",
        }
    )

    def _eval_one(idx: int, img_path: Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        paired_src = _match_paired_file(img_path.stem, effective_source_dir)

        if cfg.scenario == "small_target":
            cv_res = evaluate_small_target_cv(
                img_path=img_path,
                visuals_dir=visuals_dir,
                xml_dir=cfg.xml_dir,
                source_bg_path=paired_src,
            )
            prompt = build_small_target_prompt(
                objects_info=cv_res["objects"],
                cv_summary=cv_res["raw_metrics"],
                has_zoom_panel=len(cv_res["_vlm_images"]) > 1,
            )
        elif cfg.scenario == "weather_edit":
            cv_res = evaluate_weather_edit_cv(
                edited_path=img_path,
                visuals_dir=visuals_dir,
                target_weather=cfg.target_weather,
                source_path=paired_src,
                xml_dir=cfg.xml_dir,
            )
            prompt = build_weather_edit_prompt(
                target_weather=cfg.target_weather,
                has_source=paired_src is not None,
                cv_summary=cv_res["raw_metrics"],
                object_count=cv_res["object_count"],
            )
        else:
            cv_res = evaluate_infrared_cv(
                ir_path=img_path,
                visuals_dir=visuals_dir,
                ref_profile=ref_profile or build_infrared_ref_profile(None),
                visible_path=paired_src,
                xml_dir=cfg.xml_dir,
                ref_strip_pil=ref_strip_pil,
            )
            prompt = build_infrared_prompt(
                has_visible=paired_src is not None,
                has_ref_strip=ref_strip_pil is not None,
                cv_summary=cv_res["raw_metrics"],
                polarity=cfg.polarity,
            )

        vlm_status = "skipped"
        vlm_scores: dict[str, float] | None = None
        vlm_overall: float | None = None
        vlm_verdict: str | None = None
        vlm_defects: list[str] = []
        vlm_per_obj: list[dict[str, Any]] = []
        vlm_obj_map: dict[int, dict[str, Any]] = {}
        vlm_summary = ""
        vlm_meta: dict[str, Any] = {}

        if vlm_client is not None:
            if cfg.scenario == "small_target" and cv_res["objects"] and cv_res.get("_vlm_object_pairs"):
                # Focused per-target dual-image VLM inspection (prevents multi-target template parroting & missed rooftops!)
                obj_by_idx = {int(o["index"]): o for o in cv_res["objects"]}
                total_objs = len(cv_res["objects"])
                total_vlm_ms = 0.0
                ok_cnt = 0
                last_err = ""
                for oidx, pair_pils in cv_res["_vlm_object_pairs"]:
                    b64s = [
                        image_to_base64_jpeg(pair_pils[0], quality=88, max_side=1024),
                        image_to_base64_jpeg(pair_pils[1], quality=90, max_side=512),
                    ]
                    obj_prompt = build_small_target_object_prompt(obj_by_idx[oidx], total_objects=total_objs)
                    parsed_obj, meta_obj = vlm_client.ask_json(
                        images_b64=b64s,
                        prompt=obj_prompt,
                        required_key="scores",
                        system_prompt=SMALL_TARGET_OBJECT_SYSTEM_PROMPT,
                        max_tokens=1600,
                        retries=2,
                    )
                    total_vlm_ms += float(meta_obj.get("latency_ms") or 0.0)
                    if parsed_obj and isinstance(parsed_obj.get("scores"), dict):
                        ok_cnt += 1
                        po_entry = dict(parsed_obj)
                        po_entry["index"] = oidx
                        vlm_obj_map[oidx] = po_entry
                        vlm_per_obj.append(po_entry)
                    else:
                        last_err = str(meta_obj.get("error") or "unknown")
                vlm_meta = {"ok": ok_cnt > 0, "latency_ms": round(total_vlm_ms, 1), "error": last_err if ok_cnt == 0 else ""}
                if ok_cnt > 0:
                    vlm_status = "ok"
                    vlm_scores = {}
                else:
                    vlm_status = "error"
                    vlm_summary = f"多模态模型逐目标复核失败，已自动回退为纯客观指标：{last_err}"
            else:
                b64s = [image_to_base64_jpeg(im, quality=88, max_side=1280) for im in cv_res["_vlm_images"]]
                max_tok = 2400 if (cfg.scenario == "small_target" and cv_res["object_count"] >= 2) else 1600
                parsed, vlm_meta = vlm_client.ask_json(
                    images_b64=b64s,
                    prompt=prompt,
                    required_key="scores",
                    system_prompt=SYSTEM_PROMPT,
                    max_tokens=max_tok,
                    retries=3,
                )
                if parsed and isinstance(parsed.get("scores"), dict):
                    vlm_status = "ok"
                    raw_sc = parsed["scores"]
                    vlm_scores = {}
                    for k in dim_keys:
                        val = raw_sc.get(k)
                        if isinstance(val, (int, float)):
                            vlm_scores[k] = round(float(np.clip(val, 0.0, 100.0)), 1)
                    vlm_overall = (
                        round(float(np.clip(parsed["overall_score"], 0.0, 100.0)), 1)
                        if isinstance(parsed.get("overall_score"), (int, float))
                        else _compute_weighted_dim_score(vlm_scores, cfg.scenario)
                    )
                    vlm_verdict = str(parsed.get("verdict") or "").upper()
                    if vlm_verdict not in ("PASS", "WARN", "FAIL"):
                        vlm_verdict = None
                    if isinstance(parsed.get("defect_tags"), list):
                        vlm_defects = [str(t).strip() for t in parsed["defect_tags"] if str(t).strip()]
                    if isinstance(parsed.get("per_object"), list):
                        vlm_per_obj = parsed["per_object"]
                        for po in vlm_per_obj:
                            if isinstance(po, dict) and isinstance(po.get("index"), (int, float)):
                                vlm_obj_map[int(po["index"])] = po
                    if isinstance(parsed.get("scene_shadow_direction"), str) and parsed["scene_shadow_direction"].strip():
                        cv_res["raw_metrics"]["scene_shadow_direction"] = parsed["scene_shadow_direction"].strip()
                    vlm_summary = str(parsed.get("summary") or "").strip()
                else:
                    vlm_status = "error"
                    vlm_summary = f"多模态模型调用失败，已自动回退为纯客观指标：{vlm_meta.get('error', 'unknown')}"

        # Fuse VLM + CV scores using dimension-specific expert authority & bidirectional physical/semantic cross-checks
        cv_dims = cv_res["dim_cv_scores"]
        fused_dims: dict[str, float | None] = {}
        w_vlm = float(np.clip(cfg.vlm_weight, 0.0, 1.0)) if (vlm_status == "ok" and (vlm_scores is not None or vlm_obj_map)) else 0.0
        dim_meta_map = {d["key"]: d for d in dims}

        objects_out = cv_res["objects"]
        any_obj_fail = False
        any_catastrophic_place = False
        any_cv_halo_veto = False
        per_obj_all_defects: list[str] = []

        if cfg.scenario == "small_target" and objects_out:
            for obj in objects_out:
                oidx = int(obj["index"])
                po = vlm_obj_map.get(oidx)
                o_cv_dims = obj.get("cv_dim_scores") or {k: None for k in dim_keys}

                halo_idx = float(obj.get("dark_halo_index", 0.0))
                opp_pairs = _parse_opp_pairs(obj.get("halo_opp_pairs", "0/6"))
                fringe_idx = float(obj.get("bright_fringe_index", 0.0))
                body_dl = float(obj.get("body_delta_l", 0.0))

                o_vlm_dims: dict[str, float] | None = None
                o_vlm_overall: float | None = None
                o_vlm_verdict: str | None = None
                o_vlm_tags: list[str] = []
                o_issue = ""
                underfoot_surface = ""
                edge_visual_state = ""
                visual_obs = ""
                catastrophic_placement = False

                if po and w_vlm > 0:
                    raw_po_sc = po.get("scores") if isinstance(po.get("scores"), dict) else None
                    if raw_po_sc:
                        o_vlm_dims = {}
                        for k in dim_keys:
                            if isinstance(raw_po_sc.get(k), (int, float)):
                                o_vlm_dims[k] = round(float(np.clip(raw_po_sc[k], 0.0, 100.0)), 1)

                    underfoot_surface = str(po.get("underfoot_surface") or "").strip()
                    edge_visual_state = str(po.get("edge_visual_state") or "").strip()
                    visual_obs = str(po.get("touching_pixels_desc") or po.get("visual_observation") or "").strip()
                    touches_roof = bool(po.get("touches_building_or_roof"))
                    touches_twi = bool(po.get("touches_tower_or_wall_or_island"))

                    # Deterministic semantic placement grounding rule
                    if touches_roof or touches_twi or _is_abnormal_surface(underfoot_surface):
                        catastrophic_placement = True
                        if o_vlm_dims is None:
                            o_vlm_dims = {}
                        o_vlm_dims["placement_rationality"] = min(float(o_vlm_dims.get("placement_rationality", 15.0)), 20.0)
                        o_vlm_tags.append("放置不合理")
                    elif o_vlm_dims and o_vlm_dims.get("placement_rationality", 100.0) <= 30.0:
                        catastrophic_placement = True
                        o_vlm_tags.append("放置不合理")

                    # Map grounded edge_visual_state with CV cross-verification
                    if "白边" in edge_visual_state or "毛刺" in edge_visual_state:
                        o_vlm_tags.append("白边/抠图毛刺")
                    elif "曝光" in edge_visual_state or "色温" in edge_visual_state:
                        o_vlm_tags.append("光照色温冲突")
                    elif "黑边" in edge_visual_state or "描边" in edge_visual_state:
                        if halo_idx >= 12.0 or opp_pairs >= 2:
                            o_vlm_tags.append("黑边/轮廓光晕")
                        elif o_vlm_dims and o_vlm_dims.get("edge_blending", 100.0) <= 45.0:
                            o_vlm_tags.append("贴图边缘光晕")

                    if isinstance(po.get("defect_tags"), list):
                        for t in po["defect_tags"]:
                            ts = str(t).strip()
                            if ts and ts not in o_vlm_tags:
                                o_vlm_tags.append(ts)

                    if o_vlm_dims:
                        o_vlm_overall = _compute_weighted_dim_score(o_vlm_dims, cfg.scenario)
                    elif isinstance(po.get("overall_score"), (int, float)):
                        o_vlm_overall = round(float(np.clip(po["overall_score"], 0.0, 100.0)), 1)
                    pv = str(po.get("verdict") or "").upper()
                    if pv in ("PASS", "WARN", "FAIL"):
                        o_vlm_verdict = pv
                    o_issue = str(po.get("issue") or "").strip()

                # Fuse per-object 5 dimensions with per-dimension expert authority weights
                o_fused_dims: dict[str, float | None] = {}
                for k in dim_keys:
                    cv_v = o_cv_dims.get(k)
                    vlm_v = o_vlm_dims.get(k) if o_vlm_dims else None
                    o_fused_dims[k] = _fuse_dim_value(vlm_v, cv_v, dim_meta_map[k], w_vlm)

                # Merge tags with bidirectional CV <-> VLM cross-verification
                o_tags: list[str] = []
                for t in o_vlm_tags + list(obj.get("defect_tags") or []):
                    if t and t not in o_tags:
                        o_tags.append(t)

                # Cross-check 1: CV confirms severe 360-deg black outline (e.g. 000006#2, 000009#2, 000005#2) -> physical veto!
                cv_halo_veto = halo_idx >= 60.0
                if cv_halo_veto:
                    any_cv_halo_veto = True
                    if o_cv_dims.get("edge_blending") is not None and o_fused_dims.get("edge_blending") is not None:
                        o_fused_dims["edge_blending"] = round(min(float(o_fused_dims["edge_blending"]), float(o_cv_dims["edge_blending"]) + 6.0), 1)
                    if o_cv_dims.get("lighting_shadow") is not None and o_fused_dims.get("lighting_shadow") is not None:
                        o_fused_dims["lighting_shadow"] = round(min(float(o_fused_dims["lighting_shadow"]), float(o_cv_dims["lighting_shadow"]) + 10.0), 1)
                    if "黑边/轮廓光晕" not in o_tags:
                        o_tags.insert(0, "黑边/轮廓光晕")
                elif halo_idx < 12.0 and opp_pairs <= 1:
                    # Cross-check 2: CV proves NO black halo -> never let noisy VLM hallucination hard-fail a clean target!
                    if "黑边/轮廓光晕" in o_tags:
                        o_tags.remove("黑边/轮廓光晕")
                        if (o_fused_dims.get("edge_blending") or 100.0) < 62.0 and "贴图边缘光晕" not in o_tags:
                            o_tags.append("贴图边缘光晕")

                # Cross-check 3: CV confirms severe bright/jagged matting fringe (e.g. 000007#2/#3, 000002#2) -> physical veto!
                cv_fringe_veto = fringe_idx >= 65.0
                if cv_fringe_veto:
                    if o_cv_dims.get("edge_blending") is not None and o_fused_dims.get("edge_blending") is not None:
                        o_fused_dims["edge_blending"] = round(min(float(o_fused_dims["edge_blending"]), float(o_cv_dims["edge_blending"]) + 8.0), 1)
                    if "白边/抠图毛刺" not in o_tags:
                        o_tags.append("白边/抠图毛刺")

                # Cross-check 4: CV confirms extreme exposure/glare mismatch on dark background (e.g. 000007 dL=+83..+88)
                if body_dl >= 70.0 and o_cv_dims.get("lighting_shadow") is not None and float(o_cv_dims["lighting_shadow"]) <= 56.0:
                    if o_fused_dims.get("lighting_shadow") is not None:
                        o_fused_dims["lighting_shadow"] = round(min(float(o_fused_dims["lighting_shadow"]), float(o_cv_dims["lighting_shadow"]) + 12.0), 1)
                    if "光照色温冲突" not in o_tags:
                        o_tags.append("光照色温冲突")

                # Cross-check 5: Semantic placement catastrophe
                if catastrophic_placement or (o_fused_dims.get("placement_rationality") is not None and float(o_fused_dims["placement_rationality"]) <= 25.0):
                    catastrophic_placement = True
                    any_catastrophic_place = True
                    if "放置不合理" not in o_tags:
                        o_tags.insert(0, "放置不合理")

                per_obj_all_defects.extend(o_tags)

                # Compute per-object final score strictly from cross-verified 5D fused scores + catastrophic hard ceilings
                o_final = _compute_weighted_dim_score(o_fused_dims, cfg.scenario)
                if catastrophic_placement:
                    o_final = min(o_final, 32.0)
                if cv_halo_veto or "框内漏目标" in o_tags:
                    o_final = min(o_final, 38.0)
                elif "黑边/轮廓光晕" in o_tags:
                    o_final = min(o_final, round(cfg.warn_threshold - 5.0, 1))
                if cv_fringe_veto:
                    o_final = min(o_final, 48.0)
                elif "白边/抠图毛刺" in o_tags:
                    o_final = min(o_final, round(cfg.warn_threshold - 2.0, 1))
                o_final = round(o_final, 1)

                o_verdict = _decide_verdict(
                    final_score=o_final,
                    defect_tags=o_tags,
                    vlm_verdict=o_vlm_verdict,
                    pass_thr=cfg.pass_threshold,
                    warn_thr=cfg.warn_threshold,
                )
                measured_o_dims = [float(v) for v in o_fused_dims.values() if v is not None]
                if measured_o_dims:
                    min_od = min(measured_o_dims)
                    if min_od < 45.0:
                        o_verdict = "FAIL"
                    elif min_od < 55.0 and o_verdict == "PASS":
                        o_verdict = "WARN"

                if o_verdict == "FAIL":
                    any_obj_fail = True

                # Ensure diagnostic text strictly matches hard physical/semantic vetoes (never contradicts low score!)
                issue_prefixes: list[str] = []
                if catastrophic_placement and not any(k in o_issue for k in ("屋顶", "房顶", "铁塔", "环岛", "花坛", "穿模", "水面", "异常")):
                    issue_prefixes.append(f"【放置红线】目标位于异常地物（{underfoot_surface or '异常表面'}）")
                if cv_halo_veto and not any(k in o_issue for k in ("黑边", "描边", "光晕")):
                    issue_prefixes.append(f"【CV像素复核拦截】目标四周存在严重360°黑边描边（黑边指数 {halo_idx:.0f}，环绕 {obj.get('halo_sectors')}，对向 {obj.get('halo_opp_pairs')}）")
                if cv_fringe_veto and not any(k in o_issue for k in ("白边", "毛刺", "锯齿")):
                    issue_prefixes.append(f"【CV像素复核拦截】边缘存在明显白边/锯齿抠图毛刺（毛刺指数 {fringe_idx:.0f}）")
                if issue_prefixes:
                    o_issue = "；".join(issue_prefixes) + (f"。{o_issue}" if o_issue else "。")
                if not o_issue:
                    o_issue = _build_object_cv_issue(obj, o_tags, o_verdict)

                obj["dim_scores"] = o_fused_dims
                obj["vlm_dim_scores"] = o_vlm_dims
                obj["cv_dim_scores"] = o_cv_dims
                obj["vlm_score"] = o_vlm_overall
                obj["final_score"] = o_final
                obj["verdict"] = o_verdict
                obj["defect_tags"] = o_tags
                obj["underfoot_surface"] = underfoot_surface
                obj["edge_visual_state"] = edge_visual_state
                obj["visual_observation"] = visual_obs
                obj["issue"] = o_issue

            # Re-draw overview, composite strip & individual high-res crops using final fused scores/verdicts
            rerender_small_target_visuals(img_path, visuals_dir, objects_out)

            # Aggregate image-level VLM scores from per-object VLM scores (weakest-link bucket)
            if w_vlm > 0 and any(o.get("vlm_dim_scores") for o in objects_out):
                agg_vlm_dims: dict[str, float] = {}
                for k in dim_keys:
                    vvals = [float(o["vlm_dim_scores"][k]) for o in objects_out if (o.get("vlm_dim_scores") or {}).get(k) is not None]
                    if vvals:
                        agg_vlm_dims[k] = round(0.55 * float(np.mean(vvals)) + 0.45 * float(np.min(vvals)), 1)
                vlm_scores = agg_vlm_dims
                v_ovs = [float(o["vlm_score"]) for o in objects_out if o.get("vlm_score") is not None]
                if v_ovs:
                    vlm_overall = round(0.55 * float(np.mean(v_ovs)) + 0.45 * float(np.min(v_ovs)), 1)

            # Image-level weakest-link (bucket effect): 0.55 * mean + 0.45 * min across objects
            for k in dim_keys:
                vals = [float(o["dim_scores"][k]) for o in objects_out if o["dim_scores"].get(k) is not None]
                if vals:
                    bucket_val = 0.55 * float(np.mean(vals)) + 0.45 * float(np.min(vals))
                    fused_dims[k] = round(float(np.clip(bucket_val, 0.0, 100.0)), 1)
                elif w_vlm > 0 and vlm_scores and k in vlm_scores:
                    fused_dims[k] = round(float(vlm_scores[k]), 1)
                else:
                    fused_dims[k] = None

            o_finals = [float(o["final_score"]) for o in objects_out]
            min_o_final = float(np.min(o_finals))
            bucket_overall = 0.55 * float(np.mean(o_finals)) + 0.45 * min_o_final
            if any_catastrophic_place:
                bucket_overall = min(bucket_overall, min_o_final + 14.0)
            elif any_cv_halo_veto:
                bucket_overall = min(bucket_overall, min_o_final + 16.0)
            final_score = round(float(np.clip(bucket_overall, 0.0, 100.0)), 1)

            # Synthesize clear factual multi-target Chinese summary when using focused per-object VLM mode
            if w_vlm > 0 and not vlm_summary:
                vlm_summary = _build_small_target_hybrid_summary(objects_out, final_score, cfg.pass_threshold, cfg.warn_threshold)
        else:
            for k in dim_keys:
                vlm_v = vlm_scores.get(k) if (w_vlm > 0 and vlm_scores) else None
                fused_dims[k] = _fuse_dim_value(vlm_v, cv_dims.get(k), dim_meta_map[k], w_vlm)

            dim_weighted = _compute_weighted_dim_score(fused_dims, cfg.scenario)
            if w_vlm > 0 and vlm_overall is not None:
                final_score = round(min(dim_weighted, 0.5 * dim_weighted + 0.5 * (w_vlm * vlm_overall + (1.0 - w_vlm) * cv_res["cv_overall"])), 1)
            else:
                final_score = dim_weighted

        # Merge defect tags deduplicated (for small_target with objects, rely on cross-verified per-object tags!)
        merged_defects: list[str] = []
        tag_source = per_obj_all_defects if (cfg.scenario == "small_target" and objects_out) else (vlm_defects + per_obj_all_defects + cv_res["defect_flags"])
        for t in tag_source:
            if t and t not in merged_defects:
                merged_defects.append(t)

        verdict = _decide_verdict(
            final_score=final_score,
            defect_tags=merged_defects,
            vlm_verdict=vlm_verdict,
            pass_thr=cfg.pass_threshold,
            warn_thr=cfg.warn_threshold,
        )
        if (any_catastrophic_place or any_cv_halo_veto) and verdict != "FAIL":
            verdict = "FAIL"
        elif any_obj_fail and verdict == "PASS":
            verdict = "WARN" if final_score >= cfg.pass_threshold else "FAIL"

        if not vlm_summary:
            vlm_summary = _build_cv_diagnostic_summary(cfg.scenario, cv_res["raw_metrics"], merged_defects, verdict, objects_out)

        return {
            "index": idx,
            "id": img_path.stem,
            "filename": img_path.name,
            "path": str(img_path),
            "source_path": str(paired_src) if paired_src else "",
            "scenario": cfg.scenario,
            "final_score": final_score,
            "verdict": verdict,
            "vlm_status": vlm_status,
            "vlm_overall": vlm_overall,
            "cv_overall": cv_res["cv_overall"],
            "dim_scores": fused_dims,
            "vlm_dim_scores": vlm_scores,
            "cv_dim_scores": cv_dims,
            "defect_tags": merged_defects,
            "summary": vlm_summary,
            "per_object": vlm_per_obj,
            "objects": cv_res["objects"],
            "object_count": cv_res["object_count"],
            "raw_metrics": cv_res["raw_metrics"],
            "visuals": cv_res["visuals"],
            "vlm_latency_ms": vlm_meta.get("latency_ms"),
            "vlm_error": vlm_meta.get("error", ""),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "_crop_vecs": cv_res.get("_crop_vecs", []),
        }

    records: list[dict[str, Any]] = []
    all_crop_vecs: list[np.ndarray] = []
    max_workers = max(1, min(int(cfg.workers), len(selected)))

    if max_workers == 1:
        for i, p in enumerate(selected, 1):
            if stop_event and stop_event.is_set():
                break
            rec = _eval_one(i, p)
            all_crop_vecs.extend(rec.pop("_crop_vecs", []))
            records.append(rec)
            _emit(
                {
                    "event": "item",
                    "done": len(records),
                    "total": len(selected),
                    "filename": rec["filename"],
                    "final_score": rec["final_score"],
                    "verdict": rec["verdict"],
                    "vlm_status": rec["vlm_status"],
                    "thumb": rec["visuals"].get("primary", ""),
                }
            )
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            future_map = {ex.submit(_eval_one, i, p): (i, p) for i, p in enumerate(selected, 1)}
            for fut in as_completed(future_map):
                if stop_event and stop_event.is_set():
                    break
                rec = fut.result()
                all_crop_vecs.extend(rec.pop("_crop_vecs", []))
                records.append(rec)
                _emit(
                    {
                        "event": "item",
                        "done": len(records),
                        "total": len(selected),
                        "filename": rec["filename"],
                        "final_score": rec["final_score"],
                        "verdict": rec["verdict"],
                        "vlm_status": rec["vlm_status"],
                        "thumb": rec["visuals"].get("primary", ""),
                    }
                )

    records.sort(key=lambda r: r["index"])

    # Aggregate summary
    verdict_counts = Counter(r["verdict"] for r in records)
    vlm_status_counts = Counter(r["vlm_status"] for r in records)
    defect_counts = Counter(tag for r in records for tag in r["defect_tags"])
    final_scores = [r["final_score"] for r in records]
    cv_scores = [r["cv_overall"] for r in records]
    vlm_valid_scores = [r["vlm_overall"] for r in records if r["vlm_overall"] is not None]

    dim_averages: dict[str, float | None] = {}
    for d in dims:
        k = d["key"]
        vals = [float(r["dim_scores"][k]) for r in records if r["dim_scores"].get(k) is not None]
        dim_averages[k] = round(float(np.mean(vals)), 1) if vals else None

    # Score histogram (10 bins: 0-10 .. 90-100)
    hist_bins = [0] * 10
    for sc in final_scores:
        b_idx = min(9, max(0, int(sc // 10)))
        hist_bins[b_idx] += 1

    batch_extras: dict[str, Any] = {}
    if cfg.scenario == "small_target":
        div = compute_crop_diversity(all_crop_vecs)
        batch_extras["crop_diversity_index"] = div
        batch_extras["total_objects"] = sum(r["object_count"] for r in records)
        areas = [o["area_ratio_pct"] for r in records for o in r["objects"]]
        if areas:
            batch_extras["median_obj_area_pct"] = round(float(np.median(areas)), 3)
    elif cfg.scenario == "infrared" and ref_profile:
        batch_extras["ref_profile"] = {k: v for k, v in ref_profile.items() if k != "hist_64"}
        batch_extras["ref_strip"] = ref_strip_rel
        wds = [r["raw_metrics"]["ref_hist_wasserstein"] for r in records if r["raw_metrics"].get("ref_hist_wasserstein") is not None]
        if wds:
            batch_extras["mean_hist_wasserstein"] = round(float(np.mean(wds)), 2)
        pseudo_cnt = sum(1 for r in records if "伪红外灰度滤镜" in r["defect_tags"])
        batch_extras["pseudo_ir_flagged"] = pseudo_cnt
    elif cfg.scenario == "weather_edit":
        batch_extras["target_weather"] = cfg.target_weather
        ed_pres = [r["raw_metrics"]["edge_preservation"] for r in records if r["raw_metrics"].get("edge_preservation") is not None]
        if ed_pres:
            batch_extras["mean_edge_preservation"] = round(float(np.mean(ed_pres)), 3)

    n_total = len(records)
    summary: dict[str, Any] = {
        "run_id": cfg.out_dir.name,
        "title": cfg.run_title or f"{SCENARIO_META[cfg.scenario]['name']} · {cfg.input_dir.name}",
        "created_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "scenario": cfg.scenario,
        "scenario_name": SCENARIO_META[cfg.scenario]["name"],
        "scenario_desc": SCENARIO_META[cfg.scenario]["description"],
        "dimensions": dims,
        "config": {
            "input_dir": str(cfg.input_dir),
            "source_dir": str(effective_source_dir) if effective_source_dir else "",
            "ref_dir": str(cfg.ref_dir) if cfg.ref_dir else "",
            "xml_dir": str(cfg.xml_dir) if cfg.xml_dir else "",
            "use_vlm": cfg.use_vlm,
            "endpoint": cfg.endpoint if cfg.use_vlm else "",
            "model": cfg.model if cfg.use_vlm else "纯CV客观引擎",
            "vlm_weight": cfg.vlm_weight if cfg.use_vlm else 0.0,
            "pass_threshold": cfg.pass_threshold,
            "warn_threshold": cfg.warn_threshold,
            "target_weather": cfg.target_weather if cfg.scenario == "weather_edit" else "",
            "polarity": cfg.polarity if cfg.scenario == "infrared" else "",
        },
        "kpis": {
            "total_images": n_total,
            "available_in_dir": len(all_images),
            "pass_count": verdict_counts["PASS"],
            "warn_count": verdict_counts["WARN"],
            "fail_count": verdict_counts["FAIL"],
            "pass_rate": round(100.0 * verdict_counts["PASS"] / max(n_total, 1), 1),
            "mean_score": round(float(np.mean(final_scores)), 1) if final_scores else 0.0,
            "median_score": round(float(np.median(final_scores)), 1) if final_scores else 0.0,
            "min_score": round(float(np.min(final_scores)), 1) if final_scores else 0.0,
            "max_score": round(float(np.max(final_scores)), 1) if final_scores else 0.0,
            "mean_cv_score": round(float(np.mean(cv_scores)), 1) if cv_scores else 0.0,
            "mean_vlm_score": round(float(np.mean(vlm_valid_scores)), 1) if vlm_valid_scores else None,
            "vlm_ok_count": vlm_status_counts["ok"],
            "vlm_error_count": vlm_status_counts["error"],
            "vlm_skipped_count": vlm_status_counts["skipped"],
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        },
        "dim_averages": dim_averages,
        "score_histogram": hist_bins,
        "defect_ranking": [{"tag": k, "count": v} for k, v in defect_counts.most_common(12)],
        "batch_extras": batch_extras,
    }

    # Persist artifacts
    (cfg.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (cfg.out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_csv(cfg.out_dir / "results.csv", records, dim_keys)
    if cfg.scenario == "small_target":
        _write_objects_csv(cfg.out_dir / "objects.csv", records, dim_keys)

    # Generate standalone interactive HTML showcase report
    from report_builder import build_html_report

    report_path = cfg.out_dir / "report.html"
    build_html_report(summary=summary, records=records, out_html=report_path)

    _emit(
        {
            "event": "done",
            "run_id": summary["run_id"],
            "report_path": str(report_path),
            "kpis": summary["kpis"],
        }
    )
    return {"summary": summary, "records": records, "report_path": str(report_path)}


_OVERRIDE_IO_LOCK = threading.Lock()


def _recompute_summary_from_records(summary: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute KPIs, 5D averages, histogram, and defect Pareto from current records (post human overrides)."""
    dims = summary.get("dimensions") or SCENARIO_META[summary["scenario"]]["dimensions"]
    verdict_counts = Counter(r["verdict"] for r in records)
    vlm_status_counts = Counter(r.get("vlm_status", "skipped") for r in records)
    defect_counts = Counter(tag for r in records for tag in (r.get("defect_tags") or []))
    final_scores = [float(r["final_score"]) for r in records]
    cv_scores = [float(r.get("cv_overall", 0.0)) for r in records]
    vlm_valid_scores = [float(r["vlm_overall"]) for r in records if r.get("vlm_overall") is not None]

    dim_averages: dict[str, float | None] = {}
    for d in dims:
        k = d["key"]
        vals = [float(r["dim_scores"][k]) for r in records if (r.get("dim_scores") or {}).get(k) is not None]
        dim_averages[k] = round(float(np.mean(vals)), 1) if vals else None

    hist_bins = [0] * 10
    for sc in final_scores:
        b_idx = min(9, max(0, int(sc // 10)))
        hist_bins[b_idx] += 1

    n_total = len(records)
    override_imgs = sum(1 for r in records if r.get("human_modified"))
    override_objs = sum(
        1 for r in records for o in (r.get("objects") or []) if o.get("human_override")
    )
    kpis = dict(summary.get("kpis") or {})
    kpis.update(
        {
            "total_images": n_total,
            "pass_count": verdict_counts["PASS"],
            "warn_count": verdict_counts["WARN"],
            "fail_count": verdict_counts["FAIL"],
            "pass_rate": round(100.0 * verdict_counts["PASS"] / max(n_total, 1), 1),
            "mean_score": round(float(np.mean(final_scores)), 1) if final_scores else 0.0,
            "median_score": round(float(np.median(final_scores)), 1) if final_scores else 0.0,
            "min_score": round(float(np.min(final_scores)), 1) if final_scores else 0.0,
            "max_score": round(float(np.max(final_scores)), 1) if final_scores else 0.0,
            "mean_cv_score": round(float(np.mean(cv_scores)), 1) if cv_scores else 0.0,
            "mean_vlm_score": round(float(np.mean(vlm_valid_scores)), 1) if vlm_valid_scores else None,
            "vlm_ok_count": vlm_status_counts["ok"],
            "vlm_error_count": vlm_status_counts["error"],
            "vlm_skipped_count": vlm_status_counts["skipped"],
            "human_override_images": override_imgs,
            "human_override_objects": override_objs,
        }
    )
    summary["kpis"] = kpis
    summary["dim_averages"] = dim_averages
    summary["score_histogram"] = hist_bins
    summary["defect_ranking"] = [{"tag": k, "count": v} for k, v in defect_counts.most_common(12)]
    return summary


def apply_human_override(run_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Apply or reset a human-in-the-loop score/tag override, cascade-recompute & persist all run artifacts."""
    with _OVERRIDE_IO_LOCK:
        summary_path = run_dir / "summary.json"
        jsonl_path = run_dir / "results.jsonl"
        if not summary_path.exists() or not jsonl_path.exists():
            raise FileNotFoundError(f"Run artifacts missing in {run_dir}")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        scenario = summary["scenario"]
        dims = summary.get("dimensions") or SCENARIO_META[scenario]["dimensions"]
        dim_keys = [d["key"] for d in dims]
        pass_thr = float(summary.get("config", {}).get("pass_threshold", 80.0))
        warn_thr = float(summary.get("config", {}).get("warn_threshold", 65.0))

        record_id = str(payload.get("record_id") or "").strip()
        rec = next((r for r in records if r.get("id") == record_id or r.get("filename") == record_id), None)
        if rec is None:
            raise KeyError(f"Record not found: {record_id}")

        obj_index = payload.get("obj_index")
        is_reset = bool(payload.get("reset", False))
        reason = str(payload.get("reason") or "").strip()
        explicit_verdict = str(payload.get("verdict") or "").upper().strip()
        if explicit_verdict not in ("PASS", "WARN", "FAIL"):
            explicit_verdict = ""
        now_iso = dt.datetime.now().isoformat(timespec="seconds")

        # Snapshot pristine image-level automated scores before first modification
        if "auto_snapshot" not in rec:
            rec["auto_snapshot"] = {
                "final_score": rec.get("final_score"),
                "verdict": rec.get("verdict"),
                "dim_scores": dict(rec.get("dim_scores") or {}),
                "defect_tags": list(rec.get("defect_tags") or []),
                "summary": rec.get("summary", ""),
            }

        feedback_entry: dict[str, Any] = {
            "timestamp": now_iso,
            "run_id": summary.get("run_id", run_dir.name),
            "scenario": scenario,
            "record_id": rec["id"],
            "filename": rec.get("filename", ""),
            "obj_index": obj_index,
            "action": "reset" if is_reset else "override",
            "reason": reason,
        }

        if scenario == "small_target" and obj_index is not None and rec.get("objects"):
            target_obj = next((o for o in rec["objects"] if int(o["index"]) == int(obj_index)), None)
            if target_obj is None:
                raise KeyError(f"Object #{obj_index} not found in {record_id}")

            if "auto_snapshot" not in target_obj:
                target_obj["auto_snapshot"] = {
                    "final_score": target_obj.get("final_score"),
                    "verdict": target_obj.get("verdict"),
                    "dim_scores": dict(target_obj.get("dim_scores") or {}),
                    "defect_tags": list(target_obj.get("defect_tags") or []),
                    "underfoot_surface": target_obj.get("underfoot_surface", ""),
                    "issue": target_obj.get("issue", ""),
                }

            snap = target_obj["auto_snapshot"]
            feedback_entry["auto_score"] = snap.get("final_score")
            feedback_entry["auto_tags"] = snap.get("defect_tags")
            feedback_entry["auto_surface"] = snap.get("underfoot_surface")

            if is_reset:
                target_obj["dim_scores"] = dict(snap["dim_scores"])
                target_obj["defect_tags"] = list(snap["defect_tags"])
                target_obj["underfoot_surface"] = snap.get("underfoot_surface", "")
                target_obj["final_score"] = snap["final_score"]
                target_obj["verdict"] = snap["verdict"]
                target_obj["issue"] = snap.get("issue", "")
                target_obj.pop("human_override", None)
            else:
                new_dims = dict(target_obj.get("dim_scores") or {})
                if isinstance(payload.get("dim_scores"), dict):
                    for k in dim_keys:
                        v = payload["dim_scores"].get(k)
                        if isinstance(v, (int, float)):
                            new_dims[k] = round(float(np.clip(v, 0.0, 100.0)), 1)
                target_obj["dim_scores"] = new_dims

                if isinstance(payload.get("defect_tags"), list):
                    clean_tags: list[str] = []
                    for t in payload["defect_tags"]:
                        ts = str(t).strip()
                        if ts and ts not in clean_tags:
                            clean_tags.append(ts)
                    target_obj["defect_tags"] = clean_tags

                if payload.get("underfoot_surface") is not None:
                    target_obj["underfoot_surface"] = str(payload["underfoot_surface"]).strip()

                # Recompute per-object score cleanly from human-corrected 5D & tags (respecting only tags human KEPT!)
                o_tags = list(target_obj.get("defect_tags") or [])
                o_final = _compute_weighted_dim_score(new_dims, scenario)
                if "放置不合理" in o_tags or (new_dims.get("placement_rationality") is not None and float(new_dims["placement_rationality"]) <= 25.0):
                    o_final = min(o_final, 32.0)
                if "黑边/轮廓光晕" in o_tags or "框内漏目标" in o_tags:
                    o_final = min(o_final, 38.0)
                if "白边/抠图毛刺" in o_tags:
                    o_final = min(o_final, 48.0)
                o_final = round(float(np.clip(o_final, 0.0, 100.0)), 1)

                if explicit_verdict:
                    o_verdict = explicit_verdict
                else:
                    o_verdict = _decide_verdict(o_final, o_tags, None, pass_thr, warn_thr)
                    measured = [float(v) for v in new_dims.values() if v is not None]
                    if measured:
                        if min(measured) < 45.0:
                            o_verdict = "FAIL"
                        elif min(measured) < 55.0 and o_verdict == "PASS":
                            o_verdict = "WARN"

                target_obj["final_score"] = o_final
                target_obj["verdict"] = o_verdict
                target_obj["human_override"] = {
                    "reason": reason or "人工核查后修正评分",
                    "updated_at": now_iso,
                    "auto_score": snap["final_score"],
                    "auto_verdict": snap["verdict"],
                    "explicit_verdict": explicit_verdict,
                }
                orig_issue = snap.get("issue", "")
                target_obj["issue"] = f"【人工已修正 {snap['final_score']}→{o_final}分】{reason or '已按人工目检纠偏'}。" + (
                    f"（原自动诊断：{orig_issue}）" if orig_issue else ""
                )

            feedback_entry["human_score"] = target_obj["final_score"]
            feedback_entry["human_tags"] = target_obj["defect_tags"]
            feedback_entry["human_surface"] = target_obj.get("underfoot_surface", "")

            # Cascade recalculation to parent image record across all objects
            objs = rec["objects"]
            any_obj_human = any(o.get("human_override") for o in objs)
            if not any_obj_human and not rec.get("human_override"):
                # Fully back to pristine automated state
                img_snap = rec["auto_snapshot"]
                rec["dim_scores"] = dict(img_snap["dim_scores"])
                rec["defect_tags"] = list(img_snap["defect_tags"])
                rec["final_score"] = img_snap["final_score"]
                rec["verdict"] = img_snap["verdict"]
                rec["summary"] = img_snap["summary"]
                rec["human_modified"] = False
            else:
                for k in dim_keys:
                    vals = [float(o["dim_scores"][k]) for o in objs if (o.get("dim_scores") or {}).get(k) is not None]
                    rec["dim_scores"][k] = round(0.55 * float(np.mean(vals)) + 0.45 * float(np.min(vals)), 1) if vals else None
                o_finals = [float(o["final_score"]) for o in objs]
                min_of = float(np.min(o_finals))
                bucket_ov = 0.55 * float(np.mean(o_finals)) + 0.45 * min_of
                has_bad_place = any("放置不合理" in (o.get("defect_tags") or []) for o in objs)
                has_bad_halo = any("黑边/轮廓光晕" in (o.get("defect_tags") or []) for o in objs)
                if has_bad_place:
                    bucket_ov = min(bucket_ov, min_of + 14.0)
                elif has_bad_halo:
                    bucket_ov = min(bucket_ov, min_of + 16.0)
                rec["final_score"] = round(float(np.clip(bucket_ov, 0.0, 100.0)), 1)

                merged_t: list[str] = []
                for o in objs:
                    for t in o.get("defect_tags") or []:
                        if t and t not in merged_t:
                            merged_t.append(t)
                rec["defect_tags"] = merged_t
                rec_v = _decide_verdict(rec["final_score"], merged_t, None, pass_thr, warn_thr)
                if (has_bad_place or has_bad_halo) and rec_v != "FAIL":
                    rec_v = "FAIL"
                elif any(o.get("verdict") == "FAIL" for o in objs) and rec_v == "PASS":
                    rec_v = "WARN" if rec["final_score"] >= pass_thr else "FAIL"
                rec["verdict"] = rec_v
                rec["human_modified"] = True
                rec["summary"] = "【含人工修正】" + _build_small_target_hybrid_summary(objs, rec["final_score"], pass_thr, warn_thr)

            # Re-render annotated overview & individual crop brackets to match updated verdicts/scores
            src_img = Path(rec.get("path", ""))
            if src_img.exists():
                rerender_small_target_visuals(src_img, run_dir / "visuals", objs)
        else:
            # Image-level override / reset (weather_edit, infrared, or direct full-image override)
            img_snap = rec["auto_snapshot"]
            feedback_entry["auto_score"] = img_snap.get("final_score")
            feedback_entry["auto_tags"] = img_snap.get("defect_tags")
            if is_reset:
                # Reset image and any per-object overrides
                for o in rec.get("objects") or []:
                    if "auto_snapshot" in o:
                        osnap = o["auto_snapshot"]
                        o["dim_scores"] = dict(osnap["dim_scores"])
                        o["defect_tags"] = list(osnap["defect_tags"])
                        o["underfoot_surface"] = osnap.get("underfoot_surface", "")
                        o["final_score"] = osnap["final_score"]
                        o["verdict"] = osnap["verdict"]
                        o["issue"] = osnap.get("issue", "")
                        o.pop("human_override", None)
                rec["dim_scores"] = dict(img_snap["dim_scores"])
                rec["defect_tags"] = list(img_snap["defect_tags"])
                rec["final_score"] = img_snap["final_score"]
                rec["verdict"] = img_snap["verdict"]
                rec["summary"] = img_snap["summary"]
                rec.pop("human_override", None)
                rec["human_modified"] = False
                if scenario == "small_target" and rec.get("objects") and Path(rec.get("path", "")).exists():
                    rerender_small_target_visuals(Path(rec["path"]), run_dir / "visuals", rec["objects"])
            else:
                new_dims = dict(rec.get("dim_scores") or {})
                if isinstance(payload.get("dim_scores"), dict):
                    for k in dim_keys:
                        v = payload["dim_scores"].get(k)
                        if isinstance(v, (int, float)):
                            new_dims[k] = round(float(np.clip(v, 0.0, 100.0)), 1)
                rec["dim_scores"] = new_dims
                if isinstance(payload.get("defect_tags"), list):
                    rec["defect_tags"] = [str(t).strip() for t in payload["defect_tags"] if str(t).strip()]
                new_final = _compute_weighted_dim_score(new_dims, scenario)
                rec["final_score"] = new_final
                rec["verdict"] = explicit_verdict or _decide_verdict(new_final, rec["defect_tags"], None, pass_thr, warn_thr)
                rec["human_override"] = {
                    "reason": reason or "人工核查后修正整图评分",
                    "updated_at": now_iso,
                    "auto_score": img_snap["final_score"],
                    "auto_verdict": img_snap["verdict"],
                    "explicit_verdict": explicit_verdict,
                }
                rec["human_modified"] = True
                rec["summary"] = f"【人工已修正 {img_snap['final_score']}→{new_final}分】{reason or '已按人工目检纠偏'}。" + (
                    f"（原自动诊断：{img_snap.get('summary', '')}）" if img_snap.get("summary") else ""
                )
            feedback_entry["human_score"] = rec["final_score"]
            feedback_entry["human_tags"] = rec["defect_tags"]

        # Persist human_overrides.json + calibration_feedback.jsonl
        ov_file = run_dir / "human_overrides.json"
        ov_map: dict[str, Any] = {}
        if ov_file.exists():
            try:
                ov_map = json.loads(ov_file.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                ov_map = {}
        ov_key = f"{rec['id']}#obj{obj_index}" if obj_index is not None else rec["id"]
        if is_reset:
            if obj_index is None:
                ov_map = {k: v for k, v in ov_map.items() if k != rec["id"] and not k.startswith(f"{rec['id']}#obj")}
            else:
                ov_map.pop(ov_key, None)
        else:
            ov_map[ov_key] = feedback_entry
        ov_file.write_text(json.dumps(ov_map, ensure_ascii=False, indent=2), encoding="utf-8")

        with (run_dir / "calibration_feedback.jsonl").open("a", encoding="utf-8") as fb:
            fb.write(json.dumps(feedback_entry, ensure_ascii=False) + "\n")

        # Recompute batch summary & persist ALL artifacts (summary.json, results.jsonl, CSVs, report.html)
        summary = _recompute_summary_from_records(summary, records)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        _write_csv(run_dir / "results.csv", records, dim_keys)
        if scenario == "small_target":
            _write_objects_csv(run_dir / "objects.csv", records, dim_keys)

        from report_builder import build_html_report

        build_html_report(summary=summary, records=records, out_html=run_dir / "report.html")
        return {
            "ok": True,
            "record": rec,
            "summary": summary,
            "overrides_count": len(ov_map),
            "cache_bust": int(time.time() * 1000),
        }


def _build_small_target_hybrid_summary(
    objects_out: list[dict[str, Any]],
    final_score: float,
    pass_thr: float,
    warn_thr: float,
) -> str:
    n = len(objects_out)
    n_pass = sum(1 for o in objects_out if o.get("verdict") == "PASS")
    n_fail = sum(1 for o in objects_out if o.get("verdict") == "FAIL")
    worst = min(objects_out, key=lambda o: float(o.get("final_score", 100.0)))
    if n_fail > 0:
        head = f"共核查 {n} 个小目标（{n_fail} 个不通过，整图综合 {final_score:.1f} 分）"
    elif final_score >= pass_thr:
        head = f"共核查 {n} 个小目标，全部视觉自然通过（{n_pass}/{n} PASS，综合 {final_score:.1f} 分）"
    else:
        head = f"共核查 {n} 个小目标，存在轻度瑕疵建议复核（综合 {final_score:.1f} 分）"

    briefs: list[str] = []
    for o in objects_out:
        surf = o.get("underfoot_surface") or "未标底面"
        tags = o.get("defect_tags") or []
        tag_str = f"[{'/'.join(tags[:2])}]" if tags else "[正常]"
        briefs.append(f"#{o['index']}({o.get('final_score', 0):.0f}分·{surf}{tag_str})")
    worst_detail = f" 最差目标 #{worst['index']}：{worst.get('issue', '')}" if n_fail > 0 else ""
    return f"{head}。逐目标概览：{'；'.join(briefs)}。{worst_detail}"


def _build_object_cv_issue(obj: dict[str, Any], tags: list[str], verdict: str) -> str:
    halo = obj.get("dark_halo_index", 0)
    fringe = obj.get("bright_fringe_index", 0)
    seam_r = obj.get("seam_fringe_ratio", 1.0)
    sharp = obj.get("sharpness_ratio", 1.0)
    grad = obj.get("grad95_ratio", 1.0)
    dl = obj.get("body_delta_l", 0.0)
    parts: list[str] = []
    if "黑边/轮廓光晕" in tags:
        parts.append(f"四周检测到明显黑边/轮廓光晕（黑边指数 {halo}，环绕 {obj.get('halo_sectors')}，对向 {obj.get('halo_opp_pairs')}，R={obj.get('shadow_dir_r')}）")
    if "白边/抠图毛刺" in tags:
        parts.append(f"轮廓过渡带存在明显白边/锯齿抠图毛刺（毛刺指数 {fringe}，过渡带高频比 {seam_r}×）")
    if "光照色温冲突" in tags:
        parts.append(f"目标亮度/色温与暗背景明显违和（亮度差 dL={dl:+.1f}，色度差 {obj.get('delta_ab')}）")
    if "锐度噪点断层" in tags:
        parts.append(f"清晰度与底图断层（锐度比 {sharp}×，梯度比 {grad}×，呈贴纸感）")
    if "尺度比例失调" in tags:
        parts.append(f"目标像素尺寸或面积占比异常（{obj.get('w')}×{obj.get('h')}，占比 {obj.get('area_ratio_pct')}%，同图比 {obj.get('sibling_scale_ratio')}×）")
    if "框内漏目标" in tags:
        parts.append(f"框内内部清晰度与前景对比度极低（clarity={obj.get('internal_clarity')}），疑似漏目标")
    if parts:
        return "；".join(parts) + "。"
    if tags:
        return f"命中客观风险：{'、'.join(tags)}（黑边 {halo}，毛刺 {fringe}，锐度比 {sharp}×）。"
    if verdict == "PASS":
        return f"客观边缘、曝光与清晰度表现良好（黑边 {halo}，毛刺 {fringe}，锐度比 {sharp}×）；语义放置与物理尺度待接入 VLM 复核。"
    return f"客观融合表现一般（黑边 {halo}，毛刺 {fringe}，锐度比 {sharp}×），建议复核。"


def _build_cv_diagnostic_summary(
    scenario: str,
    raw: dict[str, Any],
    defects: list[str],
    verdict: str,
    objects_out: list[dict[str, Any]] | None = None,
) -> str:
    prefix = {"PASS": "客观体检通过", "WARN": "存在客观风险建议复核", "FAIL": "触发客观质量红线建议拦截"}.get(verdict, "评估完成")
    if scenario == "small_target":
        worst_note = ""
        if objects_out:
            worst = min(objects_out, key=lambda o: o.get("final_score", o.get("obj_cv_score", 100.0)))
            worst_note = (
                f"最弱目标为 #{worst['index']}({worst['name']}，{worst.get('final_score', worst.get('obj_cv_score'))}分，"
                f"黑边 {worst.get('dark_halo_index', 0)} / 毛刺 {worst.get('bright_fringe_index', 0)})；"
            )
        detail = (
            f"共检出 {raw.get('object_count', 0)} 个标注小目标（仅对可客观验证维度按木桶加权，场景放置等语义维待 VLM 复核）。"
            f"{worst_note}最大黑边指数 {raw.get('dark_halo_index_max')}，最大毛刺指数 {raw.get('bright_fringe_index_max')}，"
            f"最大锐度比 {raw.get('sharpness_ratio_max')}×。"
        )
    elif scenario == "weather_edit":
        if raw.get("has_source"):
            detail = (
                f"目标天气【{raw.get('target_weather')}】，边缘结构保持率 {raw.get('edge_preservation')}，"
                f"亮度偏移 {raw.get('luminance_shift')}，暗通道偏移 {raw.get('dark_channel_shift')}，"
                f"景深雾差 {raw.get('fog_depth_diff')}。"
            )
        else:
            detail = f"目标天气【{raw.get('target_weather')}】（无原图对照，结构与保活维待 VLM/配对复核），暗通道均值 {raw.get('dark_channel_mean')}。"
    else:
        if raw.get("has_visible"):
            detail = (
                f"色彩残留 {raw.get('chroma_diff')}，STD={raw.get('ir_std')}，SF={raw.get('spatial_freq')}，"
                f"跨模态边缘对齐 {raw.get('edge_alignment')}，亮度相关 {raw.get('vis_ir_abs_corr')}（{raw.get('pseudo_gray_risk')}）。"
            )
        else:
            detail = f"色彩残留 {raw.get('chroma_diff')}，STD={raw.get('ir_std')}，SF={raw.get('spatial_freq')}，与参考红外直方图 Wasserstein 距离 {raw.get('ref_hist_wasserstein')}。"
    tag_note = f" 命中风险标签：{'、'.join(defects)}。" if defects else " 未触发客观红线告警。"
    return f"【纯客观模式】{prefix}。{detail}{tag_note}（接入多模态 VLM 后将补齐场景放置、阴影方向与物理尺度等语义评分）"


def _write_objects_csv(csv_path: Path, records: list[dict[str, Any]], dim_keys: list[str]) -> None:
    headers = [
        "image_index",
        "filename",
        "obj_index",
        "obj_name",
        "bbox",
        "size_px",
        "area_ratio_pct",
        "sibling_scale_ratio",
        "obj_verdict",
        "obj_final_score",
        "obj_auto_score",
        "obj_human_modified",
        "obj_human_reason",
        "obj_vlm_score",
        "obj_cv_score",
        "underfoot_surface",
        "edge_visual_state",
        *dim_keys,
        "dark_halo_index",
        "halo_sectors",
        "halo_opp_pairs",
        "shadow_dir_r",
        "bright_fringe_index",
        "seam_fringe_ratio",
        "body_delta_l",
        "delta_ab",
        "internal_clarity",
        "sharpness_ratio",
        "grad95_ratio",
        "obj_defect_tags",
        "obj_issue",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in records:
            for o in r.get("objects") or []:
                row = {
                    "image_index": r["index"],
                    "filename": r["filename"],
                    "obj_index": o.get("index"),
                    "obj_name": o.get("name"),
                    "bbox": f"{o.get('xmin')},{o.get('ymin')},{o.get('xmax')},{o.get('ymax')}",
                    "size_px": f"{o.get('w')}x{o.get('h')}",
                    "area_ratio_pct": o.get("area_ratio_pct", ""),
                    "sibling_scale_ratio": o.get("sibling_scale_ratio", ""),
                    "obj_verdict": o.get("verdict", ""),
                    "obj_final_score": o.get("final_score", o.get("obj_cv_score", "")),
                    "obj_auto_score": (o.get("auto_snapshot") or {}).get("final_score", o.get("final_score", o.get("obj_cv_score", ""))),
                    "obj_human_modified": "是" if o.get("human_override") else "",
                    "obj_human_reason": (o.get("human_override") or {}).get("reason", ""),
                    "obj_vlm_score": o.get("vlm_score") if o.get("vlm_score") is not None else "",
                    "obj_cv_score": o.get("obj_cv_score", ""),
                    "underfoot_surface": o.get("underfoot_surface", ""),
                    "edge_visual_state": o.get("edge_visual_state", ""),
                    "dark_halo_index": o.get("dark_halo_index", ""),
                    "halo_sectors": o.get("halo_sectors", ""),
                    "halo_opp_pairs": o.get("halo_opp_pairs", ""),
                    "shadow_dir_r": o.get("shadow_dir_r", ""),
                    "bright_fringe_index": o.get("bright_fringe_index", ""),
                    "seam_fringe_ratio": o.get("seam_fringe_ratio", ""),
                    "body_delta_l": o.get("body_delta_l", ""),
                    "delta_ab": o.get("delta_ab", ""),
                    "internal_clarity": o.get("internal_clarity", ""),
                    "sharpness_ratio": o.get("sharpness_ratio", ""),
                    "grad95_ratio": o.get("grad95_ratio", ""),
                    "obj_defect_tags": "; ".join(o.get("defect_tags") or []),
                    "obj_issue": o.get("issue", ""),
                }
                od = o.get("dim_scores") or {}
                for k in dim_keys:
                    v = od.get(k)
                    row[k] = "" if v is None else v
                writer.writerow(row)


def _write_csv(csv_path: Path, records: list[dict[str, Any]], dim_keys: list[str]) -> None:
    headers = [
        "index",
        "filename",
        "verdict",
        "final_score",
        "auto_score",
        "human_modified",
        "vlm_status",
        "vlm_overall",
        "cv_overall",
        *dim_keys,
        "defect_tags",
        "object_count",
        "summary",
        "path",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in records:
            row = {
                "index": r["index"],
                "filename": r["filename"],
                "verdict": r["verdict"],
                "final_score": r["final_score"],
                "auto_score": (r.get("auto_snapshot") or {}).get("final_score", r["final_score"]),
                "human_modified": "是" if r.get("human_modified") else "",
                "vlm_status": r["vlm_status"],
                "vlm_overall": r["vlm_overall"] if r["vlm_overall"] is not None else "",
                "cv_overall": r["cv_overall"],
                "defect_tags": "; ".join(r["defect_tags"]),
                "object_count": r["object_count"],
                "summary": r["summary"],
                "path": r["path"],
            }
            for k in dim_keys:
                v = r["dim_scores"].get(k)
                row[k] = "" if v is None else v
            writer.writerow(row)
