"""Self-contained end-to-end verification tests for VLM client, CV/physical metrics,
human-in-the-loop overrides, standalone HTML report generation, and FastAPI server.

Runs cleanly on any machine with zero external dataset or live VLM dependencies.
"""

from __future__ import annotations

import http.server
import json
import shutil
import socketserver
import sys
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cv_metrics import build_infrared_ref_profile, evaluate_infrared_cv, save_image_jpg
from eval_web_server import app
from evaluator import EvalConfig, apply_human_override, run_evaluation
from vlm_client import probe_endpoint


def _write_voc_xml(xml_path: Path, filename: str, w: int, h: int, boxes: list[tuple[str, int, int, int, int]]) -> None:
    objs = "\n".join(
        f"  <object><name>{name}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>"
        for name, x1, y1, x2, y2 in boxes
    )
    xml_path.write_text(
        f"<annotation><filename>{filename}</filename><size><width>{w}</width><height>{h}</height><depth>3</depth></size>\n{objs}\n</annotation>\n",
        encoding="utf-8",
    )


def _draw_textured_target(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    bw: int,
    bh: int,
    rng: np.random.Generator,
    black_halo: bool = False,
    one_side_shadow: bool = True,
    bg_trench: bool = False,
) -> tuple[int, int, int, int]:
    """Draw a synthetic aerial vehicle with optional realistic shadow, 360-deg black cutout halo, or background trench."""
    x1, y1 = cx - bw // 2, cy - bh // 2
    x2, y2 = x1 + bw, y1 + bh
    if bg_trench:
        # Background drainage trench extending completely across the image (should be topologically pruned!)
        cv2.line(canvas, (0, y1 - 3), (canvas.shape[1] - 1, y1 - 3), (18, 20, 22), 5)
    if black_halo:
        # Artificial 360-degree pitch-black cutout rim wrapping all sides
        cv2.rectangle(canvas, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (10, 12, 14), -1)
        inner_pad = 8
    else:
        inner_pad = 6
        if one_side_shadow:
            # Natural one-sided cast shadow only on bottom-right flank
            cv2.rectangle(canvas, (x1 + inner_pad + 5, y1 + inner_pad + 5), (x2 - 2, y2 - 2), (24, 28, 26), -1)
    # Detailed vehicle hull + turret texture
    body_h = max(8, (y2 - inner_pad) - (y1 + inner_pad))
    body_w = max(8, (x2 - inner_pad) - (x1 + inner_pad))
    tex = np.clip(
        np.full((body_h, body_w, 3), (112, 132, 142), dtype=np.float32) + rng.normal(0, 18.0, (body_h, body_w, 3)),
        30,
        230,
    ).astype(np.uint8)
    canvas[y1 + inner_pad : y1 + inner_pad + body_h, x1 + inner_pad : x1 + inner_pad + body_w] = tex
    cv2.rectangle(canvas, (cx - bw // 5, cy - bh // 5), (cx + bw // 5, cy + bh // 5), (85, 102, 112), 2)
    cv2.line(canvas, (cx, cy), (x2 - 4, cy - bh // 6), (72, 86, 94), 3)
    return x1, y1, x2, y2


def _build_synthetic_small_target_dataset(out_dir: Path) -> None:
    """Create 3 synthetic 512x512 aerial scenes covering clean targets, background trench, and 360-deg fake black halo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # Scene 1: clean natural targets on textured meadow/concrete (with subtle natural one-sided shadow)
    bg1 = np.clip(
        np.full((512, 512, 3), (118, 134, 126), dtype=np.float32) + rng.normal(0, 7.0, (512, 512, 3)),
        0,
        255,
    ).astype(np.uint8)
    b1 = _draw_textured_target(bg1, 150, 170, 76, 56, rng, black_halo=False, one_side_shadow=True)
    b2 = _draw_textured_target(bg1, 355, 330, 80, 60, rng, black_halo=False, one_side_shadow=True)
    save_image_jpg(bg1, out_dir / "scene_01_clean.jpg", quality=92)
    _write_voc_xml(out_dir / "scene_01_clean.xml", "scene_01_clean.jpg", 512, 512, [("veh_a", *b1), ("veh_b", *b2)])

    # Scene 2: target adjacent to a continuous dark background trench (must NOT trigger false 360-deg black halo!)
    bg2 = np.clip(
        np.full((512, 512, 3), (128, 132, 134), dtype=np.float32) + rng.normal(0, 6.0, (512, 512, 3)),
        0,
        255,
    ).astype(np.uint8)
    b3 = _draw_textured_target(bg2, 256, 256, 78, 58, rng, black_halo=False, one_side_shadow=True, bg_trench=True)
    save_image_jpg(bg2, out_dir / "scene_02_trench.jpg", quality=92)
    _write_voc_xml(out_dir / "scene_02_trench.xml", "scene_02_trench.jpg", 512, 512, [("veh_trench", *b3)])

    # Scene 3: target with glaring isolated 360-deg black cutout halo (MUST trigger 黑边/轮廓光晕 & FAIL!)
    bg3 = np.clip(
        np.full((512, 512, 3), (132, 136, 138), dtype=np.float32) + rng.normal(0, 5.0, (512, 512, 3)),
        0,
        255,
    ).astype(np.uint8)
    b4 = _draw_textured_target(bg3, 150, 170, 76, 56, rng, black_halo=False, one_side_shadow=True)
    b5 = _draw_textured_target(bg3, 350, 320, 84, 64, rng, black_halo=True, one_side_shadow=False)
    save_image_jpg(bg3, out_dir / "scene_03_halo.jpg", quality=92)
    _write_voc_xml(out_dir / "scene_03_halo.xml", "scene_03_halo.jpg", 512, 512, [("veh_ok", *b4), ("veh_fake_halo", *b5)])


def _build_synthetic_visible_and_ir_pair(vis_dir: Path, ir_dir: Path) -> Path:
    """Create paired synthetic visible RGB + physically plausible White-Hot IR images."""
    vis_dir.mkdir(parents=True, exist_ok=True)
    ir_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    first_vis = vis_dir / "sample_01.jpg"
    for i in range(1, 4):
        h, w = 256, 320
        vis = np.zeros((h, w, 3), dtype=np.uint8)
        # Bright blue sky at top, dark green vegetation middle, grey road bottom
        vis[:90, :] = (210, 175, 135)
        vis[90:170, :] = (55, 115, 65)
        vis[170:, :] = (115, 118, 122)
        cv2.rectangle(vis, (110 + i * 10, 178), (185 + i * 10, 224), (45, 55, 70), -1)  # Dark vehicle in visible
        vis = np.clip(vis.astype(np.float32) + rng.normal(0, 5.0, vis.shape), 0, 255).astype(np.uint8)

        # Physically plausible White-Hot IR: sky cold/dark, vegetation cool, vehicle engine hot/bright!
        ir_g = np.zeros((h, w), dtype=np.float32)
        ir_g[:90, :] = 38.0
        ir_g[90:170, :] = 78.0
        ir_g[170:, :] = 108.0
        cv2.rectangle(ir_g, (110 + i * 10, 178), (185 + i * 10, 224), 215.0, -1)
        ir_g = cv2.GaussianBlur(ir_g, (3, 3), 0.8) + rng.normal(0, 4.0, (h, w))
        ir_u8 = np.clip(ir_g, 0, 255).astype(np.uint8)
        ir_bgr = cv2.cvtColor(ir_u8, cv2.COLOR_GRAY2BGR)

        save_image_jpg(vis, vis_dir / f"sample_0{i}.jpg", quality=92)
        save_image_jpg(ir_bgr, ir_dir / f"sample_0{i}.jpg", quality=92)
    return first_vis


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    """Simulates a vLLM/ninfer OpenAI-compatible VLM endpoint (including 400 fallback on chat_template_kwargs)."""

    reject_template_once = True
    seen_calls = 0

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path.endswith("/v1/models"):
            body = json.dumps({"data": [{"id": "mock-vlm-7b"}, {"id": "mock-vlm-32b"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        _MockOpenAIHandler.seen_calls += 1

        if _MockOpenAIHandler.reject_template_once and "chat_template_kwargs" in payload:
            _MockOpenAIHandler.reject_template_once = False
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error": "Unsupported field chat_template_kwargs"}')
            return

        user_items = payload["messages"][-1]["content"]
        prompt_text = next((x["text"] for x in user_items if x.get("type") == "text"), "")
        img_count = sum(1 for x in user_items if x.get("type") == "image_url")
        assert img_count >= 1, "Expected at least 1 image in multimodal request"

        if "聚焦展示同一个待审合成装甲小目标" in prompt_text:
            if "目标 #2/" in prompt_text:
                result = {
                    "touching_pixels_desc": "目标直接压在蓝色波纹铁皮厂房屋顶上，边缘存在明显贴图感。",
                    "touches_building_or_roof": True,
                    "touches_tower_or_wall_or_island": False,
                    "underfoot_surface": "建筑屋顶/厂房顶",
                    "edge_visual_state": "略显锐利贴图感",
                    "scores": {
                        "placement_rationality": 15,
                        "lighting_shadow": 55,
                        "scale_perspective": 82,
                        "edge_blending": 48,
                        "target_integrity": 84,
                    },
                    "issue": "目标 #2 误放在蓝色厂房屋顶上，属于严重放置错误。",
                }
            else:
                result = {
                    "touching_pixels_desc": "目标完整停放在平整草地空地上，边缘融合自然。",
                    "touches_building_or_roof": False,
                    "touches_tower_or_wall_or_island": False,
                    "underfoot_surface": "正常空地/草地/泥地",
                    "edge_visual_state": "明显黑边/轮廓描边",  # Deliberately noisy VLM tag to verify CV refutation!
                    "scores": {
                        "placement_rationality": 90,
                        "lighting_shadow": 84,
                        "scale_perspective": 86,
                        "edge_blending": 82,
                        "target_integrity": 90,
                    },
                    "issue": "目标停放于平整草地空地，外观完整清晰。",
                }
        elif "天气编辑" in prompt_text:
            result = {
                "scores": {
                    "weather_fidelity": 86,
                    "physical_realism": 80,
                    "structure_preservation": 90,
                    "target_retention": 88,
                    "visual_cleanliness": 85,
                },
                "overall_score": 86,
                "verdict": "PASS",
                "defect_tags": [],
                "summary": "大雾氛围明显，远近景对比度衰减自然，道路与前景目标完整保持。",
            }
        else:
            result = {
                "scores": {
                    "thermal_physics": 88,
                    "no_optical_leak": 84,
                    "geometric_alignment": 85,
                    "sensor_realism": 87,
                    "target_discriminability": 82,
                },
                "overall_score": 86,
                "verdict": "PASS",
                "defect_tags": [],
                "summary": "热辐射分布自然，天空冷暗、热目标显著且与可见光严格配准。",
            }

        if _MockOpenAIHandler.seen_calls % 2 == 0:
            msg = {"content": "已完成分析。", "reasoning_content": f"思考完毕。\n{json.dumps(result, ensure_ascii=False)}"}
        else:
            msg = {"content": json.dumps(result, ensure_ascii=False)}

        body = json.dumps({"choices": [{"message": msg}]}, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


def _start_mock_vlm():
    httpd = socketserver.TCPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, f"http://127.0.0.1:{port}"


def main() -> None:
    httpd, endpoint = _start_mock_vlm()
    tmp = Path(tempfile.mkdtemp(prefix="iqe_e2e_"))
    try:
        # 1. Probe test
        pr = probe_endpoint(endpoint, "")
        assert pr["ok"] and "mock-vlm-7b" in pr["models"], f"Probe failed: {pr}"
        print("[PASS] VLM /v1/models probe")

        # 2. Small-target focused per-object VLM+CV + rooftop grounding veto + CV false-halo refutation
        sm_data = tmp / "sm_data"
        _build_synthetic_small_target_dataset(sm_data)
        sm_out = tmp / "run_sm"
        res_sm = run_evaluation(
            EvalConfig(
                scenario="small_target",
                input_dir=sm_data,
                out_dir=sm_out,
                use_vlm=True,
                endpoint=endpoint,
                model="mock-vlm-7b",
                max_images=1,
                workers=1,
            )
        )
        assert res_sm["summary"]["kpis"]["vlm_ok_count"] == 1
        assert (sm_out / "report.html").exists() and (sm_out / "results.csv").exists() and (sm_out / "objects.csv").exists()
        assert (sm_out / "visuals" / "scene_01_clean_obj1.jpg").exists(), "Expected per-object high-res crop"
        first_obj = res_sm["records"][0]["objects"][0]
        second_obj = res_sm["records"][0]["objects"][1]
        assert "黑边/轮廓光晕" not in first_obj["defect_tags"], f"Clean target #1 should not get false black-halo tag: {first_obj['defect_tags']}"
        assert first_obj["final_score"] >= 80.0 and first_obj["verdict"] == "PASS"
        assert second_obj["dim_scores"]["placement_rationality"] <= 20.0
        assert second_obj["final_score"] <= 32.0 and second_obj["verdict"] == "FAIL"
        assert second_obj.get("underfoot_surface") == "建筑屋顶/厂房顶"
        print("[PASS] Small-target focused per-object VLM+CV + rooftop grounding veto + CV false-halo refutation")

        # 3. Human-in-the-Loop score override + cascade recalc + reset test
        orig_img_score = res_sm["records"][0]["final_score"]
        ov_res = apply_human_override(
            sm_out,
            {
                "record_id": res_sm["records"][0]["id"],
                "obj_index": 2,
                "dim_scores": {
                    "placement_rationality": 90,
                    "lighting_shadow": 85,
                    "scale_perspective": 88,
                    "edge_blending": 86,
                    "target_integrity": 90,
                },
                "defect_tags": [],
                "underfoot_surface": "正常公路/道路/水泥坪",
                "reason": "人工核查：实际位于正常地面，恢复评分",
            },
        )
        assert ov_res["ok"] and ov_res["record"]["final_score"] > orig_img_score + 20.0
        assert ov_res["record"]["objects"][1]["verdict"] == "PASS" and ov_res["record"]["human_modified"] is True
        assert (sm_out / "human_overrides.json").exists() and (sm_out / "calibration_feedback.jsonl").exists()
        rst_res = apply_human_override(sm_out, {"record_id": res_sm["records"][0]["id"], "obj_index": 2, "reset": True})
        assert rst_res["ok"] and rst_res["record"]["final_score"] == orig_img_score and rst_res["record"]["human_modified"] is False
        print(f"[PASS] Human-in-the-loop override ({orig_img_score} -> {ov_res['record']['final_score']}) + reset OK")

        # 4. CV topological pruning test: background dark trench ignored, isolated 360-deg black halo caught!
        res_cv = run_evaluation(EvalConfig(scenario="small_target", input_dir=sm_data, out_dir=tmp / "run_cv", use_vlm=False, max_images=3, workers=1))
        by_fn = {r["filename"]: r for r in res_cv["records"]}
        assert by_fn["scene_01_clean.jpg"]["dim_scores"]["placement_rationality"] is None
        assert "黑边/轮廓光晕" not in by_fn["scene_02_trench.jpg"]["objects"][0]["defect_tags"], "Background trench should be topologically pruned"
        halo_obj = by_fn["scene_03_halo.jpg"]["objects"][1]
        assert "黑边/轮廓光晕" in halo_obj["defect_tags"] and halo_obj["verdict"] == "FAIL" and halo_obj["final_score"] <= 38.0
        assert by_fn["scene_01_clean.jpg"]["final_score"] > by_fn["scene_03_halo.jpg"]["final_score"] + 25.0
        print(
            f"[PASS] Topological CV pruning OK: clean={by_fn['scene_01_clean.jpg']['final_score']} "
            f"| trench={by_fn['scene_02_trench.jpg']['final_score']} >> fake_halo={by_fn['scene_03_halo.jpg']['final_score']}"
        )

        # 5. Weather edit paired test (synthetic depth-gradient fog)
        vis_dir, ir_dir = tmp / "vis_data", tmp / "ir_data"
        vis_sample = _build_synthetic_visible_and_ir_pair(vis_dir, ir_dir)
        img = cv2.imdecode(np.fromfile(str(vis_sample), dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        grad = np.linspace(0.55, 0.15, h, dtype=np.float32)[:, None, None]
        fogged = np.clip(img.astype(np.float32) * (1.0 - grad) + 215.0 * grad, 0, 255).astype(np.uint8)
        w_src, w_ed = tmp / "w_src", tmp / "w_ed"
        w_src.mkdir()
        w_ed.mkdir()
        save_image_jpg(img, w_src / "sample_01.jpg")
        save_image_jpg(fogged, w_ed / "sample_01.jpg")

        res_w = run_evaluation(
            EvalConfig(
                scenario="weather_edit",
                input_dir=w_ed,
                source_dir=w_src,
                out_dir=tmp / "run_weather",
                target_weather="大雾",
                use_vlm=True,
                endpoint=endpoint,
                model="mock-vlm-7b",
                max_images=1,
                workers=1,
            )
        )
        assert res_w["summary"]["kpis"]["vlm_ok_count"] == 1
        assert res_w["records"][0]["raw_metrics"]["dark_channel_shift"] > 10.0
        print("[PASS] Weather-edit paired VLM+CV eval + fog dark-channel shift")

        # 6. Infrared paired VLM+CV + Blurred Pseudo-Infrared Grayscale Trap test
        ir_out = tmp / "run_ir"
        res_ir = run_evaluation(
            EvalConfig(
                scenario="infrared",
                input_dir=ir_dir,
                source_dir=vis_dir,
                ref_dir=ir_dir,
                out_dir=ir_out,
                use_vlm=True,
                endpoint=endpoint,
                model="mock-vlm-7b",
                max_images=2,
                workers=1,
            )
        )
        assert res_ir["summary"]["kpis"]["vlm_ok_count"] == 2
        assert (ir_out / "visuals" / "_ref_ir_strip.jpg").exists()

        fake_ir_path = tmp / "fake_ir.jpg"
        gray_fake = cv2.GaussianBlur(cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), (5, 5), 1.2)
        save_image_jpg(gray_fake, fake_ir_path)
        ref_prof = build_infrared_ref_profile(ir_dir, max_samples=10)
        fake_res = evaluate_infrared_cv(fake_ir_path, tmp / "fake_vis", ref_prof, visible_path=vis_sample)
        assert "伪红外灰度滤镜" in fake_res["defect_flags"], f"Expected pseudo-IR flag, got {fake_res['defect_flags']}"
        print("[PASS] Infrared paired VLM+CV + blurred pseudo-infrared grayscale trap intercepted")

        # 7. FastAPI endpoints test
        client = TestClient(app)
        assert client.get("/api/health").json()["ok"] is True
        assert "small_target" in client.get("/api/presets").json()["scenarios"]
        assert client.get("/api/runs").status_code == 200
        print("[PASS] FastAPI server endpoints OK")

        print("\nALL SELF-CONTAINED E2E TESTS PASSED!")
    finally:
        httpd.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
