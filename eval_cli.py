#!/usr/bin/env python
"""CLI entry point for automated multimodal image generation quality evaluation.

Examples:
  # 1. Probe an OpenAI-compatible VLM endpoint
  python eval_cli.py probe --endpoint http://127.0.0.1:18080

  # 2. Evaluate small-target dataset (VLM + CV hybrid)
  python eval_cli.py run --scenario small_target \\
    --input-dir ./data/small_target \\
    --max-images 20 --endpoint http://127.0.0.1:18080 --model local --think

  # 3. Evaluate infrared dataset (offline CV mode without VLM)
  python eval_cli.py run --scenario infrared \\
    --input-dir ./data/infrared \\
    --source-dir ./data/visible \\
    --ref-dir ./data/infrared \\
    --max-images 20 --no-vlm
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from evaluator import EvalConfig, run_evaluation
from vlm_client import DEFAULT_API_KEY, DEFAULT_ENDPOINT, DEFAULT_MODEL, probe_endpoint


def main() -> int:
    parser = argparse.ArgumentParser(description="多模态图像生成质量自动化评测 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="探测 OpenAI 兼容多模态模型端点")
    p_probe.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    p_probe.add_argument("--api-key", default=DEFAULT_API_KEY)

    p_run = sub.add_parser("run", help="运行批量自动化评测并生成 report.html 展示页")
    p_run.add_argument("--scenario", required=True, choices=["small_target", "weather_edit", "infrared"])
    p_run.add_argument("--input-dir", required=True, type=Path, help="待评测生成图目录")
    p_run.add_argument("--source-dir", type=Path, default=None, help="可选：编辑前原图 / 配对可见光图 / 去目标底图目录")
    p_run.add_argument("--ref-dir", type=Path, default=None, help="可选：真实参考域目录（如真实红外集 infrared_new）")
    p_run.add_argument("--xml-dir", type=Path, default=None, help="可选：独立 VOC XML 标注目录（默认自动同目录匹配）")
    p_run.add_argument("--out-dir", type=Path, default=None, help="输出目录（默认 runs/<timestamp>_<scenario>）")
    p_run.add_argument("--title", default="", help="展示报告标题")
    p_run.add_argument("--target-weather", default="大雾", help="天气编辑目标天气描述")
    p_run.add_argument("--polarity", default="白热 (White-Hot)", help="红外成像极性")
    p_run.add_argument("--no-vlm", action="store_true", help="仅运行本地客观 CV/物理指标，不调用多模态模型")
    p_run.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    p_run.add_argument("--model", default=DEFAULT_MODEL)
    p_run.add_argument("--api-key", default=DEFAULT_API_KEY)
    p_run.add_argument("--think", action="store_true", help="开启思考链（默认关闭以提速）")
    p_run.add_argument("--timeout", type=int, default=180)
    p_run.add_argument("--vlm-weight", type=float, default=0.65)
    p_run.add_argument("--max-images", type=int, default=30, help="最多抽样评测张数（0=全量）")
    p_run.add_argument("--stride", type=int, default=1, help="等间隔抽样步长")
    p_run.add_argument("--workers", type=int, default=2, help="并发线程数")
    p_run.add_argument("--pass-threshold", type=float, default=80.0)
    p_run.add_argument("--warn-threshold", type=float, default=65.0)

    args = parser.parse_args()

    if args.cmd == "probe":
        res = probe_endpoint(args.endpoint, args.api_key)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    base_runs = Path(__file__).resolve().parent / "runs"
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or (base_runs / f"{stamp}_{args.scenario}")

    cfg = EvalConfig(
        scenario=args.scenario,
        input_dir=args.input_dir,
        out_dir=out_dir,
        source_dir=args.source_dir,
        ref_dir=args.ref_dir,
        xml_dir=args.xml_dir,
        target_weather=args.target_weather,
        polarity=args.polarity,
        use_vlm=not args.no_vlm,
        endpoint=args.endpoint,
        model=args.model,
        api_key=args.api_key,
        think=args.think,
        timeout=args.timeout,
        vlm_weight=args.vlm_weight,
        max_images=args.max_images,
        sample_stride=args.stride,
        workers=args.workers,
        pass_threshold=args.pass_threshold,
        warn_threshold=args.warn_threshold,
        run_title=args.title,
    )

    def _printer(ev: dict) -> None:
        k = ev.get("event")
        if k == "started":
            print(f"[START] scenario={ev['scenario']} total={ev['total']} use_vlm={ev['use_vlm']} source={ev['source_dir'] or '-'}")
        elif k == "item":
            print(
                f"  [{ev['done']:>3}/{ev['total']:<3}] {ev['filename']:<28} "
                f"score={ev['final_score']:>5.1f}  verdict={ev['verdict']:<4}  vlm={ev['vlm_status']}"
            )
        elif k == "done":
            kpis = ev["kpis"]
            print(
                f"[DONE] mean={kpis['mean_score']} pass_rate={kpis['pass_rate']}% "
                f"(PASS={kpis['pass_count']} WARN={kpis['warn_count']} FAIL={kpis['fail_count']}) "
                f"elapsed={kpis['elapsed_sec']}s"
            )
            print(f"[REPORT] {ev['report_path']}")

    run_evaluation(cfg, on_progress=_printer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
