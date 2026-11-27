# Image Quality Eval (`image-quality-eval`)

面向 **小目标合成生成**、**天气编辑**、**可见光转红外（RGB→TIR）** 三大专业视觉生成场景的 **MLLM-as-a-Judge + 客观 CV / 物理指标 + 人工介入纠偏（HITL）** 一体化自动化评测平台。

- **双核交叉校验**：将多模态大模型的语义理解（场景放置常识、光影方向、天气物理规律、热辐射逻辑）与像素级 CV 物理检测（12 扇区环绕黑边、外边界连通域拓扑裁剪、跨模态边缘配准、伪红外灰度滤镜拦截）深度融合，杜绝单模态漏判与幻觉误杀。
- **零外网依赖单文件展示报告**：每次评测自动生成离线可双击打开的 `report.html`（内置 SVG 五维雷达图、得分分布直方图、缺陷帕累托、原图/生成图滑动对比、全宽总览 + 逐目标高清局部放大与全屏灯箱）。
- **人工介入修正闭环（Human-in-the-Loop）**：支持直接在报告页针对单个目标或整图一键纠偏、微调五维滑块、增删误判标签并实时重算全盘 KPI/图表，在线模式下自动同步落盘更新 `summary.json`、`results.jsonl`、`results.csv`、`objects.csv`、`report.html`、红黄绿框标注图及反馈日志 `calibration_feedback.jsonl`（随时支持一键恢复自动原分）。

---

## 效果展示

### 1. 批次总览看板（KPI · 五维雷达图 · 判定分布 · 缺陷排行）

![评测总览看板](docs/screenshots/dashboard_overview.png)

### 2. 样本精细核查（全宽总览 + 逐目标高清放大 + 人工介入修正面板）

![逐目标放大与人工纠偏](docs/screenshots/detail_hitl_override.png)

---

## 核心评测体系

| 场景 | 五大核心评分维度 | 多模态 VLM 视觉输入 | 客观 CV / 物理核心能力 |
| :--- | :--- | :--- | :--- |
| **小目标生成** (`small_target`) | 场景放置合理性 / 光照阴影一致性 / 尺度视角匹配度 / 边缘融合自然度 / 目标外观完整度 | **逐目标双图聚焦**：图 1 仅高亮当前目标的宏观底图 + 图 2 外扩留白角标的高清上下文放大图（先输出底面事实枚举再评分） | 12 扇区环绕黑边指数 + **外边界连通域拓扑裁剪**（自动过滤背景水泥沟槽/道路白线，精准拦截孤立 360° 抠图黑边与锯齿毛刺）、曝光色温差、清晰度断层、同图尺度一致性、木桶效应逐目标聚合 |
| **天气编辑** (`weather_edit`) | 天气语义到位度 / 天气物理合理性 / 场景结构保真度 / 前景目标保活度 / 画面纯净无伪影 | 图 1 编辑前原图 + 图 2 天气编辑图 | 跨图边缘保持率、全局 SSIM、标注框内前景保活度、亮度/饱和度偏移、暗通道偏移与上下景深雾差（拦截均匀糊白膜滤镜） |
| **红外转化** (`infrared`) | 热辐射物理规律 / 无光学伪影泄漏 / 跨模态几何配准 / 红外成像质感 / 目标热显著性 | 图 1 原可见光 + 图 2 生成红外 + 图 3 真实红外参考样例拼图 | 色彩残留检测、STD/SF/AG/信息熵、真实红外域直方图 Wasserstein 距离、跨模态边缘对齐、NMI、**高相关伪红外灰度滤镜拦截**、目标 SCR/TBR |

---

## 快速开始

### 1. 安装依赖

要求 Python 3.10+：

```bash
pip install -r requirements.txt
```

### 2. 启动 Web 控制台 + 报告展示台

```bash
python eval_web_server.py --host 0.0.0.0 --port 8780
```

Windows 也可直接双击 `start.bat`，随后在浏览器访问：`http://127.0.0.1:8780`

> 支持任意 **OpenAI 兼容多模态模型端点**（vLLM / ninfer / Ollama / llama-server / 云端 VLM API），可通过环境变量预设默认连接：
>
> ```bash
> export IQE_VLM_ENDPOINT="http://127.0.0.1:18080"
> export IQE_VLM_MODEL="local"
> export IQE_VLM_API_KEY=""
> ```
>
> 未部署 VLM 时，取消勾选“启用多模态 VLM”或 CLI 追加 `--no-vlm` 即可运行本地客观 CV/物理体检（纯语义维诚实标为“待 VLM 复核”，绝不伪造常数分）。

### 3. CLI 命令行批量评测

```bash
# 探测 OpenAI 兼容多模态模型端点
python eval_cli.py probe --endpoint http://127.0.0.1:18080

# 1) 小目标合成评测（逐目标 VLM 聚焦 + CV 拓扑双核）
python eval_cli.py run --scenario small_target \
  --input-dir ./data/small_target \
  --endpoint http://127.0.0.1:18080 --model local --think \
  --max-images 20 --workers 1

# 2) 天气编辑评测（原图 + 编辑图配对）
python eval_cli.py run --scenario weather_edit \
  --input-dir ./data/weather_fog \
  --source-dir ./data/weather_src \
  --target-weather "大雾" --max-images 20

# 3) 可见光转红外评测（配对可见光 + 真实红外基线域）
python eval_cli.py run --scenario infrared \
  --input-dir ./data/infrared_gen \
  --source-dir ./data/visible \
  --ref-dir ./data/infrared_real \
  --max-images 20
```

---

## 人工介入修正分数（HITL）说明

当面对复杂遮挡或极端背景导致的偶发自动误判时，可直接在 `report.html` 中完成人工纠偏：

1. 打开样本详情弹窗，点击单个目标右上角的 **`✎ 人工修正`**（或顶部 **`✎ 修正整图分数`**）。
2. 使用内置一键纠偏按钮（如 **`✓ 并非黑边/毛刺误判`**、**`✓ 并未压顶/未碰铁塔`**）或手动拖动五维滑块、增删缺陷标签、切换底面类型并填写修正依据。
3. 点击 **`💾 保存修正并重算全盘`**：
   - **Web 服务模式**：调用 `POST /api/runs/{run_id}/overrides`，级联重算单目标 → 整图 → 全批次 KPI/雷达图/直方图，重绘红黄绿标注框，并永久同步更新 `summary.json`、`results.jsonl`、`results.csv`、`objects.csv`、`report.html`，同时记录 `human_overrides.json` 与 `calibration_feedback.jsonl`（可用于后续模型/规则校准）。
   - **离线双击模式**：本地 `localStorage` 实时重算全盘看板，并支持一键导出含人工修正列的 CSV。
   - **无损回滚**：原始自动评分完整保存在 `auto_snapshot` 中，随时可点击 **`↺ 恢复自动原分`**。

---

## 项目结构

```text
image-quality-eval/
├── cv_metrics.py        # 三场景客观 CV / 物理指标、拓扑黑边/毛刺裁剪、聚焦双图与高清局部图渲染
├── vlm_client.py        # OpenAI 兼容多模态裁判客户端（兼容 thinking / reasoning_content JSON 提取）
├── vlm_prompts.py       # 三场景五维 Rubric、逐目标事实先验 Prompt 与分维度权责配置
├── evaluator.py         # VLM+CV 双向交叉校验编排器、木桶聚合、人工修正级联重算与产物持久化
├── report_builder.py    # 零 CDN 单文件交互式 HTML 报告生成器（含人工修正面板与全屏灯箱）
├── eval_web_server.py   # FastAPI 控制台、任务队列、静态报告托管与 /api/runs/{id}/overrides API
├── eval_cli.py          # 命令行批量评测与端点探测入口
├── web/                 # Web 控制台前端（index.html / app.js / styles.css）
├── tests/test_e2e.py    # 零外部依赖的自包含端到端自动化回归测试
├── docs/screenshots/    # README 脱敏展示示意图
├── requirements.txt
└── start.bat
```

## 运行自包含 E2E 测试

无需外部数据集或在线 VLM 即可一键验证全部核心模块（内置 Mock OpenAI VLM 服务与合成测试样例）：

```bash
python tests/test_e2e.py
```

## License

[MIT](LICENSE)
