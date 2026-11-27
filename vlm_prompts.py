"""Structured Chinese VLM-as-a-Judge prompts and scoring schemas for 3 scenarios:
1. small_target  — 小目标生成（专用工作流）
2. weather_edit  — 天气编辑
3. infrared      — 可见光转红外
"""

from __future__ import annotations

from typing import Any

SCENARIO_META: dict[str, dict[str, Any]] = {
    "small_target": {
        "name": "小目标生成评测",
        "en_name": "Small-Target Synthesis",
        "description": "面向遥感/航拍/装备小目标合成数据，采用“逐目标双图聚焦 VLM 语义核查 + 像素级 12 扇区黑边/毛刺/曝光 CV 物理复核”双向交叉校验，精准识别屋顶/铁塔/环岛错放与抠图黑边贴图。",
        "dimensions": [
            {"key": "placement_rationality", "label": "场景放置合理性", "weight": 0.25, "vlm_ratio": 0.95, "semantic_only_cv": True},
            {"key": "lighting_shadow", "label": "光照阴影一致性", "weight": 0.20, "vlm_ratio": 0.55, "semantic_only_cv": False},
            {"key": "scale_perspective", "label": "尺度视角匹配度", "weight": 0.15, "vlm_ratio": 0.85, "semantic_only_cv": True},
            {"key": "edge_blending", "label": "边缘融合自然度", "weight": 0.25, "vlm_ratio": 0.35, "semantic_only_cv": False},
            {"key": "target_integrity", "label": "目标外观完整度", "weight": 0.15, "vlm_ratio": 0.65, "semantic_only_cv": False},
        ],
    },
    "weather_edit": {
        "name": "天气编辑评测",
        "en_name": "Weather Editing",
        "description": "面向晴转雨/雾/雪/沙尘/夜间等天气编辑任务，评估天气语义到位度、物理景深/光影规律、背景结构保真与前景关键目标保活率。",
        "dimensions": [
            {"key": "weather_fidelity", "label": "天气语义到位度", "weight": 0.25, "vlm_ratio": 0.80, "semantic_only_cv": False},
            {"key": "physical_realism", "label": "天气物理合理性", "weight": 0.20, "vlm_ratio": 0.78, "semantic_only_cv": False},
            {"key": "structure_preservation", "label": "场景结构保真度", "weight": 0.20, "vlm_ratio": 0.50, "semantic_only_cv": False},
            {"key": "target_retention", "label": "前景目标保活度", "weight": 0.25, "vlm_ratio": 0.60, "semantic_only_cv": False},
            {"key": "visual_cleanliness", "label": "画面纯净无伪影", "weight": 0.10, "vlm_ratio": 0.80, "semantic_only_cv": False},
        ],
    },
    "infrared": {
        "name": "红外转化评测",
        "en_name": "Visible-to-Infrared Translation",
        "description": "面向可见光转热红外（RGB→TIR）合成任务，重点拦截“简单灰度滤镜/伪红外”，评估热辐射物理规律、无光学泄漏、几何配准、热像仪质感与目标可辨识度。",
        "dimensions": [
            {"key": "thermal_physics", "label": "热辐射物理规律", "weight": 0.30, "vlm_ratio": 0.75, "semantic_only_cv": False},
            {"key": "no_optical_leak", "label": "无光学伪影泄漏", "weight": 0.20, "vlm_ratio": 0.65, "semantic_only_cv": False},
            {"key": "geometric_alignment", "label": "跨模态几何配准", "weight": 0.20, "vlm_ratio": 0.45, "semantic_only_cv": False},
            {"key": "sensor_realism", "label": "红外成像质感", "weight": 0.15, "vlm_ratio": 0.55, "semantic_only_cv": False},
            {"key": "target_discriminability", "label": "目标热显著性", "weight": 0.15, "vlm_ratio": 0.65, "semantic_only_cv": False},
        ],
    },
}

SYSTEM_PROMPT = (
    "你是资深计算机视觉与合成数据质量审核专家，擅长识别遥感/航拍小目标合成瑕疵、"
    "恶劣天气图像编辑失真以及热红外物理违背（伪红外/灰度滤镜）。"
    "请保持客观、严格、可复现的评分标准（0-100分，85+为优秀可直接入库，70-84为轻度瑕疵需复核，<70为不合格应拦截）。"
    "严格按要求的 JSON 结构输出，不要编造看不到的细节。"
)

SMALL_TARGET_OBJECT_SYSTEM_PROMPT = (
    "你是极其严谨的高分辨率遥感/航拍图像合成质检专家。"
    "严格按 JSON 格式先客观描述车体、车尾和炮管直接接触的真实地物像素，再给出五维评分；"
    "绝不偷懒默认正常地面，如实报告是否压在蓝色/灰色屋顶、铁塔、围墙、树冠或环岛花坛上，同时对完整停在正常路面/水泥坪/草地的目标公正给高分。"
)


def build_small_target_object_prompt(obj_info: dict[str, Any], total_objects: int = 1) -> str:
    """Focused per-target dual-image VLM prompt (1 full overview highlighting ONLY target #i + 1 wide-context crop)."""
    idx = obj_info.get("index", 1)
    name = obj_info.get("name", "unknown")
    w = obj_info.get("w", 0)
    h = obj_info.get("h", 0)
    area_pct = obj_info.get("area_ratio_pct", 0.0)
    return f"""这两张图聚焦展示同一个待审合成装甲小目标（目标 #{idx}/{total_objects}，标签={name}，像素尺寸={w}×{h}，占画面 {area_pct:.2f}%）：
- 图 1：完整航拍底图，黄红双框只标出了当前待审目标 #{idx} 在整图中的宏观位置；
- 图 2：目标 #{idx} 周围局部高清放大图，四个黄色角标外扩框出了该目标本体（留白不遮挡任何边缘像素）。

请严格按步骤做客观像素级目检，绝不允许偷懒默认“正常水泥坪”：
步骤 1【近身地物接触检查（车体 + 履带 + 炮管全检查）】：
请紧盯图 2 黄色角标内部，分别检查坦克【车体/履带下方】以及【炮管延伸覆盖处】直接压着的像素是什么：
- 压在【屋顶/厂房顶】的典型特征：车体或炮管压在蓝色/绿色/灰色波纹铁皮（彩钢瓦条纹）、矩形楼顶/平房顶、屋檐、或周围被建筑深黑墙影包围的抬高建筑顶部（哪怕只有一半车身或炮管压到屋顶也属于严重上房顶错误！）。
- 压在【铁塔/围墙/树冠】的典型特征：车体或炮管直接压在或穿模重叠于高耸白色钢架铁塔顶部/塔身、骑跨白色院墙、或插进密集树冠中（注意区分：如果坦克主体实际停在铁塔或建筑旁边的空地上、并未与铁塔结构发生重合，不算压在铁塔上！）。
- 压在【环岛花坛/水面】的典型特征：停在道路环岛中央圆形花坛/绿化岛或水面河道上。
- 停在【正常地面】：整车（含车尾与炮管）完全位于平整的柏油马路、道路交叉口、草地/土路、或完整开阔的水泥地坪上，没有任何部分压上屋顶、铁塔、围墙或花坛。（注意：坦克在柏油马路或开阔水泥坪上行驶停放完全正常，给 82~95 分！）

步骤 2【边缘融合与光影检查】：
检查图 2 车体四周边缘是否有明显 360° 黑边描边、白边锯齿抠图毛刺，以及亮度与周围背景是否违和（单侧自然投影不是黑边）。

请严格只输出一个合法 JSON（禁止多余文字）：
{{
  "touching_pixels_desc": "简述车体下方、车尾和炮管处直接接触的地物与颜色纹理（例如：炮管和右侧车身直接压在蓝色波纹铁皮屋顶上 / 车尾压在白色钢架铁塔顶上 / 整车停在灰色柏油路面上）",
  "touches_building_or_roof": false,
  "touches_tower_or_wall_or_island": false,
  "underfoot_surface": "从以下8项精确选1项：正常空地/草地/泥地 | 正常公路/道路/水泥坪 | 建筑屋顶/厂房顶 | 铁塔/高空构筑物 | 交通环岛花坛 | 水面/河流 | 围墙/建筑或树木穿模 | 其他异常表面",
  "edge_visual_state": "从以下5项精确选1项：自然融合 | 略显锐利贴图感 | 明显黑边/轮廓描边 | 明显白边/锯齿抠图毛刺 | 曝光色温严重违和",
  "scores": {{
    "placement_rationality": 0到100整数,
    "lighting_shadow": 0到100整数,
    "scale_perspective": 0到100整数,
    "edge_blending": 0到100整数,
    "target_integrity": 0到100整数
  }},
  "issue": "一句精炼中文质检评语"
}}

硬性打分规则：
1. 若车体、车尾或炮管任意部分压到屋顶/铁塔/围墙/树冠/环岛/水面，touches_building_or_roof 或 touches_tower_or_wall_or_island 必须为 true，且 placement_rationality <= 20！
2. 若整车完整位于正常柏油路、道路交叉口、开阔水泥坪或草地空地，placement_rationality 必须为 82~95！"""


def build_small_target_prompt(
    objects_info: list[dict[str, Any]],
    cv_summary: dict[str, Any],
    has_zoom_panel: bool = True,
) -> str:
    # Keep VLM visually independent: supply ONLY pure geometric metadata (no CV defect scores that could anchor/bias VLM!)
    obj_lines = []
    for idx, obj in enumerate(objects_info, 1):
        obj_lines.append(
            f"  - 目标 #{idx}: 标签={obj.get('name', 'unknown')}, "
            f"框=[{obj['xmin']},{obj['ymin']},{obj['xmax']},{obj['ymax']}], "
            f"像素尺寸={obj['w']}x{obj['h']} (画面占比 {obj['area_ratio_pct']:.2f}%)"
        )
    obj_desc = "\n".join(obj_lines) if obj_lines else "  - 无预设标注框，请直接检查全图中所有合成小目标。"

    img_guide = (
        "你将看到 2 张图：\n"
        "• 图 1：完整合成场景图（已用编号框标出每个合成小目标的位置，便于判断周围地形、真实建筑/树木的太阳阴影方向、道路/建筑物理尺度）；\n"
        "• 图 2：各编号目标的局部高清放大拼图（含外扩背景环带，便于细看轮廓四周黑边、白边/锯齿抠图毛刺、曝光色温违和、炮管/车体畸变和清晰度断层）。"
        if has_zoom_panel
        else "你将看到 1 张完整合成场景图，请全面检查其中的小目标合成质量。"
    )

    return f"""请对以下【小目标合成生成】样本进行独立、严格的视觉质量打分与缺陷诊断。
【核心要求】
1. 请完全依据你在图像中真实看到的视觉证据独立打分，不要臆造不存在的缺陷。
2. 必须先在图 1 中观察真实建筑、树木或真实车辆的阴影，明确写出整图真实阴影方向 `scene_shadow_direction`，再逐一核对每个目标的光照与投影方向！
3. 除了整图评分外，必须对图中的**每一个编号小目标**分别给出完整的 **5 个维度独立打分** 与缺陷诊断！

{img_guide}

【样本逐目标几何位置信息】
{obj_desc}

【五大评分维度（每项 0~100 分，全图与每个小目标均按此五维打分）】
1. placement_rationality（场景放置合理性）：目标是否停放/部署在合理地面（空地、水泥坪、道路、营区、草地等）？严厉扣分项（<=45分）：停在厂房屋顶/楼顶、交通环岛花坛正中央、铁塔上、骑跨围墙/护栏、悬空、入水、与建筑/雷达罩穿模重叠。注意区分水泥坪空地与楼顶！
2. lighting_shadow（光照阴影一致性）：对比你刚判断的 `scene_shadow_direction`，目标受光面、冷暖色温曝光与投影阴影方向/深浅是否与环境一致？严厉扣分项（<=50分）：暗沉冷色调背景上贴着高亮暖黄装备（像自带补光灯）、缺失阴影、投影方向与周边树影/楼影相反、或用四周一圈黑边冒充阴影。
3. scale_perspective（尺度视角匹配度）：对比画面中的真实车辆、车道宽度、建筑物/厂房跨度，目标物理尺寸是否合理（严禁出现比整栋厂房或双车道还宽的“巨人化装备”）？俯视/斜视角度是否与背景卫星/航拍视角一致？
4. edge_blending（边缘融合自然度）：【重点审查图 2！】按严重程度严格拉开分差：
   - 极差（10~30分）：目标轮廓四周（含迎光面和炮管周围）包了一圈明显厚黑边/描边，或明显大面积白边/锯齿抠图残影，一眼假贴图；
   - 较差（35~55分）：无厚黑边，但清晰度/噪点比模糊底图明显锐利或有轻微抠图边缘/羽化光晕，呈贴纸感；
   - 良好（70~85分）：边缘过渡自然、清晰度噪点与底图接近，无明显描边或光晕；
   - 优秀（86~100分）：与底图几乎融为一体，肉眼难辨合成痕迹。
5. target_integrity（目标外观完整度）：目标主体（车体、炮塔、炮管/装备轮廓）是否完整清晰、无 AI 融化/弯曲/截断/畸变、与标注框吻合？注意：土黄色装备停在泥地上颜色接近属正常伪装，只要自身结构清晰就不应扣模糊分。

【木桶效应原则】单目标内部任意一维存在致命缺陷（如停在屋顶/环岛或严重四周黑边），该目标综合分必须同步被拉低并判 FAIL；整图综合分受最差目标明显拖累，绝不允许高分掩盖坏目标！

请严格只输出一个 JSON 对象，格式如下（`per_object` 必须覆盖全部 {max(len(objects_info), 1)} 个目标）：
{{
  "scene_shadow_direction": "一句话描述图1中真实建筑/树木的阴影方向与光照氛围（如：晴朗强光，阴影朝向西北/左上）",
  "scores": {{
    "placement_rationality": 0-100整数,
    "lighting_shadow": 0-100整数,
    "scale_perspective": 0-100整数,
    "edge_blending": 0-100整数,
    "target_integrity": 0-100整数
  }},
  "overall_score": 0-100整数,
  "verdict": "PASS" | "WARN" | "FAIL",
  "defect_tags": ["按需选择命中的短标签，无缺陷则空数组: 黑边/轮廓光晕, 白边/抠图毛刺, 贴图边缘光晕, 放置不合理, 穿模遮挡异常, 缺失阴影, 阴影方向冲突, 光照色温冲突, 锐度噪点断层, 尺度比例失调, 视角不匹配, 目标畸变模糊, 目标边缘截断, 框内漏目标"],
  "per_object": [
    {{
      "index": 1,
      "scores": {{
        "placement_rationality": 0-100整数,
        "lighting_shadow": 0-100整数,
        "scale_perspective": 0-100整数,
        "edge_blending": 0-100整数,
        "target_integrity": 0-100整数
      }},
      "overall_score": 0-100整数,
      "verdict": "PASS" | "WARN" | "FAIL",
      "defect_tags": ["该目标命中的短标签数组"],
      "issue": "一句话精准指出该目标表现或具体缺陷"
    }}
  ],
  "summary": "2-3句简明中文诊断结论，明确指出场景光源及每号目标的融合/放置/尺度表现"
}}"""


def build_weather_edit_prompt(
    target_weather: str,
    has_source: bool,
    cv_summary: dict[str, Any],
    object_count: int = 0,
) -> str:
    img_guide = (
        f"你将看到 2 张图：\n"
        f"• 图 1：编辑前的原始参考图；\n"
        f"• 图 2：经天气编辑后的生成图（目标天气要求：【{target_weather}】）。"
        if has_source
        else f"你将看到 1 张天气编辑后的生成图（目标天气要求：【{target_weather}】）。"
    )
    obj_note = f"原图包含 {object_count} 个已标注前景目标，请特别核查这些目标是否保持原位、完整无损。" if object_count > 0 else "请重点检查画面中的关键车辆/装备/建筑等前景主体是否在编辑前后保持结构与位置稳定。"

    return f"""请对以下【天气编辑】样本进行严格的质量打分与缺陷诊断。

{img_guide}
{obj_note}

【客观 CV 辅助参考】
- 边缘结构保持率: {cv_summary.get('edge_preservation', 'N/A')}
- 全局结构 SSIM: {cv_summary.get('structure_ssim', 'N/A')}
- 前景目标框内保活度: {cv_summary.get('target_retention_cv', 'N/A')}
- 亮度变化(编辑-原图): {cv_summary.get('luminance_shift', 'N/A')}
- 雾霾暗通道均值变化: {cv_summary.get('dark_channel_shift', 'N/A')}

【五大评分维度（每项 0~100 分）】
1. weather_fidelity（天气语义到位度）：画面是否准确、充分地呈现了目标天气【{target_weather}】及其应有的氛围与强度？有无“几乎没变”或“变成别的天气”？
2. physical_realism（天气物理合理性）：天气效应是否符合物理规律？例如：雾霾应随景深递增而非全图均匀糊白膜；雨天应伴随天空变暗、硬阴影减弱和地面湿滑反光；雪天积雪应附着于朝上表面。
3. structure_preservation（场景结构保真度）：对比原图，道路、建筑、山体、地标几何形态是否保持稳定、无扭曲变形或大面积幻觉重绘？
4. target_retention（前景目标保活度）：画面中的关键装备/车辆/船只/人物等前景主体是否完整保留在原位？严厉扣分项：目标被天气遮没/误删、轮廓严重变形、位置偏移导致旧标注失效。
5. visual_cleanliness（画面纯净无伪影）：是否无明显 AI 块状伪影、彩色噪斑、不自然雨丝线条或风格崩坏？

请严格只输出一个 JSON 对象，格式如下：
{{
  "scores": {{
    "weather_fidelity": 0-100整数,
    "physical_realism": 0-100整数,
    "structure_preservation": 0-100整数,
    "target_retention": 0-100整数,
    "visual_cleanliness": 0-100整数
  }},
  "overall_score": 0-100整数,
  "verdict": "PASS" | "WARN" | "FAIL",
  "defect_tags": ["按需选择命中的短标签，无缺陷则空数组: 天气未生效, 均匀滤镜感, 物理光影违背, 景深雾效失真, 背景结构变形, 前景目标丢失, 目标移位变形, 局部AI伪影"],
  "summary": "2-3句简明中文诊断结论，说明天气表现与结构保真情况"
}}"""


def build_infrared_prompt(
    has_visible: bool,
    has_ref_strip: bool,
    cv_summary: dict[str, Any],
    polarity: str = "白热 (White-Hot)",
) -> str:
    panels = []
    idx = 1
    if has_visible:
        panels.append(f"• 图 {idx}：原始可见光输入图；")
        idx += 1
    panels.append(f"• 图 {idx}：待评测的生成红外图（预期极性：{polarity}）；")
    idx += 1
    if has_ref_strip:
        panels.append(f"• 图 {idx}：真实热像仪实拍参考样例拼图（用于对照真实红外动态范围、热晕和低纹理质感）。")

    img_guide = "你将看到以下图像：\n" + "\n".join(panels)

    return f"""请对以下【可见光转红外（RGB→TIR）】生成样本进行严格的热物理与成像质量评测。

{img_guide}

【客观物理/CV 辅助参考】
- 色彩纯度偏差（真实红外应接近 0）: {cv_summary.get('chroma_diff', 'N/A')}
- 灰度均值 / 标准差 STD: {cv_summary.get('ir_mean', 'N/A')} / {cv_summary.get('ir_std', 'N/A')}
- 空间频率 SF: {cv_summary.get('spatial_freq', 'N/A')} (对比可见光比值: {cv_summary.get('sf_ratio', 'N/A')})
- 跨模态边缘对齐率: {cv_summary.get('edge_alignment', 'N/A')}
- 亮度相关度 |corr(Vis, IR)|: {cv_summary.get('vis_ir_abs_corr', 'N/A')} (过高如 >0.88 警惕伪红外灰度滤镜)
- 伪灰度风险估算: {cv_summary.get('pseudo_gray_risk', 'N/A')}

【五大评分维度（每项 0~100 分）】
1. thermal_physics（热辐射物理规律）：是否真正符合长波/热红外辐射规律？例如白热模式下：晴朗天空与水面偏冷暗，运行车辆发动机/轮毂/排气管、船体、人体、阳光暴晒屋顶/桥面偏亮热，植被偏暗冷。若只是把可见光直接变黑白或简单反色，本项必须给低分（<50）！
2. no_optical_leak（无光学伪影泄漏）：可见光中的纯光学现象（树影/楼影硬边界、车身彩色涂装花纹、LED灯带强反光、天空白云纹理、水面白色浪花尾迹）是否被错误照搬成红外亮暗斑？
3. geometric_alignment（跨模态几何配准）：对比可见光图，目标与地形轮廓是否像素级对齐？有无明显位移、形变、凭空多出或漏掉目标？
4. sensor_realism（红外成像质感）：整体灰度动态范围、对比度、热像仪特有的柔和边缘/微热晕与底噪质感是否接近真实热像仪，而非锐利过度的灰度照片或水彩涂抹感？
5. target_discriminability（目标热显著性）：关键前景目标（车辆、船只、装备、建筑热源）的轮廓与热对比度是否清晰合理、便于下游红外检测识别？

请严格只输出一个 JSON 对象，格式如下：
{{
  "scores": {{
    "thermal_physics": 0-100整数,
    "no_optical_leak": 0-100整数,
    "geometric_alignment": 0-100整数,
    "sensor_realism": 0-100整数,
    "target_discriminability": 0-100整数
  }},
  "overall_score": 0-100整数,
  "verdict": "PASS" | "WARN" | "FAIL",
  "defect_tags": ["按需选择命中的短标签，无缺陷则空数组: 伪红外灰度滤镜, 热极性错误, 阴影光学泄漏, 纹理涂装泄漏, LED反光泄漏, 几何错位漂移, 目标遗漏幻觉, 过灰低对比度, 伪影涂抹感, 彩色残留"],
  "summary": "2-3句简明中文诊断结论，重点评价热辐射物理合理性与是否存在伪红外问题"
}}"""
