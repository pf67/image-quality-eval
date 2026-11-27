(() => {
  let presetsData = null;
  let currentScenario = "small_target";
  let activeJobId = null;
  let pollTimer = null;
  let runsCache = [];

  const el = id => document.getElementById(id);

  // Tab switch
  document.querySelectorAll(".nav-tab").forEach(btn => {
    btn.addEventListener("click", () => switchPane(btn.dataset.pane));
  });
  function switchPane(pane) {
    document.querySelectorAll(".nav-tab").forEach(b => b.classList.toggle("active", b.dataset.pane === pane));
    el("pane-console").style.display = pane === "console" ? "block" : "none";
    el("pane-viewer").style.display = pane === "viewer" ? "flex" : "none";
  }

  // Scenario switching
  document.querySelectorAll(".sc-card").forEach(card => {
    card.addEventListener("click", () => selectScenario(card.dataset.scenario, true));
  });

  function selectScenario(sc, applyPreset) {
    currentScenario = sc;
    document.querySelectorAll(".sc-card").forEach(c => c.classList.toggle("active", c.dataset.scenario === sc));
    const meta = presetsData?.scenarios?.[sc];
    if (meta) {
      el("formTitle").textContent = `${meta.name}配置`;
      el("formSub").textContent = meta.description;
    }
    el("refDirWrap").style.display = sc === "infrared" ? "flex" : "none";
    el("weatherWrap").style.display = sc === "weather_edit" ? "flex" : "none";
    el("polarityWrap").style.display = sc === "infrared" ? "flex" : "none";
    el("xmlDirWrap").style.display = sc === "small_target" || sc === "weather_edit" ? "flex" : "none";

    if (sc === "small_target") {
      el("inputDirLabel").textContent = "小目标合成图目录（含同目录 VOC XML 或单独指定）";
      el("sourceDirLabel").textContent = "可选：去目标干净底图目录（算非编辑区 PSNR）";
    } else if (sc === "weather_edit") {
      el("inputDirLabel").textContent = "天气编辑后图像目录（必填）";
      el("sourceDirLabel").textContent = "编辑前原图目录（强烈建议填写，用于结构与保活对比）";
    } else {
      el("inputDirLabel").textContent = "待评测红外图像目录（必填）";
      el("sourceDirLabel").textContent = "配对可见光图目录（留空自动探测同级 visible 目录）";
    }
    if (applyPreset) fillPreset();
  }

  function fillPreset() {
    const p = presetsData?.presets?.[currentScenario];
    if (!p) return;
    el("inputDirInput").value = p.input_dir || "";
    el("sourceDirInput").value = p.source_dir || "";
    el("refDirInput").value = p.ref_dir || "";
    el("xmlDirInput").value = p.xml_dir || "";
    if (p.target_weather) el("weatherInput").value = p.target_weather;
    if (p.polarity) el("polarityInput").value = p.polarity;
    el("titleInput").value = p.title || "";
  }

  el("fillPresetBtn").addEventListener("click", fillPreset);

  el("useVlmToggle").addEventListener("change", e => {
    el("vlmFields").style.opacity = e.target.checked ? "1" : "0.45";
    el("vlmWeightInput").disabled = !e.target.checked;
  });

  // Probe VLM endpoint
  el("probeBtn").addEventListener("click", async () => {
    const ep = el("endpointInput").value.trim();
    const key = el("apiKeyInput").value.trim();
    el("probeStatus").textContent = "正在探测端点模型列表...";
    try {
      const r = await fetch(`/api/models?endpoint=${encodeURIComponent(ep)}&apiKey=${encodeURIComponent(key)}`);
      const d = await r.json();
      if (d.ok && d.models?.length) {
        el("probeStatus").textContent = `✅ 连接成功，检测到 ${d.models.length} 个模型：${d.models.join(", ")}`;
        el("modelDatalist").innerHTML = d.models.map(m => `<option value="${m}"></option>`).join("");
        if (!d.models.includes(el("modelInput").value)) el("modelInput").value = d.models[0];
      } else {
        el("probeStatus").textContent = `⚠ 端点暂不可达 (${d.error || "无可用模型"})。可检查网络或取消勾选 VLM 先跑本地客观评测。`;
      }
    } catch (err) {
      el("probeStatus").textContent = `⚠ 探测异常: ${err}`;
    }
  });

  // Submit evaluation job
  el("evalForm").addEventListener("submit", async e => {
    e.preventDefault();
    const body = {
      scenario: currentScenario,
      input_dir: el("inputDirInput").value.trim(),
      source_dir: el("sourceDirInput").value.trim(),
      ref_dir: el("refDirInput").value.trim(),
      xml_dir: el("xmlDirInput").value.trim(),
      target_weather: el("weatherInput").value.trim(),
      polarity: el("polarityInput").value,
      use_vlm: el("useVlmToggle").checked,
      endpoint: el("endpointInput").value.trim(),
      model: el("modelInput").value.trim(),
      api_key: el("apiKeyInput").value.trim(),
      think: el("thinkToggle").checked,
      vlm_weight: Number(el("vlmWeightInput").value || 0.65),
      max_images: Number(el("maxImagesInput").value || 0),
      sample_stride: Number(el("strideInput").value || 1),
      workers: Number(el("workersInput").value || 2),
      pass_threshold: Number(el("passThrInput").value || 80),
      warn_threshold: Number(el("warnThrInput").value || 65),
      run_title: el("titleInput").value.trim()
    };

    el("startBtn").disabled = true;
    el("liveActions").style.display = "none";
    el("liveStream").innerHTML = "";
    try {
      const resp = await fetch("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "任务启动失败");
      activeJobId = data.job_id;
      el("stopBtn").style.display = "inline-flex";
      setJobBadge("running", "评测中");
      startPolling(activeJobId);
    } catch (err) {
      alert(err.message || String(err));
      el("startBtn").disabled = false;
    }
  });

  el("stopBtn").addEventListener("click", async () => {
    if (!activeJobId) return;
    await fetch(`/api/jobs/${encodeURIComponent(activeJobId)}`, { method: "DELETE" });
  });

  function setJobBadge(cls, text) {
    const b = el("jobBadge");
    b.className = `pill ${cls}`;
    b.textContent = text;
  }

  function startPolling(jobId) {
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(async () => {
      try {
        const r = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
        const j = await r.json();
        const total = Math.max(j.total || 0, 1);
        const pct = j.total ? Math.round((j.done / total) * 100) : 0;
        el("progressFill").style.width = `${pct}%`;
        el("progressPct").textContent = `${pct}%`;
        el("progressText").textContent = j.status === "error"
          ? `失败：${j.error}`
          : `${j.done} / ${j.total || "?"} 张 · ${j.title}`;

        el("liveStream").innerHTML = (j.recent_items || []).map(it => `
          <div class="live-item">
            ${it.thumb ? `<img src="${it.thumb}" />` : ""}
            <span class="fn">${it.filename}</span>
            <strong>${it.final_score}</strong>
            <span class="pill ${it.verdict === "PASS" ? "done" : (it.verdict === "FAIL" ? "error" : "running")}">${it.verdict}</span>
          </div>
        `).join("");

        if (["done", "stopped", "error"].includes(j.status)) {
          clearInterval(pollTimer);
          el("startBtn").disabled = false;
          el("stopBtn").style.display = "none";
          if (j.status === "error") {
            setJobBadge("error", "出错");
          } else {
            setJobBadge("done", j.status === "stopped" ? "已停止" : "已完成");
            el("liveActions").style.display = "block";
            el("openLatestReportBtn").onclick = () => openReportInViewer(j.run_id);
            await refreshRuns(j.run_id);
          }
        }
      } catch {}
    }, 900);
  }

  async function refreshRuns(selectRunId) {
    const r = await fetch("/api/runs");
    const d = await r.json();
    runsCache = d.runs || [];
    el("runCountBadge").textContent = String(runsCache.length);

    const listEl = el("runsList");
    if (!runsCache.length) {
      listEl.innerHTML = `<div class="muted" style="padding:14px 0;text-align:center;">暂无历史报告，发起一次评测即可生成。</div>`;
    } else {
      listEl.innerHTML = runsCache.map(run => `
        <div class="run-row" data-id="${run.run_id}">
          <div class="run-top">
            <span class="run-title">${run.title}</span>
            <span class="pill ${(run.kpis.pass_rate || 0) >= 75 ? 'done' : 'running'}">${run.kpis.mean_score ?? "-"} 分</span>
          </div>
          <div class="run-meta">
            <span>${run.scenario_name} · ${run.kpis.total_images ?? 0} 张 · 通过 ${run.kpis.pass_rate ?? 0}%</span>
            <span>${run.created_at}</span>
          </div>
        </div>
      `).join("");
      listEl.querySelectorAll(".run-row").forEach(row => {
        row.addEventListener("click", () => openReportInViewer(row.dataset.id));
      });
    }

    const sel = el("viewerSelect");
    const prevVal = selectRunId || sel.value;
    sel.innerHTML = runsCache.map(run =>
      `<option value="${run.run_id}">[${run.scenario_name}] ${run.title} (${run.kpis.mean_score}分 · ${run.created_at})</option>`
    ).join("");
    if (prevVal && runsCache.some(x => x.run_id === prevVal)) sel.value = prevVal;
    updateViewerLinks();
  }

  function updateViewerLinks() {
    const id = el("viewerSelect").value;
    const run = runsCache.find(x => x.run_id === id);
    if (!run) {
      el("reportFrame").src = "about:blank";
      return;
    }
    el("reportFrame").src = run.report_url;
    el("openStandaloneLink").href = run.report_url;
    el("downloadCsvLink").href = run.csv_url;
  }

  function openReportInViewer(runId) {
    if (runId) el("viewerSelect").value = runId;
    updateViewerLinks();
    switchPane("viewer");
  }

  el("viewerSelect").addEventListener("change", updateViewerLinks);
  el("refreshRunsBtn").addEventListener("click", () => refreshRuns());

  // Init
  (async () => {
    try {
      const h = await fetch("/api/health");
      if (h.ok) {
        el("serverStatus").classList.add("ok");
        el("serverStatus").innerHTML = `<span class="dot"></span>服务在线`;
      }
      const p = await fetch("/api/presets");
      presetsData = await p.json();
      if (presetsData.default_vlm) {
        el("endpointInput").value = presetsData.default_vlm.endpoint || el("endpointInput").value;
        el("modelInput").value = presetsData.default_vlm.model || el("modelInput").value;
        el("apiKeyInput").value = presetsData.default_vlm.api_key ?? el("apiKeyInput").value;
      }
      selectScenario("small_target", true);
      await refreshRuns();
    } catch {
      el("serverStatus").textContent = "连接失败";
    }
  })();
})();
