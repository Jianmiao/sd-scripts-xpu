// === Anima Training UI — Client ===
const DEFAULT_NEGATIVE_PROMPT =
  "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia, low quality, worst quality, blurry, bad anatomy, extra limbs, deformed, watermark, text, signature, bareness, artifacts, hands, copyrights name, jpeg_artifacts, scan_artifacts, bad hands, missing fingers, extra digit, fewer digits, artistic error, ye-pop, deviantart, logo, patreon logo";
let currentJob = null;
let ws = null;
let isDirty = false;
let lastSavedConfig = null;
let lastSavedDataset = null;
let lastSavedPrompts = [];
let lastSavedNegativePrompt = "";
let samplesPollTimer = null;
let isDraggingBg = false;
let bgPosPercent = { x: 50, y: 50 };
let currentSubsets = [];
let archRegistry = null; // Loaded from /api/architectures
// --- DOM Refs ---
const $ = (id) => document.getElementById(id);
const jobListEl = $("job-list");
const emptyState = $("empty-state");
const jobEditor = $("job-editor");
const jobTitle = $("job-title");
const consoleOutput = $("console-output");
// ==========================================
//  API
// ==========================================
// Deletion API
async function deleteSamples(paths) {
  if (!currentJob) return;
  try {
    for (const fullPath of paths) {
      // Path is /api/jobs/:name/samples/samples/filename.png
      const parts = fullPath.split("/samples/");
      const relPath = parts[parts.length - 1];
      await fetch(`/api/jobs/${currentJob}/samples/${relPath}`, {
        method: "DELETE",
      });
    }
    // Remove from local state
    paths.forEach((p) => sampleState.selectedPaths.delete(p));
    // Refresh UI
    loadSamples();
  } catch (err) {
    console.error("Delete failed", err);
    showToast("删除样图失败", "danger");
  }
}
async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const err = await res.json();
      msg = err.error || msg;
    } catch (_) { }
    throw new Error(msg);
  }
  return res.json();
}
// ==========================================
//  WebSocket
// ==========================================
function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}`);
  ws.onopen = () => {
    if (currentJob) {
      ws.send(JSON.stringify({ type: "subscribe", job: currentJob }));
    }
    // XPU-webui BEGIN: 订阅打标日志频道（t-22）——与任务订阅互不影响
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "subscribe-caption" }));
      captionWsLive = true;
    }
    // XPU-webui END
  };
  ws.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      // hw_stats is global (not job-specific)
      if (msg.type === "hw_stats") {
        updateHwMonitor(msg.data);
        return;
      }
      // XPU-webui BEGIN: 打标频道消息（t-22）——日志行实时下发
      if (msg.job === "__caption__") {
        handleCaptionWS(msg);
        return;
      }
      // XPU-webui END
      if (msg.job !== currentJob) return;
      if (msg.type === "log") {
        appendConsole(msg.data);
      } else if (msg.type === "status") {
        if (msg.data === "generating") return; // Ignore generation status for Training button
        updateRunningState(msg.data === "running");
      }
    } catch (e) { }
  };
  ws.onclose = () => {
    captionWsLive = false; // XPU-webui: 打标频道随连接断开（t-22），轮询兜底接管
    setTimeout(connectWS, 3000);
  };
}
function subscribeToJob(jobName) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "subscribe", job: jobName }));
  }
}
// ==========================================
//  Hardware Monitor
// ==========================================
function formatHwBytes(bytes) {
  if (bytes >= 1073741824) return (bytes / 1073741824).toFixed(1) + " GB";
  if (bytes >= 1048576) return (bytes / 1048576).toFixed(0) + " MB";
  return bytes + " B";
}
function getTempClass(temp) {
  if (temp >= 80) return "hw-temp-hot";
  if (temp >= 65) return "hw-temp-warm";
  return "hw-temp-cool";
}
function updateHwMonitor(stats) {
  const container = document.getElementById("hw-stats-container");
  if (!container) return;
  const cpuPct = Math.max(0, Math.min(100, stats.cpu || 0));
  const ramPct = stats.ram
    ? Math.round((stats.ram.used / stats.ram.total) * 100)
    : 0;
  const ramUsed = stats.ram ? formatHwBytes(stats.ram.used) : "?";
  const ramTotal = stats.ram ? formatHwBytes(stats.ram.total) : "?";
  let html = "";
  const cpuTempHtml =
    stats.cpuTemp != null
      ? `<span class="hw-temp ${getTempClass(stats.cpuTemp)}">${stats.cpuTemp}°C</span>`
      : "";
  // System section (CPU + RAM)
  html += `<div class="hw-section">
        <div class="hw-section-header">
            <span class="hw-section-title">系统</span>
            ${cpuTempHtml}
        </div>
        <div class="hw-row">
            <span class="hw-metric-label">CPU</span>
            <div class="hw-bar-wrap"><div class="hw-bar" style="width:${cpuPct}%"></div></div>
            <span class="hw-metric-value">${cpuPct}%</span>
        </div>
        <div class="hw-row">
            <span class="hw-metric-label">内存</span>
            <div class="hw-bar-wrap"><div class="hw-bar hw-bar-ram" style="width:${ramPct}%"></div></div>
            <span class="hw-metric-value">${ramPct}% &nbsp;${ramUsed} / ${ramTotal}</span>
        </div>
    </div>`;
  // GPU sections
  if (stats.gpus && stats.gpus.length > 0) {
    stats.gpus.forEach((gpu) => {
      const gpuPct = Math.max(0, Math.min(100, gpu.util || 0));
      const vramPct =
        gpu.memTotal > 0 ? Math.round((gpu.memUsed / gpu.memTotal) * 100) : 0;
      const vramUsed = (gpu.memUsed / 1024).toFixed(1);
      const vramTotal = (gpu.memTotal / 1024).toFixed(1);
      const tempClass = getTempClass(gpu.temp);
      const activeClass = gpu.activity ? " hw-active" : "";
      const activityBadge = gpu.activity
        ? `<span class="hw-activity-badge">${gpu.activity === "training" ? "训练中" : gpu.activity === "sampling" ? "采样中" : gpu.activity}</span>`
        : "";
      const powerPct = gpu.powerLimit > 0 ? Math.round((gpu.powerDraw / gpu.powerLimit) * 100) : 0;
      const powerLabel = gpu.powerLimit > 0 ? `${gpu.powerDraw}W / ${gpu.powerLimit}W` : `${gpu.powerDraw}W`;
      html += `<div class="hw-section hw-section-gpu${activeClass}">
                <div class="hw-section-header">
                    <span class="hw-section-title">GPU ${gpu.index}</span>
                    <span class="hw-temp ${tempClass}">${gpu.temp}°C</span>
                    ${activityBadge}
                </div>
                <div class="hw-row">
                    <span class="hw-metric-label">核心</span>
                    <div class="hw-bar-wrap"><div class="hw-bar hw-bar-gpu" style="width:${gpuPct}%"></div></div>
                    <span class="hw-metric-value">${gpuPct}%</span>
                </div>
                <div class="hw-row">
                    <span class="hw-metric-label">显存</span>
                    <div class="hw-bar-wrap"><div class="hw-bar hw-bar-vram" style="width:${vramPct}%"></div></div>
                    <span class="hw-metric-value">${vramPct}% &nbsp;${vramUsed} / ${vramTotal} GB</span>
                </div>
                <div class="hw-row">
                    <span class="hw-metric-label">功率</span>
                    <div class="hw-bar-wrap"><div class="hw-bar hw-bar-power" style="width:${powerPct}%"></div></div>
                    <span class="hw-metric-value">${powerLabel}</span>
                </div>
            </div>`;
    });
  }
  container.innerHTML = html;
  // Compact bar (collapsed view)
  const compact = document.getElementById("hw-compact-bar");
  if (compact) {
    let ch = `<div class="hw-compact-item">
            <span class="hw-compact-label">CPU</span>
            <span>${cpuPct}%${stats.cpuTemp != null ? ` · <span class="hw-temp ${getTempClass(stats.cpuTemp)}">${stats.cpuTemp}°C</span>` : ""}</span>
        </div>
        <div class="hw-compact-item">
            <span class="hw-compact-label">内存</span>
            <span>${ramUsed} / ${ramTotal}</span>
        </div>`;
    if (stats.gpus && stats.gpus.length > 0) {
      stats.gpus.forEach((gpu) => {
        const gpuPct = Math.max(0, Math.min(100, gpu.util || 0));
        const vramUsed = (gpu.memUsed / 1024).toFixed(1);
        const vramTotal = (gpu.memTotal / 1024).toFixed(1);
        const tempClass = getTempClass(gpu.temp);
        const badge = gpu.activity
          ? ` <span class="hw-activity-badge">${gpu.activity === "training" ? "训练中" : gpu.activity === "sampling" ? "采样中" : gpu.activity}</span>`
          : "";
        ch += `<div class="hw-compact-sep"></div>
                <div class="hw-compact-item">
                    <span class="hw-compact-label">GPU ${gpu.index}</span>
                    <span>${gpuPct}% · ${vramUsed}/${vramTotal}GB · ${gpu.powerDraw}W · <span class="hw-temp ${tempClass}">${gpu.temp}°C</span>${badge}</span>
                </div>`;
      });
    }
    compact.innerHTML = ch;
  }
}
// Keep tab-content padding in sync with monitor height + handle collapse
(function initHwMonitorResize() {
  const monitor = document.getElementById("hw-monitor");
  const toggleBtn = document.getElementById("hw-toggle");
  if (!monitor) return;
  function syncToggleArrow(isCollapsed) {
    if (toggleBtn)
      toggleBtn.textContent = isCollapsed ? "▲  硬件监控" : "▼";
  }
  // Restore collapsed state
  const collapsed = localStorage.getItem("hw_monitor_collapsed") === "true";
  if (collapsed) monitor.classList.add("hw-collapsed");
  syncToggleArrow(collapsed);
  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      const isNowCollapsed = monitor.classList.toggle("hw-collapsed");
      localStorage.setItem("hw_monitor_collapsed", isNowCollapsed);
      syncToggleArrow(isNowCollapsed);
    });
  }
  if (!window.ResizeObserver) return;
  new ResizeObserver(() => {
    document.documentElement.style.setProperty(
      "--hw-bar-height",
      monitor.offsetHeight + 6 + "px",
    );
  }).observe(monitor);
})();
// ==========================================
//  Job List
// ==========================================
async function loadJobs() {
  const jobs = await api("/api/jobs");
  jobListEl.innerHTML = "";
  if (jobs.length === 0) {
    jobListEl.innerHTML =
      '<div style="padding:20px;text-align:center;color:var(--text-muted)">暂无任务</div>';
    return;
  }
  jobs.forEach((job) => {
    const el = document.createElement("div");
    el.className = `job-item${job.name === currentJob ? " active" : ""}${job.running ? " running" : ""}`;
    el.innerHTML = `
            <div class="status-dot"></div>
            <span class="job-name">${job.name}</span>
        `;
    el.addEventListener("click", () => selectJob(job.name));
    jobListEl.appendChild(el);
  });
}
async function selectJob(name) {
  if (currentJob) savePromptTransientSettings();
  if (isDirty && !confirm("有未保存的更改，确定要切换吗？")) return;
  isDirty = false;
  currentJob = name;
  if (samplesPollTimer) {
    clearInterval(samplesPollTimer);
    samplesPollTimer = null;
  }
  localStorage.setItem("lastJob", name);
  jobTitle.textContent = name;
  emptyState.classList.add("hidden");
  jobEditor.classList.remove("hidden");
  try {
    // Load available GPUs
    await loadGPUs();
    await loadGenGPUs();
    // Load job data
    const data = await api(`/api/jobs/${name}`);
    populateConfig(data.config);
    // XPU-webui BEGIN: 等底模下拉就绪后再做 dirty 基线快照，避免异步填充造成假 dirty（t-21）
    try {
      await window._baseModelsRefresh;
    } catch (e) { }
    // XPU-webui END
    populateDataset(data.dataset);
    // Load prompts
    await loadPrompts();
    // Check run status
    const status = await api(`/api/jobs/${name}/train/status`);
    updateRunningState(status.running);
    // Set default negative prompt if no saved value exists for this job
    const savedTransient = localStorage.getItem(`prompt_transient_${name}`);
    if (!savedTransient || !JSON.parse(savedTransient).negative_prompt) {
      $("global-negative-prompt").value = DEFAULT_NEGATIVE_PROMPT;
    }
    // Save initial state for dirty checking
    lastSavedConfig = JSON.parse(JSON.stringify(gatherConfig()));
    lastSavedDataset = JSON.parse(JSON.stringify(gatherDataset()));
    lastSavedPrompts = JSON.parse(JSON.stringify(currentPrompts));
    lastSavedNegativePrompt = $("global-negative-prompt").value;
    // Subscribe WS
    subscribeToJob(name);
    // Reset console
    consoleOutput.textContent = "等待训练开始…";
    // Reset save button
    $("btn-save").classList.add("hidden");
    $("btn-discard").classList.add("hidden");
    // Refresh job list highlight
    loadJobs();
    // Load samples
    loadSamples();
    loadCheckpoints();
    loadPromptTransientSettings();
  } catch (err) {
    console.error(`Failed to load job "${name}":`, err);
    showToast(`加载任务失败：${err.message}`, "danger");
    currentJob = null;
    localStorage.removeItem("lastJob");
    jobEditor.classList.add("hidden");
    emptyState.classList.remove("hidden");
  }
}
function updateRunningState(running) {
  $("btn-run").classList.toggle("hidden", running);
  $("btn-stop").classList.toggle("hidden", !running);
  // XPU-webui BEGIN: 训练运行中锁定模型类型与底模控件（CSS :disabled 样式已就绪）（t-21）
  setModelTypeControlsDisabled(!!running);
  // XPU-webui END
  // XPU-webui BEGIN: 训练运行中锁定打标控件（GPU 互斥，t-22）
  captionJobRunning = !!running;
  updateCaptionControlsLock();
  // XPU-webui END
  // Update sidebar dot
  document.querySelectorAll(".job-item").forEach((el) => {
    const name = el.querySelector(".job-name").textContent;
    if (name === currentJob) {
      el.classList.toggle("running", running);
    }
  });
}
// ==========================================
//  Config UI Mapping
// ==========================================
function populateConfig(config) {
  const t = config.training_arguments || {};
  const n = config.network_arguments || {};
  const a = config.anima_arguments || {};
  // XPU-webui BEGIN: 恢复任务头部模型身份（model_type 缺省 = anima，旧任务兼容）（t-21）
  // 扩展需求①②③：按类型恢复字段组，回填顺序 任务值 → 最近使用值 → 全局默认；
  // loadJob 的 dirty 基线快照会先 await 本 promise，避免异步填充造成假 dirty。
  window._baseModelsRefresh = populateModelBarFromConfig(config);
  // XPU-webui END
  // Training
  $("cfg-learning-rate").value = t.learning_rate || "5e-5";
  $("cfg-text-encoder-lr").value = t.text_encoder_lr || "5e-5";
  $("cfg-optimizer").value = t.optimizer_type || "AdamW8bit";
  $("cfg-lr-scheduler").value = t.lr_scheduler || "cosine";
  $("cfg-lr-warmup").value = t.lr_warmup_steps ?? 100;
  $("cfg-lr-scheduler-cycles").value = t.lr_scheduler_num_cycles ?? 1;
  $("cfg-lr-min-ratio").value = t.lr_scheduler_min_lr_ratio ?? 0;
  $("cfg-seed").value = t.seed ?? 42;
  // Extract weight decay
  let wdValue = "0";
  let decoupleValue = true;
  if (t.optimizer_args && Array.isArray(t.optimizer_args)) {
    const wdArg = t.optimizer_args.find((arg) =>
      String(arg).startsWith("weight_decay="),
    );
    if (wdArg) {
      wdValue = wdArg.split("=")[1];
    }
    const decoupleArg = t.optimizer_args.find((arg) =>
      String(arg).startsWith("decouple="),
    );
    if (decoupleArg) {
      decoupleValue = decoupleArg.split("=")[1].toLowerCase() === "true";
    }
  }
  $("cfg-weight-decay").value = wdValue;
  $("cfg-decouple").checked = decoupleValue;
  // Update conditional visibility
  updateOptimizerOptions();
  updateLrSchedulerOptions();
  const maxSteps = t.max_train_steps;
  const isSteps = maxSteps && maxSteps > 0;
  document.querySelector(
    `input[name="duration-unit"][value="${isSteps ? "steps" : "epochs"}"]`,
  ).checked = true;
  updateDurationUnit();
  $("cfg-max-epochs").value = t.max_train_epochs ?? 20;
  $("cfg-save-every").value = t.save_every_n_epochs ?? 1;
  $("cfg-max-steps").value = t.max_train_steps ?? 1000;
  $("cfg-save-every-steps").value = t.save_every_n_steps ?? 500;
  $("cfg-output-name").value = t.output_name || "my_anima_lora";
  $("cfg-save-format").value = t.save_model_as || "safetensors";
  $("cfg-save-precision").value = t.save_precision || "bf16";
  $("cfg-mixed-precision").value = t.mixed_precision || "bf16";
  $("cfg-workers").value = t.max_data_loader_n_workers ?? 4;
  $("cfg-grad-acc").value = t.gradient_accumulation_steps ?? 1;
  $("cfg-gradient-checkpointing").checked = t.gradient_checkpointing ?? true;
  $("cfg-flash-attn").checked = t.flash_attn ?? true;
  $("cfg-torch-compile").checked = t.torch_compile ?? false;
  $("cfg-lowram").checked = t.lowram ?? false;
  $("cfg-blocks-to-swap").value = t.blocks_to_swap ?? 0;
  // Activation offload mode
  if (t.unsloth_offload_checkpointing) {
    $("cfg-activation-offload").value = "unsloth";
  } else if (t.cpu_offload_checkpointing) {
    $("cfg-activation-offload").value = "cpu";
  } else {
    $("cfg-activation-offload").value = "none";
  }
  updateActivationOffloadUI();
  $("cfg-persistent-workers").checked =
    t.persistent_data_loader_workers ?? true;
  $("cfg-cache-latents").checked = t.cache_latents_to_disk ?? true;
  $("cfg-vae-batch").value = t.vae_batch_size ?? 1;
  $("cfg-cache-te").checked = t.cache_text_encoder_outputs_to_disk ?? true;
  $("cfg-disable-bucket-shuffle").checked = t.disable_bucket_shuffle ?? false;
  $("cfg-bucket-grouped-batches").checked = t.bucket_grouped_batches ?? true;
  // Progressive resolution schedule
  if (t.resolution_schedule) {
    $("cfg-progressive-reso").checked = true;
    $("progressive-reso-panel").classList.remove("hidden");
    // Parse schedule string and populate fraction inputs after rendering phases
    window._pendingProgressiveSchedule = t.resolution_schedule;
  } else {
    $("cfg-progressive-reso").checked = false;
    $("progressive-reso-panel").classList.add("hidden");
    window._pendingProgressiveSchedule = null;
  }
  $("cfg-use-cuda-direct").checked = t.use_cuda_direct ?? false;
  $("cfg-ddp-gradient-as-bucket-view").checked =
    t.ddp_gradient_as_bucket_view ?? false;
  $("cfg-ddp-static-graph").checked = t.ddp_static_graph ?? false;
  // Multi-GPU mode selector (ddp/fsdp/fsdp2/deepspeed/tp_sp) — backward compat: infer from use_fsdp
  const restoredMode =
    t.multigpu_mode || (t.deepspeed ? "deepspeed" : t.use_fsdp ? "fsdp" : "ddp");
  $("cfg-multigpu-mode").value = restoredMode;
  applyMultiGpuMode(restoredMode);
  // TP/SP options
  if (t.tp_degree) $("cfg-tp-degree").value = t.tp_degree;
  if ($("cfg-tp-backend")) $("cfg-tp-backend").value = t.tp_backend || "auto";
  $("cfg-sequence-parallel").checked = true;
  if ($("cfg-no-fuse-qkv")) $("cfg-no-fuse-qkv").checked = t.no_fuse_qkv ?? false;
  $("cfg-fsdp-sharding-strategy").value = t.fsdp_sharding_strategy || "1";
  $("cfg-fsdp-offload-params").checked = t.fsdp_offload_params ?? false;
  $("cfg-fsdp-reshard-after-forward").checked =
    t.fsdp_reshard_after_forward ?? false;
  $("cfg-fsdp-activation-checkpointing").checked =
    t.fsdp_activation_checkpointing ?? false;
  $("cfg-fsdp-cpu-ram-efficient-loading").checked =
    t.fsdp_cpu_ram_efficient_loading ?? false;
  $("cfg-fsdp-backward-prefetch").value = t.fsdp_backward_prefetch || "";
  $("cfg-fsdp-forward-prefetch").checked = t.fsdp_forward_prefetch ?? false;
  $("cfg-fsdp-use-orig-params").checked = t.fsdp_use_orig_params ?? true;
  $("cfg-fsdp-limit-all-gathers").checked = t.fsdp_limit_all_gathers ?? true;
  $("cfg-fsdp-auto-wrap-policy").value = t.fsdp_auto_wrap_policy || "NO_WRAP";
  $("cfg-fsdp-min-num-params").value = t.fsdp_min_num_params || "100000000";
  $("cfg-fsdp-layer-to-wrap").value =
    t.fsdp_transformer_layer_cls_to_wrap || "";
  // fsdp-settings is always visible when group-fsdp is shown (mode dropdown controls visibility)
  $("fsdp-layer-wrap-group").classList.toggle(
    "hidden",
    $("cfg-fsdp-auto-wrap-policy").value !== "TRANSFORMER_BASED_WRAP",
  );
  $("fsdp-size-wrap-group").classList.toggle(
    "hidden",
    $("cfg-fsdp-auto-wrap-policy").value !== "SIZE_BASED_WRAP",
  );
  // FSDP2 restore
  $("cfg-fsdp2-reshard-after-forward").checked = t.fsdp2_reshard_after_forward ?? true;
  $("cfg-fsdp2-offload-params").checked = t.fsdp2_offload_params ?? false;
  $("cfg-fsdp2-activation-checkpointing").checked = t.fsdp2_activation_checkpointing ?? false;
  $("cfg-fsdp2-cpu-ram-efficient-loading").checked = t.fsdp2_cpu_ram_efficient_loading ?? false;
  $("cfg-fsdp2-auto-wrap-policy").value = t.fsdp2_auto_wrap_policy || "NO_WRAP";
  $("cfg-fsdp2-min-num-params").value = t.fsdp2_min_num_params || "100000000";
  $("cfg-fsdp2-layer-to-wrap").value = t.fsdp2_transformer_layer_cls_to_wrap || "";
  $("fsdp2-layer-wrap-group").classList.toggle(
    "hidden",
    $("cfg-fsdp2-auto-wrap-policy").value !== "TRANSFORMER_BASED_WRAP",
  );
  $("fsdp2-size-wrap-group").classList.toggle(
    "hidden",
    $("cfg-fsdp2-auto-wrap-policy").value !== "SIZE_BASED_WRAP",
  );
  // DeepSpeed restore
  $("cfg-ds-zero-stage").value = String(t.zero_stage ?? 2);
  $("cfg-ds-offload-optimizer-device").value =
    t.offload_optimizer_device || "none";
  $("cfg-ds-offload-optimizer-nvme-path").value =
    t.offload_optimizer_nvme_path || "";
  $("cfg-ds-offload-param-device").value = t.offload_param_device || "none";
  $("cfg-ds-offload-param-nvme-path").value =
    t.offload_param_nvme_path || "";
  $("cfg-ds-zero3-init-flag").checked = t.zero3_init_flag ?? false;
  $("cfg-ds-zero3-save-16bit-model").checked =
    t.zero3_save_16bit_model ?? false;
  $("cfg-ds-fp16-master-weights-and-gradients").checked =
    t.fp16_master_weights_and_gradients ?? false;
  updateDeepspeedOffloadUI();
  $("cfg-step-profile").checked = t.step_profile ?? false;
  $("cfg-profile-microbatch").checked = t.profile_microbatch ?? false;
  $("cfg-profile-microbatch-group").style.display = (t.step_profile ?? false) ? "" : "none";
  // Check GPU boxes based on config
  const savedIds = (config.gpu_ids || "")
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s);
  document.querySelectorAll('input[name="gpu-select"]').forEach((cb) => {
    cb.checked = savedIds.length === 0 || savedIds.includes(cb.value);
    // Also update card class if parent exists
    const card = cb.closest(".gpu-card");
    if (card) card.classList.toggle("selected", cb.checked);
  });
  updateMultiGPUUI();
  const sampleInterval = t.sample_every_n_epochs;
  const sampleIntervalSteps = t.sample_every_n_steps;
  const enableSampling =
    (sampleInterval !== null && sampleInterval > 0) ||
    (sampleIntervalSteps !== null && sampleIntervalSteps > 0);
  $("cfg-enable-sampling").checked = enableSampling;
  $("cfg-sample-every").value = sampleInterval || 1;
  $("cfg-sample-every-steps").value = sampleIntervalSteps || 100;
  $("group-sample-every").classList.toggle("hidden", !enableSampling);
  // Anima
  $("cfg-timestep-method").value = a.timestep_sample_method || "logit_normal";
  $("cfg-flow-shift").value = a.discrete_flow_shift ?? 3.0;
  // Network / Training type
  const trainingType = n.network_module ? "lora" : "full_finetune";
  $("cfg-training-type").value = trainingType;
  updateTrainingTypeUI(trainingType);
  $("cfg-network-module").value = n.network_module || "networks.lora_anima";
  $("cfg-network-dim").value = n.network_dim ?? 16;
  $("cfg-network-alpha").value = n.network_alpha ?? 16;
  $("cfg-unet-only").checked = n.network_train_unet_only ?? true;
  $("cfg-network-weights").value = n.network_weights || "";
  $("cfg-freeze-llm-adapter").checked = t.freeze_llm_adapter ?? true;
  $("cfg-auto-resume").checked = n.auto_resume_last_state ?? false;
  $("cfg-resume").value = n.resume || "";
  $("cfg-resume").disabled = $("cfg-auto-resume").checked;
  $("cfg-network-dropout").value = n.network_dropout ?? 0;
  $("cfg-network-args").value = (n.network_args || []).join(" ");
  if ($("cfg-clip-skip")) $("cfg-clip-skip").value = t.clip_skip ?? 2;
}
function populateDataset(dataset) {
  const g = dataset.general || {};
  let dArray = [];
  if (Array.isArray(dataset.datasets)) {
    dArray = dataset.datasets;
  } else if (dataset.datasets) {
    dArray = [dataset.datasets];
  }
  if (dArray.length === 0) dArray = [{}];

  const resArray = dArray.map(d => Array.isArray(d.resolution) ? d.resolution[0] : (d.resolution || 1536));
  const batchArray = dArray.map(d => d.batch_size ?? 4);

  $("cfg-resolution").value = resArray.join(", ");
  $("cfg-batch-size").value = batchArray.join(", ");

  const d = dArray[0];
  $("cfg-caption-ext").value = d.caption_extension || ".txt";
  $("cfg-enable-bucket").checked = g.enable_bucket ?? true;
  $("cfg-bucket-no-upscale").checked = g.bucket_no_upscale ?? true;
  $("cfg-min-bucket").value = g.min_bucket_reso ?? 512;
  $("cfg-max-bucket").value = g.max_bucket_reso ?? 1536;
  $("cfg-bucket-steps").value = g.bucket_reso_steps ?? 64;
  // Load Subsets into memory
  let subsetsRaw = d.subsets || [];
  if (!Array.isArray(subsetsRaw)) subsetsRaw = [subsetsRaw];
  // Convert to our internal state format
  currentSubsets = subsetsRaw.map((s) => ({
    image_dir: s.image_dir || "",
    num_repeats: s.num_repeats ?? 1,
    keep_tokens: s.keep_tokens ?? 1,
    flip_aug: s.flip_aug ?? false,
    caption_prefix: s.caption_prefix || "",
    caption_dropout_rate: s.caption_dropout_rate ?? 0.05,
    caption_tag_dropout_rate: s.caption_tag_dropout_rate ?? 0.0,
    caption_dropout_every_n_epochs: s.caption_dropout_every_n_epochs ?? 0,
    shuffle_caption: s.shuffle_caption ?? false,
    is_reg: s.is_reg ?? false,
  }));
  // Edge case: if empty, force at least 1
  if (currentSubsets.length === 0) {
    addSubset(false);
  }
  // Alpha mask: check if any subset has it enabled
  $("cfg-alpha-mask").checked = subsetsRaw.some((s) => s.alpha_mask === true);
  renderSubsets();
  // Rebuild progressive phase rows now that resolution field is populated
  if ($("cfg-progressive-reso").checked) renderProgressivePhases();
}
function updateOptimizerOptions() {
  const optimizer = $("cfg-optimizer").value;
  const isProdigy =
    optimizer.includes("Prodigy") || optimizer.includes("DAdapt");
  $("group-decouple").classList.toggle("hidden", !isProdigy);
}
function updateLrSchedulerOptions() {
  const scheduler = $("cfg-lr-scheduler").value;
  $("group-lr-scheduler-cycles").classList.toggle(
    "hidden",
    scheduler !== "cosine_with_restarts",
  );
  $("group-lr-min-ratio").classList.toggle(
    "hidden",
    scheduler !== "cosine_with_min_lr",
  );
}
function updateActivationOffloadUI() {
  const offload = $("cfg-activation-offload").value;
  const blocksInput = $("cfg-blocks-to-swap");
  const isOffload = offload !== "none";
  blocksInput.disabled = isOffload;
  if (isOffload) {
    blocksInput.value = 0;
  }
  // Auto-enable gradient checkpointing when offload is selected
  if (isOffload) {
    $("cfg-gradient-checkpointing").checked = true;
  }
}
// XPU-webui BEGIN: 任务头部模型身份接线（t-21；扩展需求①②③④）
// 模型类型 radio + SDXL 底模下拉 + Anima 三路径字段（DiT/Qwen3/VAE）+
// SDXL 可选 文本编码器/VAE + 运行中锁定 + 最近使用值记忆回填 + 必填校验。
// 兼容约定：旧 Anima 任务（config.toml 无 model_arguments）训练链路逐字不变
// （服务端走全局配置回退）；新 UI 保存的 Anima 任务带 model_type+model_arguments，
// 三路径随任务保存并在训练时显式传入（扩展需求①）。
function getSelectedModelType() {
  const checked = document.querySelector(
    '#job-model-type input[name="model-type"]:checked',
  );
  return checked ? checked.value : "anima";
}
function cleanModelBarPath(v) {
  return String(v || "").trim().replace(/^['"]+|['"]+$/g, "");
}
// 扩展需求③：最近使用值 + 全局 model_paths 默认值（每次打开任务现取，保证最新）
async function fetchModelBarDefaults() {
  let lastUsed = {};
  let globalCfg = {};
  try {
    lastUsed = (await api("/api/last-used")) || {};
  } catch (err) {
    lastUsed = {};
  }
  try {
    globalCfg = (await api("/api/global-config")) || {};
  } catch (err) {
    globalCfg = {};
  }
  return { lastUsed: lastUsed || {}, globalCfg: globalCfg || {} };
}
function updateModelBarVisibility() {
  const type = getSelectedModelType();
  const baseField = $("job-field-base");
  const sdxlExtra = $("job-field-sdxl-extra");
  const animaPaths = $("job-field-anima-paths");
  if (baseField) baseField.classList.toggle("hidden", type !== "sdxl");
  if (sdxlExtra) sdxlExtra.classList.toggle("hidden", type !== "sdxl");
  if (animaPaths) animaPaths.classList.toggle("hidden", type !== "anima");
  // MOSS：权重目录 + 缓存/精度/卡位/批 token 预算
  const mossPaths = $("job-field-moss-paths");
  if (mossPaths) mossPaths.classList.toggle("hidden", type !== "moss");
  // CLIP 层数仅 SDXL 有效，Anima 下隐藏
  const clipSkipGroup = $("cfg-clip-skip-group");
  if (clipSkipGroup) clipSkipGroup.classList.toggle("hidden", type !== "sdxl");
}
function setModelTypeControlsDisabled(lock) {
  document
    .querySelectorAll('#job-model-type input[name="model-type"]')
    .forEach((el) => {
      el.disabled = lock;
    });
  [
    "job-base-model",
    "job-sdxl-te",
    "job-sdxl-vae",
    "job-anima-dit",
    "job-anima-te",
    "job-anima-vae",
  ].forEach((id) => {
    const el = $(id);
    if (el) el.disabled = lock;
  });
  [
    "btn-browse-base-model",
    "btn-browse-sdxl-te",
    "btn-browse-sdxl-vae",
    "btn-browse-anima-dit",
    "btn-browse-anima-te",
    "btn-browse-anima-vae",
  ].forEach((id) => {
    const el = $(id);
    if (el) el.disabled = lock;
  });
}
function setBaseModelValue(sel, value) {
  if (!value) return;
  const exists = Array.from(sel.options).some((o) => o.value === value);
  if (!exists) {
    const opt = document.createElement("option");
    opt.value = value;
    opt.textContent = "（自定义）" + value.split(/[\\/]/).pop();
    sel.appendChild(opt);
  }
  sel.value = value;
}
// SDXL 底模下拉填充（仅 SDXL 使用；Anima 走三个路径输入框）
async function refreshBaseModels(type, preferredPath = "") {
  const sel = $("job-base-model");
  const hint = $("job-base-model-hint");
  if (!sel) return;
  let data = null;
  try {
    data = await api(`/api/base-models?type=${encodeURIComponent(type)}`);
  } catch (err) {
    data = null;
  }
  if (!data || !Array.isArray(data.models)) {
    data = { dir: "", exists: false, models: [] };
  }
  sel.innerHTML = "";
  if (data.models.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = data.exists
      ? "目录中没有 .safetensors 底模"
      : "扫描后显示可用底模…";
    sel.appendChild(opt);
  } else {
    data.models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.path;
      opt.textContent = m.name;
      sel.appendChild(opt);
    });
    setBaseModelValue(sel, preferredPath || data.models[0].path);
  }
  if (hint) {
    const dirText = data.dir || "未配置";
    const countText = data.exists
      ? `（共 ${data.models.length} 个 .safetensors）`
      : "（目录不可访问）";
    hint.textContent = `底模目录：${dirText} ${countText}。选定底模随任务保存；训练运行中锁定；目录外的底模可用「浏览本地文件…」指定。`;
  }
}
// 扩展需求①②③：按任务配置 → 最近使用值 → 全局默认 的顺序回填模型栏字段
async function populateModelBarFromConfig(config) {
  const type = config && config.model_type === "sdxl"
    ? "sdxl"
    : config && config.model_type === "moss"
      ? "moss"
      : "anima";
  const radio = document.querySelector(
    `#job-model-type input[name="model-type"][value="${type}"]`,
  );
  if (radio) radio.checked = true;
  updateModelBarVisibility();
  const ma = (config && config.model_arguments) || {};
  const { lastUsed, globalCfg } = await fetchModelBarDefaults();
  const mp = (globalCfg && globalCfg.model_paths) || {};
  const lu = lastUsed || {};
  const pick = (...candidates) => {
    for (const c of candidates) {
      const v = cleanModelBarPath(c);
      if (v) return v;
    }
    return "";
  };
  // Anima 三路径：任务值 → 最近使用值 → 全局 model_paths
  const animaFields = [
    ["job-anima-dit", "dit_path", "anima_dit_path", "dit_path"],
    ["job-anima-te", "qwen3_path", "anima_qwen3_path", "qwen3_path"],
    ["job-anima-vae", "vae_path", "anima_vae_path", "vae_path"],
  ];
  animaFields.forEach(([id, maKey, luKey, gKey]) => {
    const el = $(id);
    if (el)
      el.value = pick(ma[maKey], lu[luKey], mp[gKey]);
  });
  // SDXL 可选字段：任务值 → 最近使用值（留空 = 内嵌）
  if ($("job-sdxl-te"))
    $("job-sdxl-te").value =
      pick(ma.text_encoder1, lu.sdxl_text_encoder) || "";
  if ($("job-sdxl-vae"))
    $("job-sdxl-vae").value = pick(ma.vae, lu.sdxl_vae) || "";
  // MOSS：权重目录 + 缓存/精度/卡位/token 预算
  const mossMa = (config && config.moss_arguments) || {};
  if ($("job-moss-weights"))
    $("job-moss-weights").value = pick(mossMa.weights);
  if ($("job-moss-cache") && mossMa.latent_cache)
    $("job-moss-cache").value = mossMa.latent_cache === "online" ? "online" : "offline";
  if ($("job-moss-base-precision") && mossMa.base_precision)
    $("job-moss-base-precision").value =
      mossMa.base_precision === "int8" ? "int8" : "compute";
  if ($("job-moss-device") && Array.isArray(mossMa.devices) && mossMa.devices.length)
    $("job-moss-device").value = String(mossMa.devices[0]);
  if ($("job-moss-max-tokens") && mossMa.max_tokens)
    $("job-moss-max-tokens").value = String(mossMa.max_tokens);
  await refreshBaseModels(
    "sdxl",
    pick(ma.pretrained_model_name_or_path, lu.sdxl_pretrained_model),
  );
}
// 扩展需求④：训练按钮点击时的必填校验（空 → 明确中文提示，不静默失败）
function validateModelBarForRun() {
  const type = getSelectedModelType();
  const missing = [];
  if (type === "anima") {
    [
      ["job-anima-dit", "DiT 底模"],
      ["job-anima-te", "文本编码器（Qwen3）"],
      ["job-anima-vae", "VAE"],
    ].forEach(([id, label]) => {
      const el = $(id);
      if (!el || !cleanModelBarPath(el.value)) missing.push(label);
    });
  } else if (type === "moss") {
    const w = $("job-moss-weights");
    const ds = (currentSubsets || [])
      .map((s) => cleanModelBarPath(s.image_dir))
      .filter(Boolean);
    if (!w || !cleanModelBarPath(w.value)) missing.push("MOSS-Image 权重目录");
    if (ds.length === 0) missing.push("数据集目录（数据集标签页至少一个子集）");
  } else {
    const sel = $("job-base-model");
    if (!sel || !sel.value) missing.push("SDXL 底模");
  }
  if (missing.length > 0) {
    alert(`请先在任务头部填写以下必填路径：${missing.join("、")}。`);
    return false;
  }
  return true;
}
// 扩展需求④：路径存在性检查（黄色警告，不阻断保存/训练确认流程）
async function checkModelBarPathsExist() {
  const type = getSelectedModelType();
  const paths = [];
  if (type === "anima") {
    ["job-anima-dit", "job-anima-te", "job-anima-vae"].forEach((id) => {
      const el = $(id);
      const v = el ? cleanModelBarPath(el.value) : "";
      if (v) paths.push(v);
    });
  } else {
    const sel = $("job-base-model");
    if (sel && sel.value) paths.push(sel.value);
    ["job-sdxl-te", "job-sdxl-vae"].forEach((id) => {
      const el = $(id);
      const v = el ? cleanModelBarPath(el.value) : "";
      if (v) paths.push(v);
    });
  }
  if (paths.length === 0) return [];
  try {
    const r = await api("/api/path-check", {
      method: "POST",
      body: { paths },
    });
    const results = (r && r.results) || {};
    return paths.filter((p) => results[p] === false);
  } catch (err) {
    return []; // 检查服务不可用时不拦截
  }
}
// 扩展需求③：保存任务成功后同步「最近一次使用值」记忆（只写当前类型的键组）
async function saveModelBarMemory() {
  const type = getSelectedModelType();
  const updates = {};
  if (type === "anima") {
    updates.anima_dit_path = $("job-anima-dit")
      ? cleanModelBarPath($("job-anima-dit").value)
      : "";
    updates.anima_qwen3_path = $("job-anima-te")
      ? cleanModelBarPath($("job-anima-te").value)
      : "";
    updates.anima_vae_path = $("job-anima-vae")
      ? cleanModelBarPath($("job-anima-vae").value)
      : "";
  } else {
    updates.sdxl_pretrained_model = $("job-base-model")
      ? cleanModelBarPath($("job-base-model").value)
      : "";
    updates.sdxl_text_encoder = $("job-sdxl-te")
      ? cleanModelBarPath($("job-sdxl-te").value)
      : "";
    updates.sdxl_vae = $("job-sdxl-vae")
      ? cleanModelBarPath($("job-sdxl-vae").value)
      : "";
  }
  try {
    await api("/api/last-used", { method: "POST", body: { updates } });
  } catch (err) {
    /* 记忆失败不阻断保存 */
  }
}
// 扩展需求②：路径选择器（扫描目录列表 + 手动输入双通道，供全部浏览按钮复用）
function openPathPicker(spec) {
  if (document.getElementById("path-picker-overlay")) return;
  const overlay = document.createElement("div");
  overlay.id = "path-picker-overlay";
  overlay.style.cssText =
    "position:fixed;inset:0;background:rgba(0,0,0,0.45);z-index:250;display:flex;align-items:center;justify-content:center;";
  const box = document.createElement("div");
  box.style.cssText =
    "width:min(600px,92vw);max-height:72vh;overflow:auto;padding:18px;border-radius:12px;background:var(--bg-elevated,var(--bg-secondary,#1c1c1e));border:0.5px solid var(--separator,rgba(255,255,255,0.14));color:var(--text-primary,#fff);";
  const title = document.createElement("div");
  title.textContent = spec.title || "选择 .safetensors 文件";
  title.style.cssText = "font-weight:600;font-size:16px;margin-bottom:6px;";
  const dirLine = document.createElement("div");
  dirLine.id = "path-picker-dir";
  dirLine.style.cssText =
    "font-size:12px;color:var(--label-2,#999);margin-bottom:10px;word-break:break-all;";
  const list = document.createElement("div");
  list.id = "path-picker-list";
  list.style.cssText = "display:flex;flex-direction:column;gap:4px;margin-bottom:12px;";
  const manualRow = document.createElement("div");
  manualRow.style.cssText = "display:flex;gap:8px;";
  const manualInput = document.createElement("input");
  manualInput.type = "text";
  manualInput.placeholder = "或手动输入 .safetensors 完整路径…";
  manualInput.value = spec.current || "";
  manualInput.style.cssText =
    "flex:1;padding:8px 10px;background:var(--fill-field,#2a2a2c);border:0.5px solid var(--separator,rgba(255,255,255,0.14));border-radius:8px;color:var(--text-primary,#fff);font-size:13px;";
  const apply = (v) => {
    const trimmed = cleanModelBarPath(v);
    if (!trimmed) return;
    const closed = overlay.parentNode && overlay.parentNode.removeChild(overlay);
    if (spec.onPick) spec.onPick(trimmed);
    return closed;
  };
  manualRow.appendChild(manualInput);
  const manualBtn = document.createElement("button");
  manualBtn.type = "button";
  manualBtn.className = "btn btn-secondary btn-sm";
  manualBtn.textContent = "使用此路径";
  manualBtn.addEventListener("click", () => apply(manualInput.value));
  manualRow.appendChild(manualBtn);
  const footer = document.createElement("div");
  footer.style.cssText = "display:flex;justify-content:flex-end;margin-top:4px;";
  const cancelBtn = document.createElement("button");
  cancelBtn.type = "button";
  cancelBtn.className = "btn btn-ghost btn-sm";
  cancelBtn.textContent = "取消";
  cancelBtn.addEventListener("click", () => {
    if (overlay.parentNode) overlay.parentNode.removeChild(overlay);
  });
  footer.appendChild(cancelBtn);
  box.appendChild(title);
  box.appendChild(dirLine);
  box.appendChild(list);
  box.appendChild(manualRow);
  box.appendChild(footer);
  overlay.appendChild(box);
  overlay.addEventListener("click", (e) => {
    if (e.target === overlay && overlay.parentNode)
      overlay.parentNode.removeChild(overlay);
  });
  document.body.appendChild(overlay);
  api(`/api/base-models?${spec.scanQuery}`)
    .then((data) => {
      dirLine.textContent = `扫描目录：${(data && data.dir) || "未配置"}${
        data && data.exists ? "" : "（目录不可访问）"
      }`;
      const models = (data && data.models) || [];
      if (models.length === 0) {
        const empty = document.createElement("div");
        empty.textContent = "该目录下没有 .safetensors 文件，可手动输入完整路径。";
        empty.style.cssText = "font-size:13px;color:var(--label-2,#999);";
        list.appendChild(empty);
        return;
      }
      models.forEach((m) => {
        const item = document.createElement("button");
        item.type = "button";
        item.textContent = m.name;
        item.title = m.path;
        item.style.cssText =
          "text-align:left;padding:8px 10px;border-radius:8px;border:0.5px solid var(--separator,rgba(255,255,255,0.14));background:var(--fill-field,#2a2a2c);color:var(--text-primary,#fff);font-size:13px;cursor:pointer;word-break:break-all;";
        item.addEventListener("click", () => apply(m.path));
        list.appendChild(item);
      });
    })
    .catch(() => {
      dirLine.textContent = "目录扫描失败，可手动输入完整路径。";
    });
}
function onModelTypeChange() {
  updateModelBarVisibility();
  if (getSelectedModelType() === "sdxl") {
    refreshBaseModels("sdxl");
  }
  checkDirty();
}
function browseBaseModel() {
  const sel = $("job-base-model");
  if (!sel || sel.disabled) return;
  openPathPicker({
    title: "选择 SDXL 底模",
    scanQuery: "type=sdxl",
    current: sel.value || "",
    onPick: (v) => {
      setBaseModelValue(sel, v);
      checkDirty();
    },
  });
}
function browseModelBarInput(inputId, scanQuery, title) {
  const input = $(inputId);
  if (!input || input.disabled) return;
  openPathPicker({
    title,
    scanQuery,
    current: input.value || "",
    onPick: (v) => {
      input.value = v;
      checkDirty();
    },
  });
}
// XPU-webui END
// Helpers for safe parsing
function safeInt(val, fallback = 0) {
  if (val === "" || val === null || val === undefined) return fallback;
  const p = parseInt(val);
  return isNaN(p) ? fallback : p;
}
function safeFloat(val, fallback = 0.0) {
  if (val === "" || val === null || val === undefined) return fallback;
  const p = parseFloat(val);
  return isNaN(p) ? fallback : p;
}
function gatherConfig() {
  const unit = document.querySelector(
    'input[name="duration-unit"]:checked',
  ).value;
  const isEpochs = unit === "epochs";
  const enableSampling = $("cfg-enable-sampling").checked;
  const isMultiGpu =
    document.querySelectorAll('input[name="gpu-select"]:checked').length > 1;
  const multiGpuMode = $("cfg-multigpu-mode").value;
  const optimizerArgs = [];
  const wdValue = $("cfg-weight-decay").value;
  if (wdValue !== "") {
    optimizerArgs.push(`weight_decay=${wdValue}`);
  }
  if (!$("group-decouple").classList.contains("hidden")) {
    const isDecoupled = $("cfg-decouple").checked;
    optimizerArgs.push(`decouple=${isDecoupled ? "True" : "False"}`);
  }
  const config = {
    training_arguments: {
      output_name: $("cfg-output-name").value,
      save_model_as: $("cfg-save-format").value,
      max_train_epochs: isEpochs
        ? safeInt($("cfg-max-epochs").value)
        : undefined,
      save_every_n_epochs: isEpochs
        ? safeInt($("cfg-save-every").value)
        : undefined,
      sample_every_n_epochs:
        isEpochs && enableSampling
          ? safeInt($("cfg-sample-every").value)
          : undefined,
      max_train_steps: !isEpochs
        ? safeInt($("cfg-max-steps").value)
        : undefined,
      save_every_n_steps: !isEpochs
        ? safeInt($("cfg-save-every-steps").value)
        : undefined,
      sample_every_n_steps:
        !isEpochs && enableSampling
          ? safeInt($("cfg-sample-every-steps").value)
          : undefined,
      log_with: "tensorboard",
      learning_rate: safeFloat($("cfg-learning-rate").value),
      text_encoder_lr: safeFloat($("cfg-text-encoder-lr").value),
      optimizer_type: $("cfg-optimizer").value,
      optimizer_args: optimizerArgs.length > 0 ? optimizerArgs : undefined,
      lr_scheduler: $("cfg-lr-scheduler").value,
      lr_scheduler_num_cycles:
        $("cfg-lr-scheduler").value === "cosine_with_restarts"
          ? safeInt($("cfg-lr-scheduler-cycles").value)
          : undefined,
      lr_scheduler_min_lr_ratio:
        $("cfg-lr-scheduler").value === "cosine_with_min_lr"
          ? safeFloat($("cfg-lr-min-ratio").value)
          : undefined,
      lr_warmup_steps: safeInt($("cfg-lr-warmup").value),
      // Hardware
      mixed_precision: $("cfg-mixed-precision").value,
      save_precision: $("cfg-save-precision").value || undefined,
      max_data_loader_n_workers: safeInt($("cfg-workers").value),
      gradient_accumulation_steps: safeInt($("cfg-grad-acc").value),
      max_grad_norm: 1.0,
      gradient_checkpointing: $("cfg-gradient-checkpointing").checked,
      flash_attn: $("cfg-flash-attn").checked,
      torch_compile: $("cfg-torch-compile").checked,
      lowram: $("cfg-lowram").checked,
      blocks_to_swap: safeInt($("cfg-blocks-to-swap").value),
      ...($("cfg-activation-offload").value === "cpu" && {
        cpu_offload_checkpointing: true,
      }),
      ...($("cfg-activation-offload").value === "unsloth" && {
        unsloth_offload_checkpointing: true,
      }),
      persistent_data_loader_workers: $("cfg-persistent-workers").checked,
      seed: safeInt($("cfg-seed").value),
      cache_latents_to_disk: $("cfg-cache-latents").checked,
      vae_batch_size: safeInt($("cfg-vae-batch").value),
      cache_text_encoder_outputs_to_disk: $("cfg-cache-te").checked,
      ...($("cfg-disable-bucket-shuffle").checked && {
        disable_bucket_shuffle: true,
      }),
      bucket_grouped_batches: $("cfg-bucket-grouped-batches").checked,
      multigpu_mode: isMultiGpu ? multiGpuMode : "ddp",
      ...(multiGpuMode === "tp_sp" && isMultiGpu
          ? {
              tp_degree: safeInt($("cfg-tp-degree").value) || 2,
              tp_backend: $("cfg-tp-backend")?.value || "auto",
              sequence_parallel: true,
              ...($("cfg-no-fuse-qkv")?.checked ? { no_fuse_qkv: true } : {}),
            }
          : {}),
      ...(multiGpuMode === "deepspeed" && isMultiGpu
        ? {
            deepspeed: true,
            zero_stage: safeInt($("cfg-ds-zero-stage").value, 2),
            offload_optimizer_device:
              $("cfg-ds-offload-optimizer-device").value !== "none"
                ? $("cfg-ds-offload-optimizer-device").value
                : undefined,
            offload_optimizer_nvme_path:
              $("cfg-ds-offload-optimizer-device").value === "nvme"
                ? $("cfg-ds-offload-optimizer-nvme-path").value.trim() ||
                  undefined
                : undefined,
            offload_param_device:
              $("cfg-ds-offload-param-device").value !== "none"
                ? $("cfg-ds-offload-param-device").value
                : undefined,
            offload_param_nvme_path:
              $("cfg-ds-offload-param-device").value === "nvme"
                ? $("cfg-ds-offload-param-nvme-path").value.trim() || undefined
                : undefined,
            zero3_init_flag: $("cfg-ds-zero3-init-flag").checked,
            zero3_save_16bit_model: $("cfg-ds-zero3-save-16bit-model").checked,
            fp16_master_weights_and_gradients: $(
              "cfg-ds-fp16-master-weights-and-gradients",
            ).checked,
          }
        : { deepspeed: false }),
      use_cuda_direct: isMultiGpu ? $("cfg-use-cuda-direct").checked : false,
      ddp_gradient_as_bucket_view: isMultiGpu
        ? $("cfg-ddp-gradient-as-bucket-view").checked
        : false,
      ddp_static_graph: isMultiGpu ? $("cfg-ddp-static-graph").checked : false,
      // FSDP Configs
      use_fsdp: isMultiGpu
        ? multiGpuMode === "fsdp" || multiGpuMode === "fsdp2"
        : false,
      fsdp_sharding_strategy: $("cfg-fsdp-sharding-strategy").value,
      fsdp_offload_params: $("cfg-fsdp-offload-params").checked,
      fsdp_reshard_after_forward: $("cfg-fsdp-reshard-after-forward").checked,
      fsdp_activation_checkpointing: $("cfg-fsdp-activation-checkpointing")
        .checked,
      fsdp_cpu_ram_efficient_loading: $("cfg-fsdp-cpu-ram-efficient-loading")
        .checked,
      fsdp_backward_prefetch: $("cfg-fsdp-backward-prefetch").value,
      fsdp_forward_prefetch: $("cfg-fsdp-forward-prefetch").checked,
      fsdp_use_orig_params: $("cfg-fsdp-use-orig-params").checked,
      fsdp_limit_all_gathers: $("cfg-fsdp-limit-all-gathers").checked,
      fsdp_auto_wrap_policy: $("cfg-fsdp-auto-wrap-policy").value,
      fsdp_min_num_params: safeInt($("cfg-fsdp-min-num-params").value),
      fsdp_transformer_layer_cls_to_wrap: $(
        "cfg-fsdp-layer-to-wrap",
      ).value.trim(),
      // FSDP2 Configs
      fsdp2_reshard_after_forward: $("cfg-fsdp2-reshard-after-forward").checked,
      fsdp2_offload_params: $("cfg-fsdp2-offload-params").checked,
      fsdp2_activation_checkpointing: $("cfg-fsdp2-activation-checkpointing").checked,
      fsdp2_cpu_ram_efficient_loading: $("cfg-fsdp2-cpu-ram-efficient-loading").checked,
      fsdp2_auto_wrap_policy: $("cfg-fsdp2-auto-wrap-policy").value,
      fsdp2_min_num_params: safeInt($("cfg-fsdp2-min-num-params").value),
      fsdp2_transformer_layer_cls_to_wrap: $("cfg-fsdp2-layer-to-wrap").value.trim(),
      // FFT options
      ...($("cfg-training-type").value === "full_finetune" && $("cfg-freeze-llm-adapter").checked
        ? { freeze_llm_adapter: true }
        : {}),
      // Diagnostics
      step_profile: $("cfg-step-profile").checked,
      profile_microbatch: $("cfg-profile-microbatch").checked,
      // Progressive resolution schedule
      ...(() => {
        if (!$("cfg-progressive-reso").checked) return {};
        const resList = ($("cfg-resolution").value || "1536").split(",").map(r => parseInt(r.trim())).filter(Boolean);
        const inputs = document.querySelectorAll(".prog-reso-frac");
        if (inputs.length === 0 || resList.length < 2) return {};
        const parts = resList.map((r, i) => {
          const frac = parseFloat(inputs[i]?.value || 0);
          return `${r}:${frac.toFixed(2)}`;
        });
        return { resolution_schedule: parts.join(",") };
      })(),
    },
    network_arguments: $("cfg-training-type").value === "full_finetune"
      ? {
          auto_resume_last_state: $("cfg-auto-resume").checked,
          ...($("cfg-resume").value && !$("cfg-auto-resume").checked && { resume: $("cfg-resume").value }),
        }
      : {
          network_module: $("cfg-network-module").value,
          network_dim: safeInt($("cfg-network-dim").value),
          network_alpha: safeInt($("cfg-network-alpha").value),
          network_train_unet_only: $("cfg-unet-only").checked,
          ...(safeFloat($("cfg-network-dropout").value) > 0 && {
            network_dropout: safeFloat($("cfg-network-dropout").value),
          }),
          ...($("cfg-network-args").value.trim() && {
            network_args: $("cfg-network-args").value.trim().split(/\s+/),
          }),
          ...($("cfg-network-weights").value && {
            network_weights: $("cfg-network-weights").value,
          }),
          auto_resume_last_state: $("cfg-auto-resume").checked,
          ...($("cfg-resume").value && !$("cfg-auto-resume").checked && { resume: $("cfg-resume").value }),
        },
    anima_arguments: {
      timestep_sample_method: $("cfg-timestep-method").value,
      discrete_flow_shift: safeFloat($("cfg-flow-shift").value),
      weighting_scheme: "logit_normal",
    },
    gpu_ids: Array.from(
      document.querySelectorAll('input[name="gpu-select"]:checked'),
    )
      .map((cb) => cb.value)
      .join(","),
  };
  // XPU-webui BEGIN: 持久化模型身份（t-21；扩展需求①②）
  // MOSS-Image：权重由用户自选，训练走独立 venv_moss（整合包不带模型）
  if (getSelectedModelType() === "moss") {
    config.model_type = "moss";
    const mossResList = String($("cfg-resolution").value || "1024")
      .split(",")
      .map((r) => safeInt(r.trim()))
      .filter(Boolean);
    const mossRes = mossResList[0] || 1024;
    const mossSubsets = (currentSubsets || [])
      .map((s) => cleanModelBarPath(s.image_dir))
      .filter(Boolean);
    config.moss_arguments = {
      weights: cleanModelBarPath(
        $("job-moss-weights") ? $("job-moss-weights").value : "",
      ),
      variant: "base",
      dataset: mossSubsets[0] || "",
      run_name: $("cfg-output-name").value || "moss_lora",
      steps: safeInt($("cfg-max-steps").value) || 1000,
      save_every: safeInt($("job-moss-save-every").value) || 0,
      target_area: mossRes * mossRes,
      dim: safeInt($("cfg-network-dim").value) || 16,
      alpha: safeFloat($("cfg-network-alpha").value) || 16,
      lr: safeFloat($("cfg-learning-rate").value) || 1e-4,
      latent_cache: $("job-moss-cache").value || "offline",
      text_cache: $("job-moss-cache").value || "offline",
      base_precision: $("job-moss-base-precision").value || "compute",
      memory_profile:
        "low",
      max_tokens: safeInt($("job-moss-max-tokens").value) || 512,
      devices: [safeInt($("job-moss-device").value) || 0],
      precision: "bf16",
    };
  } else if (getSelectedModelType() === "sdxl") {
    config.model_type = "sdxl";
    const sdxlMa = {
      pretrained_model_name_or_path: $("job-base-model")
        ? $("job-base-model").value || ""
        : "",
    };
    const sdxlTe = $("job-sdxl-te")
      ? cleanModelBarPath($("job-sdxl-te").value)
      : "";
    const sdxlVae = $("job-sdxl-vae")
      ? cleanModelBarPath($("job-sdxl-vae").value)
      : "";
    if (sdxlTe) sdxlMa.text_encoder1 = sdxlTe;
    if (sdxlVae) sdxlMa.vae = sdxlVae;
    config.model_arguments = sdxlMa;
    // CLIP 层数（仅 SDXL）：写入 training_arguments.clip_skip，N = 倒数第 N 层（2 = SDXL 标准）
    const clipSkipInput = $("cfg-clip-skip");
    const clipSkip = clipSkipInput ? safeInt(clipSkipInput.value) : 2;
    config.training_arguments.clip_skip =
      clipSkip >= 1 && clipSkip <= 12 ? clipSkip : 2;
  } else {
    config.model_type = "anima";
    config.model_arguments = {
      dit_path: $("job-anima-dit")
        ? cleanModelBarPath($("job-anima-dit").value)
        : "",
      qwen3_path: $("job-anima-te")
        ? cleanModelBarPath($("job-anima-te").value)
        : "",
      vae_path: $("job-anima-vae")
        ? cleanModelBarPath($("job-anima-vae").value)
        : "",
    };
  }
  // XPU-webui END
  return config;
}
function gatherDataset() {
  const res = safeInt($("cfg-resolution").value);
  return {
    general: {
      enable_bucket: $("cfg-enable-bucket").checked,
      bucket_no_upscale: $("cfg-bucket-no-upscale").checked,
      min_bucket_reso: safeInt($("cfg-min-bucket").value),
      max_bucket_reso: safeInt($("cfg-max-bucket").value),
      bucket_reso_steps: safeInt($("cfg-bucket-steps").value),
    },
    datasets: (() => {
      const resStr = $("cfg-resolution").value || "1536";
      const batchStr = $("cfg-batch-size").value || "4";

      const resList = resStr.split(",").map(r => safeInt(r.trim()));
      const batchListRaw = batchStr.split(",").map(b => safeInt(b.trim()));

      return resList.map((r, i) => {
        const b = batchListRaw[i] !== undefined ? batchListRaw[i] : batchListRaw[batchListRaw.length - 1];
        return {
          resolution: [r, r],
          batch_size: b,
          caption_extension: $("cfg-caption-ext").value,
          subsets: currentSubsets.map((s) => {
            const subset = {
              image_dir: s.image_dir,
              num_repeats: safeInt(s.num_repeats),
              keep_tokens: safeInt(s.keep_tokens),
              flip_aug: s.flip_aug,
              caption_prefix: s.caption_prefix,
              caption_dropout_rate: safeFloat(s.caption_dropout_rate),
              caption_tag_dropout_rate: safeFloat(s.caption_tag_dropout_rate),
              caption_dropout_every_n_epochs: safeInt(
                s.caption_dropout_every_n_epochs,
              ),
              shuffle_caption: s.shuffle_caption,
            };
            if (s.is_reg) subset.is_reg = true;
            if ($("cfg-alpha-mask").checked) subset.alpha_mask = true;
            return subset;
          }),
        };
      });
    })(),
  };
}
// ==========================================
//  Dataset Subsets
// ==========================================
function addSubset(shouldRender = true) {
  currentSubsets.push({
    image_dir: "",
    num_repeats: 1,
    keep_tokens: 1,
    flip_aug: false,
    caption_prefix: "",
    caption_dropout_rate: 0.05,
    caption_tag_dropout_rate: 0.0,
    caption_dropout_every_n_epochs: 0,
    shuffle_caption: false,
    is_reg: false,
    collapsed: false,
  });
  if (shouldRender) {
    renderSubsets();
    checkDirty();
  }
}
function deleteSubset(idx) {
  if (currentSubsets.length <= 1) return; // Prevent deleting the last one
  currentSubsets.splice(idx, 1);
  renderSubsets();
  checkDirty();
}
function renderSubsets() {
  const container = $("dataset-subsets-list");
  if (!container) return;
  container.innerHTML = "";
  currentSubsets.forEach((subset, idx) => {
    const isLastOne = currentSubsets.length === 1;
    const isCollapsed = !!subset.collapsed;
    const card = document.createElement("div");
    card.className = "prompt-card-edit";
    card.style.flexDirection = "column";
    card.style.alignItems = "stretch";
    card.style.padding = isCollapsed ? "8px 15px" : "15px";
    const dirName = subset.image_dir
      ? subset.image_dir.split(/[\\/]/).pop()
      : "空路径";
    card.innerHTML = `
            <div class="prompt-card-header" style="justify-content: space-between; align-items: center; border-bottom: ${isCollapsed ? "none" : "1px solid var(--border)"}; padding-bottom: ${isCollapsed ? "0" : "8px"}; margin-bottom: ${isCollapsed ? "0" : "12px"};">
                <div style="display: flex; align-items: center; gap: 10px; cursor: pointer; flex: 1;" class="subset-toggle">
                    <span style="font-size: 0.8rem; transition: transform 0.2s; transform: rotate(${isCollapsed ? "-90deg" : "0deg"})">▼</span>
                    <label style="font-weight: 600; cursor: pointer;">数据集 ${idx + 1} ${subset.is_reg ? '<span style="font-size: 0.7rem; color: var(--text-muted); background: var(--border); padding: 1px 6px; border-radius: 4px; margin-left: 6px;">正则</span>' : ""}<span style="font-weight: normal; font-size: 0.8rem; color: var(--text-muted); margin-left: 10px;">${isCollapsed ? "(" + dirName + ")" : ""}</span></label>
                </div>
                <button class="btn btn-ghost btn-sm btn-delete-subset" title="删除数据集" 
                    ${isLastOne ? "disabled" : ""} 
                    style="color: var(--danger, #ff4d4d); transition: transform 0.1s; ${isLastOne ? "opacity:0.3; cursor:not-allowed;" : ""}">删除</button>
            </div>
            <div class="subset-body" style="display: ${isCollapsed ? "none" : "block"}">
                <div class="form-group">
                    <label style="font-size: 0.8rem;">图片目录</label>
                    <div style="display: flex; gap: 8px;">
                        <input type="text" class="sub-image-dir" value="${escapeHtml(subset.image_dir)}" placeholder="C:\\path\\to\\images" style="flex: 1;">
                        <button class="btn btn-secondary btn-open-dir" title="打开文件夹">打开</button>
                    </div>
                </div>
                <div class="form-row" style="margin-top: 10px;">
                    <div class="form-group">
                        <label style="font-size: 0.8rem;">重复次数</label>
                        <input type="number" class="sub-num-repeats" value="${subset.num_repeats}" min="1">
                    </div>
                    <div class="form-group">
                        <label style="font-size: 0.8rem;">保留 Token 数</label>
                        <input type="number" class="sub-keep-tokens" value="${subset.keep_tokens}" min="0">
                    </div>
                </div>
                <div class="form-group" style="margin-top: 10px;">
                    <label style="font-size: 0.8rem;">标注前缀</label>
                    <input type="text" class="sub-caption-prefix" value="${escapeHtml(subset.caption_prefix)}" placeholder="例如 A photo of,">
                </div>
                <div class="form-row" style="margin-top: 10px;">
                    <div class="form-group">
                        <label style="font-size: 0.8rem;">标注丢弃率</label>
                        <input type="number" class="sub-caption-dropout" value="${subset.caption_dropout_rate}" step="0.01" min="0" max="1">
                    </div>
                    <div class="form-group">
                        <label style="font-size: 0.8rem;">标签丢弃率</label>
                        <input type="number" class="sub-tag-dropout" value="${subset.caption_tag_dropout_rate}" step="0.01" min="0" max="1">
                    </div>
                </div>
                <div class="form-row" style="margin-top: 10px;">
                    <div class="form-group">
                        <label style="font-size: 0.8rem;">每 N 轮丢弃一次</label>
                        <input type="number" class="sub-dropout-every-n" value="${subset.caption_dropout_every_n_epochs}" min="0">
                        <small style="display:block; font-size: 0.7rem; color: var(--text-muted);">0 = 禁用</small>
                    </div>
                    <div class="form-group">
                    </div>
                </div>
                <div class="form-row" style="margin-top: 10px;">
                    <div class="form-group">
                        <label style="font-size: 0.8rem;"><input type="checkbox" class="sub-shuffle-caption" ${subset.shuffle_caption ? "checked" : ""}> 打乱标注</label>
                    </div>
                    <div class="form-group">
                        <label style="font-size: 0.8rem;"><input type="checkbox" class="sub-flip-aug" ${subset.flip_aug ? "checked" : ""}> 水平翻转增广</label>
                    </div>
                </div>
                <div class="form-group" style="margin-top: 10px;">
                    <label style="font-size: 0.8rem;"><input type="checkbox" class="sub-is-reg" ${subset.is_reg ? "checked" : ""}> 正则化数据集</label>
                    <small style="display:block; font-size: 0.7rem; color: var(--text-muted);">此文件夹中的图片将用作正则化（类别图片），防止过拟合。</small>
                </div>
            </div>
        `;
    // Toggle collapse
    card.querySelector(".subset-toggle").addEventListener("click", () => {
      subset.collapsed = !subset.collapsed;
      renderSubsets();
    });
    // Update memory immediately on input
    if (!isCollapsed) {
      const updateSubset = () => {
        subset.image_dir = card.querySelector(".sub-image-dir").value;
        subset.num_repeats = safeInt(
          card.querySelector(".sub-num-repeats").value,
        );
        subset.keep_tokens = safeInt(
          card.querySelector(".sub-keep-tokens").value,
        );
        subset.caption_prefix = card.querySelector(".sub-caption-prefix").value;
        subset.caption_dropout_rate = safeFloat(
          card.querySelector(".sub-caption-dropout").value,
        );
        subset.caption_tag_dropout_rate = safeFloat(
          card.querySelector(".sub-tag-dropout").value,
        );
        subset.caption_dropout_every_n_epochs = safeInt(
          card.querySelector(".sub-dropout-every-n").value,
        );
        subset.shuffle_caption = card.querySelector(
          ".sub-shuffle-caption",
        ).checked;
        subset.flip_aug = card.querySelector(".sub-flip-aug").checked;
        subset.is_reg = card.querySelector(".sub-is-reg").checked;
        checkDirty();
      };
      card.querySelectorAll("input").forEach((input) => {
        input.addEventListener("input", updateSubset);
        if (input.type === "checkbox") {
          input.addEventListener("change", updateSubset);
        }
      });
      card
        .querySelector(".btn-open-dir")
        .addEventListener("click", async () => {
          const dir = subset.image_dir.trim();
          if (!dir) {
            showToast("请先填写目录路径");
            return;
          }
          const result = await api("/api/system/open-folder", {
            method: "POST",
            body: { path: dir },
          });
          if (result.error) {
            showToast("错误：" + result.error);
          }
        });
    }
    if (!isLastOne) {
      card
        .querySelector(".btn-delete-subset")
        .addEventListener("click", (e) => {
          e.stopPropagation(); // Don't trigger toggle
          deleteSubset(idx);
        });
    }
    container.appendChild(card);
  });
}
// ==========================================
//  Save
// ==========================================
async function saveJob() {
  if (!currentJob) return;
  const config = gatherConfig();
  const dataset = gatherDataset();
  // Prevent duplicate directories
  const subPaths = dataset.datasets[0].subsets
    .map((s) => s.image_dir.trim().toLowerCase())
    .filter((p) => p !== "");
  const uniquePaths = new Set(subPaths);
  if (uniquePaths.size !== subPaths.length) {
    showToast(
      "错误：检测到重复的图片目录，每个数据集子集必须使用不同的路径。",
    );
    return;
  }
  // XPU-webui BEGIN: 路径存在性检查（t-21 扩展需求④）——文件不存在时黄色警告，
  // 仍允许保存任务；训练发起时服务端另有校验兜底。
  const missingModelPaths = await checkModelBarPathsExist();
  if (missingModelPaths.length > 0) {
    showToast(
      `⚠ 警告：以下路径文件不存在（仍按原值保存）：${missingModelPaths.join("、")}`,
      "warn",
    );
  }
  // XPU-webui END
  // Save Config & Dataset
  await api(`/api/jobs/${currentJob}`, {
    method: "PUT",
    body: { config, dataset },
  });
  // XPU-webui BEGIN: 同步「最近一次使用值」记忆（t-21 扩展需求③）
  await saveModelBarMemory();
  // XPU-webui END
  // Save Prompts
  await savePrompts();
  // Update last saved state
  lastSavedConfig = JSON.parse(JSON.stringify(config));
  lastSavedDataset = JSON.parse(JSON.stringify(dataset));
  lastSavedPrompts = JSON.parse(JSON.stringify(currentPrompts));
  lastSavedNegativePrompt = $("global-negative-prompt").value;
  checkDirty();
  showToast("任务已保存");
}
function checkDirty() {
  if (!currentJob) return;
  const currentConfig = gatherConfig();
  const currentDataset = gatherDataset();
  // Deep compare
  const configChanged =
    JSON.stringify(currentConfig) !== JSON.stringify(lastSavedConfig);
  const datasetChanged =
    JSON.stringify(currentDataset) !== JSON.stringify(lastSavedDataset);
  const promptsChanged =
    JSON.stringify(currentPrompts) !== JSON.stringify(lastSavedPrompts);
  const negPromptChanged =
    ($("global-negative-prompt").value || "") !==
    (lastSavedNegativePrompt || "");
  isDirty =
    configChanged || datasetChanged || promptsChanged || negPromptChanged;
  if (isDirty) {
    $("btn-save").classList.remove("hidden");
    $("btn-discard").classList.remove("hidden");
  } else {
    $("btn-save").classList.add("hidden");
    $("btn-discard").classList.add("hidden");
  }
}
function discardChanges() {
  if (!currentJob || !isDirty) return;
  showConfirm(
    "放弃更改",
    "放弃所有未保存的更改，恢复到上次保存的状态？",
    () => {
      populateConfig(lastSavedConfig);
      populateDataset(lastSavedDataset);
      currentPrompts = JSON.parse(JSON.stringify(lastSavedPrompts));
      renderPrompts();
      isDirty = false;
      $("btn-save").classList.add("hidden");
      $("btn-discard").classList.add("hidden");
      showToast("已放弃更改");
    },
  );
}
// Show/hide microbatch option depending on step profile checkbox
$("cfg-step-profile").addEventListener("change", (e) => {
  $("cfg-profile-microbatch-group").style.display = e.target.checked ? "" : "none";
  if (!e.target.checked) $("cfg-profile-microbatch").checked = false;
});

// Show/hide LoRA-specific fields based on training type
function updateTrainingTypeUI(type) {
  const isLora = type === "lora";
  $("lora-config-section").classList.toggle("hidden", !isLora);
  $("fft-config-section").classList.toggle("hidden", isLora);
}
$("cfg-training-type").addEventListener("change", (e) => {
  updateTrainingTypeUI(e.target.value);
  checkDirty();
});

// Disable manual resume path when auto-resume is enabled
$("cfg-auto-resume").addEventListener("change", (e) => {
  $("cfg-resume").disabled = e.target.checked;
  if (e.target.checked) $("cfg-resume").value = "";
});

// Mark dirty on any input change
document.addEventListener("input", (e) => {
  if (e.target.closest(".tab-content") && e.target.closest(".tab-pane")) {
    checkDirty();
  }
});
// ==========================================
//  Prompts
// ==========================================
let currentPrompts = []; // Array of objects { text, w, h, s, l, d }
async function loadPrompts() {
  if (!currentJob) return;
  const data = await api(`/api/jobs/${currentJob}/prompts`);
  // Parse strings into objects
  currentPrompts = (data.prompts || []).map((line) => parsePromptLine(line));
  renderPrompts();
}
function parsePromptLine(line) {
  // Defaults
  const p = { text: "", w: 832, h: 1216, s: 20, l: 7.5, d: 1, skip: false };
  // Check if skipped
  if (line.trim().startsWith("#")) {
    p.skip = true;
    line = line.trim().substring(1).trim();
  }
  // Extract params
  const paramRegex = /\s+--([whdsl])\s+(\S+)/g;
  let match;
  while ((match = paramRegex.exec(line)) !== null) {
    const val = match[2];
    if (match[1] === "w") p.w = parseInt(val);
    if (match[1] === "h") p.h = parseInt(val);
    if (match[1] === "s") p.s = parseInt(val);
    if (match[1] === "d") p.d = parseInt(val);
    if (match[1] === "l") p.l = parseFloat(val);
  }
  // Extract text (strip out specific params and the negative prompt string)
  p.text = line
    .replace(/\s+--n\s+.*$/i, "") // Remove global negative prompt and everything after it
    .replace(/\s+--[whdsl]\s+\S+/gi, "") // Remove regular parameter flags
    .trim();
  return p;
}
function serializePrompt(p) {
  // Reconstruct line, ensuring no newlines break the backend parsing parser
  const safeText = p.text.replace(/[\r\n]+/g, " ").trim();
  let line = `${safeText} --w ${p.w} --h ${p.h} --s ${p.s} --d ${p.d} --l ${p.l}`;
  // Append global negative prompt without newlines
  const neg = $("global-negative-prompt")
    .value.replace(/[\r\n]+/g, " ")
    .trim();
  if (neg) {
    line += ` --n ${neg}`;
  }
  return p.skip ? `# ${line}` : line;
}
async function savePrompts() {
  // Filter out prompts that have no text before saving
  const validPrompts = currentPrompts.filter(
    (p) => p.text && p.text.trim().length > 0,
  );
  const lines = validPrompts.map(serializePrompt);
  await api(`/api/jobs/${currentJob}/prompts`, {
    method: "PUT",
    body: { prompts: lines },
  });
}
function renderPrompts() {
  const list = $("prompts-list");
  const empty = $("prompts-empty");
  if (currentPrompts.length === 0) {
    list.classList.add("hidden");
    empty.classList.remove("hidden");
    return;
  }
  empty.classList.add("hidden");
  list.classList.remove("hidden");
  list.innerHTML = "";
  currentPrompts.forEach((p, idx) => {
    const card = document.createElement("div");
    card.className = `prompt-card-edit${p.skip ? " skipped" : ""}`;
    card.innerHTML = `
            <div class="prompt-card-header">
                <label class="skip-label">
                    <input type="checkbox" class="p-skip" ${p.skip ? "checked" : ""}> 跳过
                </label>
            </div>
            <textarea class="p-text" rows="2" placeholder="输入提示词文本…">${escapeHtml(p.text)}</textarea>
            <div class="prompt-card-row">
                <div class="compact-input">
                    <label>W</label>
                    <input type="number" class="p-w" value="${p.w}" step="64">
                </div>
                <div class="compact-input">
                    <label>H</label>
                    <input type="number" class="p-h" value="${p.h}" step="64">
                </div>
                <div class="compact-input">
                    <label>步数</label>
                    <input type="number" class="p-s" value="${p.s}">
                </div>
                <div class="compact-input">
                    <label>引导系数</label>
                    <input type="number" class="p-l" value="${p.l}" step="0.5">
                </div>
                <div class="compact-input">
                    <label>种子</label>
                    <input type="number" class="p-d" value="${p.d}">
                </div>
                <button class="btn btn-ghost btn-sm btn-delete-prompt" title="删除">删除</button>
            </div>
        `;
    // Bind events
    const updateState = () => {
      p.skip = card.querySelector(".p-skip").checked;
      p.text = card.querySelector(".p-text").value;
      p.w = parseInt(card.querySelector(".p-w").value);
      p.h = parseInt(card.querySelector(".p-h").value);
      p.s = parseInt(card.querySelector(".p-s").value);
      p.l = parseFloat(card.querySelector(".p-l").value);
      p.d = parseInt(card.querySelector(".p-d").value);
      card.classList.toggle("skipped", p.skip);
      checkDirty();
    };
    const tx = card.querySelector(".p-text");
    const autoResize = () => {
      tx.style.height = "auto";
      tx.style.height = tx.scrollHeight + 2 + "px";
    };
    tx.addEventListener("input", autoResize);
    // Initial resize
    setTimeout(autoResize, 1);
    card.querySelectorAll("input, textarea").forEach((el) => {
      el.addEventListener("input", updateState);
    });
    card
      .querySelector(".btn-delete-prompt")
      .addEventListener("click", () => deletePrompt(idx));
    list.appendChild(card);
  });
}
function deletePrompt(idx) {
  currentPrompts.splice(idx, 1);
  renderPrompts();
  checkDirty();
}
function addPrompt() {
  // Get defaults from global bar
  const w = parseInt($("global-w").value) || 832;
  const h = parseInt($("global-h").value) || 1216;
  const s = parseInt($("global-s").value) || 28;
  const l = parseFloat($("global-l").value) || 3.5;
  let d = parseInt($("global-d").value);
  // If global seed is 0 or empty, randomize for the new prompt
  if (!d || d === 0) {
    d = Math.floor(Math.random() * 99999) + 1;
  }
  currentPrompts.push({ text: "", w, h, s, l, d, skip: false });
  renderPrompts();
  checkDirty();
}
function applyGlobalSettings() {
  const w = parseInt($("global-w").value);
  const h = parseInt($("global-h").value);
  const s = parseInt($("global-s").value);
  const l = parseFloat($("global-l").value);
  const d = parseInt($("global-d").value);
  currentPrompts.forEach((p) => {
    if (w) p.w = w;
    if (h) p.h = h;
    if (s) p.s = s;
    if (l) p.l = l;
    // Seed handling: 0 = random for each prompt, non-zero = apply same seed to all
    if (d === 0) {
      p.d = Math.floor(Math.random() * 99999) + 1; // Random seed 1-99999
    } else if (d) {
      p.d = d;
    }
  });
  renderPrompts();
  renderPrompts();
  checkDirty();
  showToast(
    d === 0
      ? "已为所有提示词应用随机种子"
      : "已将全局设置应用到所有提示词",
  );
}
// === Prompt Tab Persistence ===
function savePromptTransientSettings() {
  if (!currentJob) return;
  const settings = {
    lora_mul: $("gen-lora-mul").value,
    keep_loaded: $("chk-keep-loaded").checked,
    flash_attn: $("gen-flash-attn").checked,
    sage_attn: $("gen-sage-attn").checked,
    global_w: $("global-w").value,
    global_h: $("global-h").value,
    global_s: $("global-s").value,
    global_l: $("global-l").value,
    global_d: $("global-d").value,
    selected_lora: $("gen-lora-select").value,
    negative_prompt: $("global-negative-prompt").value,
    gen_gpu_ids: getSelectedGenGPUs(),
    gen_multi_gpu_mode: $("gen-multi-gpu-mode").value,
  };
  localStorage.setItem(
    `prompt_transient_${currentJob}`,
    JSON.stringify(settings),
  );
}
function loadPromptTransientSettings() {
  if (!currentJob) return;
  const data = localStorage.getItem(`prompt_transient_${currentJob}`);
  if (!data) return;
  try {
    const settings = JSON.parse(data);
    if (settings.lora_mul !== undefined)
      $("gen-lora-mul").value = settings.lora_mul;
    if (settings.keep_loaded !== undefined)
      $("chk-keep-loaded").checked = settings.keep_loaded;
    if (settings.flash_attn !== undefined)
      $("gen-flash-attn").checked = settings.flash_attn;
    if (settings.sage_attn !== undefined)
      $("gen-sage-attn").checked = settings.sage_attn;
    if (settings.global_w !== undefined)
      $("global-w").value = settings.global_w;
    if (settings.global_h !== undefined)
      $("global-h").value = settings.global_h;
    if (settings.global_s !== undefined)
      $("global-s").value = settings.global_s;
    if (settings.global_l !== undefined)
      $("global-l").value = settings.global_l;
    if (settings.global_d !== undefined)
      $("global-d").value = settings.global_d;
    if (settings.negative_prompt !== undefined)
      $("global-negative-prompt").value = settings.negative_prompt;
    // Restore gen GPU selection
    if (settings.gen_gpu_ids !== undefined) {
      restoreGenGPUSelection(settings.gen_gpu_ids);
    }
    if (settings.gen_multi_gpu_mode !== undefined) {
      $("gen-multi-gpu-mode").value = settings.gen_multi_gpu_mode;
    }
    // selected_lora is handled in loadCheckpoints
  } catch (e) { }
}
// ==========================================
//  Console
// ==========================================
function appendConsole(text) {
  if (!text) return;
  if (consoleOutput.textContent.startsWith("等待")) {
    consoleOutput.textContent = "";
  }
  const wasNearBottom =
    consoleOutput.scrollHeight -
    consoleOutput.scrollTop -
    consoleOutput.clientHeight <
    100;
  // Standard Terminal logic: \r overwrites the CURRENT line.
  // We split current content and process the last line surgically.
  let fullText = consoleOutput.textContent + text;
  if (fullText.includes("\r")) {
    const lines = fullText.split("\n");
    const lastLine = lines[lines.length - 1];
    if (lastLine.includes("\r")) {
      const parts = lastLine.split("\r");
      let processedLine = "";
      for (let i = 0; i < parts.length; i++) {
        // If there is content after this \r, it overwrites what was before it.
        // If this is the very last part of the string, we keep it.
        if (i === parts.length - 1) {
          processedLine += parts[i];
        } else if (parts[i + 1].length > 0) {
          processedLine = ""; // Overwrite triggered by following content
        } else {
          processedLine = parts[i]; // Keep until something actually follows the \r
        }
      }
      lines[lines.length - 1] = processedLine;
      fullText = lines.join("\n");
    }
  }
  consoleOutput.textContent = fullText;
  if (wasNearBottom) {
    consoleOutput.scrollTop = consoleOutput.scrollHeight;
  }
}
// ==========================================
//  XPU-webui: 打标（t-22）——批量打标表单 + 进度 + 实时日志
// ==========================================
const captionConsoleEl = $("caption-console");
let captionWsLive = false;        // WS 打标频道是否在线（断开时轮询兜底接管日志）
let captionRunning = false;       // 打标进行中
let captionTrainingRunning = false; // 服务端权威：任意任务训练中（GPU 互斥）
let captionJobRunning = false;    // 当前任务训练中（updateRunningState 维护）
let captionSeenTotal = 0;         // 轮询日志兜底用：已渲染行数
let captionResyncPending = false; // WS 重连后第一条消息 = 全量缓冲，替换而非追加
let captionTickBusy = false;

// 与 appendConsole 同一套终端语义（\r 覆盖当前行），作用于打标日志区
function appendCaptionConsole(text) {
  if (!text) return;
  if (captionConsoleEl.textContent.startsWith("等待")) {
    captionConsoleEl.textContent = "";
  }
  const wasNearBottom =
    captionConsoleEl.scrollHeight -
    captionConsoleEl.scrollTop -
    captionConsoleEl.clientHeight <
    100;
  let fullText = captionConsoleEl.textContent + text;
  if (fullText.includes("\r")) {
    const lines = fullText.split("\n");
    const lastLine = lines[lines.length - 1];
    if (lastLine.includes("\r")) {
      const parts = lastLine.split("\r");
      let processedLine = "";
      for (let i = 0; i < parts.length; i++) {
        if (i === parts.length - 1) {
          processedLine += parts[i];
        } else if (parts[i + 1].length > 0) {
          processedLine = "";
        } else {
          processedLine = parts[i];
        }
      }
      lines[lines.length - 1] = processedLine;
      fullText = lines.join("\n");
    }
  }
  captionConsoleEl.textContent = fullText;
  if (wasNearBottom) {
    captionConsoleEl.scrollTop = captionConsoleEl.scrollHeight;
  }
}

function updateCaptionProgress(progress, stats) {
  const total = progress && progress.total != null ? progress.total : 0;
  const done = progress && progress.done ? progress.done : 0;
  const textEl = $("caption-progress-text");
  if (textEl) textEl.textContent = `${done} / ${total}`;
  const bar = $("caption-progress-bar");
  if (bar) {
    const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
    bar.style.width = pct + "%";
  }
  const statsEl = $("caption-stats");
  if (statsEl) {
    if (stats) {
      statsEl.textContent = stats;
      statsEl.classList.remove("hidden");
    }
  }
}

function updateCaptionThresholdVisibility() {
  // SDXL 英文 tag 走 WD14，才有标签阈值；Anima 自然语言不需要
  const styleRadio = document.querySelector('input[name="caption-style"]:checked');
  const group = $("caption-threshold-group");
  const isSdxl = (styleRadio ? styleRadio.value : "anima") === "sdxl";
  if (group) group.classList.toggle("hidden", !isSdxl);
}

function setCaptionStateUI(state) {
  const pill = $("caption-state");
  if (pill) pill.textContent = state === "running" ? "运行中" : state === "stopping" ? "正在停止" : "未运行";
  const start = $("btn-caption-start");
  const stop = $("btn-caption-stop");
  if (start) start.classList.toggle("hidden", state !== "idle");
  if (stop) stop.classList.toggle("hidden", state === "idle");
}

function updateCaptionControlsLock() {
  // 训练（任意任务）或打标运行中：打标表单锁定；打标运行中：训练按钮锁定（GPU 互斥）
  const lock = captionRunning || captionTrainingRunning || captionJobRunning;
  ["caption-image-dir", "caption-trigger", "caption-out-dir", "caption-overwrite", "caption-threshold"].forEach((id) => {
    const el = $(id);
    if (el) el.disabled = lock;
  });
  document.querySelectorAll('input[name="caption-style"]').forEach((r) => {
    r.disabled = lock;
  });
  const browse = $("btn-caption-browse");
  if (browse) browse.disabled = lock;
  const start = $("btn-caption-start");
  if (start) start.disabled = lock && !captionRunning;
  const run = $("btn-run");
  if (run) {
    run.disabled = captionRunning || captionTrainingRunning;
    run.title = captionRunning || captionTrainingRunning ? "打标运行中，训练已锁定（GPU 互斥）" : "";
  }
}

function handleCaptionWS(msg) {
  if (msg.type === "log") {
    if (captionResyncPending) {
      // 重连后的全量缓冲：替换本地日志
      captionConsoleEl.textContent = msg.data || "";
      captionResyncPending = false;
      captionConsoleEl.scrollTop = captionConsoleEl.scrollHeight;
      return;
    }
    appendCaptionConsole(msg.data);
    return;
  }
  if (msg.type === "status") {
    if (msg.data === "running" && !captionRunning) {
      if (captionConsoleEl.textContent.startsWith("等待")) captionConsoleEl.textContent = "";
    }
    captionRunning = msg.data === "running";
    setCaptionStateUI(msg.data);
    updateCaptionControlsLock();
  }
}

// 500ms 轮询：状态/进度/统计同步 + WS 断线时的日志兜底（选实现更稳的：WS 主通道 + 轮询兜底）
async function captionTick() {
  if (captionTickBusy) return;
  captionTickBusy = true;
  try {
    const st = await api("/api/caption/status");
    captionTrainingRunning = !!st.anyTrainingRunning;
    captionRunning = !!st.running || st.state === "stopping";
    setCaptionStateUI(st.state === "stopping" ? "stopping" : st.running ? "running" : "idle");
    updateCaptionProgress(st.progress, st.stats);
    if (!captionWsLive && st.totalLines > 0 && st.totalLines !== captionSeenTotal) {
      // WS 断开：用服务端日志尾部兜底（totalLines 回退 = 缓冲重置，清空重建）
      if (st.totalLines < captionSeenTotal) captionConsoleEl.textContent = "";
      if (st.lines && st.lines.length > 0) {
        appendCaptionConsole(st.lines.join("\n") + "\n");
      }
    }
    captionSeenTotal = st.totalLines;
    updateCaptionControlsLock();
  } catch (e) { /* 服务未就绪时静默 */ }
  captionTickBusy = false;
}

async function captionStart() {
  const imageDir = $("caption-image-dir").value.trim();
  if (!imageDir) {
    showToast("请先填写图片目录", "warn");
    return;
  }
  const styleRadio = document.querySelector('input[name="caption-style"]:checked');
  const payload = {
    image_dir: imageDir,
    trigger: $("caption-trigger").value.trim(),
    style: styleRadio ? styleRadio.value : "anima",
    overwrite: $("caption-overwrite").checked,
    out: $("caption-out-dir").value.trim(),
    threshold: parseFloat($("caption-threshold").value),
  };
  try {
    await api("/api/caption/start", { method: "POST", body: payload });
    captionRunning = true;
    setCaptionStateUI("running");
    captionConsoleEl.textContent = "";
    updateCaptionProgress({ done: 0, total: null }, null);
    updateCaptionControlsLock();
    showToast("打标已开始");
  } catch (err) {
    alert(err.message);
  }
}

function captionStopConfirm() {
  showConfirm(
    "停止打标",
    "确定停止当前打标吗？已生成的 .txt 会保留，下次打标默认从断点继续。",
    async () => {
      try {
        await api("/api/caption/stop", { method: "POST" });
        showToast("正在停止打标…");
      } catch (err) {
        alert(err.message);
      }
    },
  );
}

// 目录选择器（复用路径选择器的「目录扫描 + 手动输入」双通道模式，面向图片目录）
function openDirPicker(spec) {
  if (document.getElementById("dir-picker-overlay")) return;
  const overlay = document.createElement("div");
  overlay.id = "dir-picker-overlay";
  overlay.style.cssText =
    "position:fixed;inset:0;background:rgba(0,0,0,0.45);z-index:250;display:flex;align-items:center;justify-content:center;";
  const box = document.createElement("div");
  box.style.cssText =
    "width:min(600px,92vw);max-height:72vh;overflow:auto;padding:18px;border-radius:12px;background:var(--bg-elevated,var(--bg-secondary,#1c1c1e));border:0.5px solid var(--separator,rgba(255,255,255,0.14));color:var(--text-primary,#fff);";
  const title = document.createElement("div");
  title.textContent = spec.title || "选择目录";
  title.style.cssText = "font-weight:600;font-size:16px;margin-bottom:6px;";
  const dirLine = document.createElement("div");
  dirLine.style.cssText =
    "font-size:12px;color:var(--label-2,#999);margin-bottom:10px;word-break:break-all;";
  const list = document.createElement("div");
  list.style.cssText = "display:flex;flex-direction:column;gap:4px;margin-bottom:12px;";
  const manualRow = document.createElement("div");
  manualRow.style.cssText = "display:flex;gap:8px;";
  const manualInput = document.createElement("input");
  manualInput.type = "text";
  manualInput.placeholder = "或手动输入目录完整路径…";
  manualInput.value = spec.current || "";
  manualInput.style.cssText =
    "flex:1;padding:8px 10px;background:var(--fill-field,#2a2a2c);border:0.5px solid var(--separator,rgba(255,255,255,0.14));border-radius:8px;color:var(--text-primary,#fff);font-size:13px;";
  const apply = (v) => {
    const trimmed = String(v || "").trim().replace(/^['"]+|['"]+$/g, "");
    if (!trimmed) return;
    if (overlay.parentNode) overlay.parentNode.removeChild(overlay);
    if (spec.onPick) spec.onPick(trimmed);
  };
  const manualBtn = document.createElement("button");
  manualBtn.type = "button";
  manualBtn.className = "btn btn-secondary btn-sm";
  manualBtn.textContent = "使用此路径";
  manualBtn.addEventListener("click", () => apply(manualInput.value));
  manualRow.appendChild(manualInput);
  manualRow.appendChild(manualBtn);
  const footer = document.createElement("div");
  footer.style.cssText = "display:flex;justify-content:space-between;margin-top:10px;";
  const footerLeft = document.createElement("div");
  const useCurrentBtn = document.createElement("button");
  useCurrentBtn.type = "button";
  useCurrentBtn.className = "btn btn-secondary btn-sm";
  useCurrentBtn.textContent = "使用当前目录";
  useCurrentBtn.addEventListener("click", () => apply(currentDir || manualInput.value));
  footerLeft.appendChild(useCurrentBtn);
  const footerRight = document.createElement("div");
  const cancelBtn = document.createElement("button");
  cancelBtn.type = "button";
  cancelBtn.className = "btn btn-ghost btn-sm";
  cancelBtn.textContent = "取消";
  cancelBtn.addEventListener("click", () => {
    if (overlay.parentNode) overlay.parentNode.removeChild(overlay);
  });
  footerRight.appendChild(cancelBtn);
  footer.appendChild(footerLeft);
  footer.appendChild(footerRight);
  box.appendChild(title);
  box.appendChild(dirLine);
  box.appendChild(list);
  box.appendChild(manualRow);
  box.appendChild(footer);
  overlay.appendChild(box);
  overlay.addEventListener("click", (e) => {
    if (e.target === overlay && overlay.parentNode) overlay.parentNode.removeChild(overlay);
  });
  document.body.appendChild(overlay);
  let currentDir = spec.current || "";
  const render = (dir) => {
    list.textContent = "";
    dirLine.textContent = `扫描目录：${dir || "（默认 datasets）"}`;
    api(`/api/caption/dirs?path=${encodeURIComponent(dir || "")}`)
      .then((data) => {
        currentDir = (data && data.dir) || "";
        dirLine.textContent = `扫描目录：${currentDir}${data && data.exists ? "" : "（目录不可访问）"}`;
        const entries = (data && data.entries) || [];
        if (entries.length === 0) {
          const empty = document.createElement("div");
          empty.textContent = "该目录下没有子目录，可直接「使用当前目录」或手动输入完整路径。";
          empty.style.cssText = "font-size:13px;color:var(--label-2,#999);";
          list.appendChild(empty);
        }
        entries.forEach((e) => {
          const row = document.createElement("div");
          row.style.cssText = "display:flex;gap:6px;align-items:stretch;";
          const pick = document.createElement("button");
          pick.type = "button";
          pick.textContent = e.name + (e.imageCount > 0 ? `（${e.imageCount} 张图）` : "（无图片）");
          pick.title = e.path;
          pick.style.cssText =
            "flex:1;text-align:left;padding:8px 10px;border-radius:8px;border:0.5px solid var(--separator,rgba(255,255,255,0.14));background:var(--fill-field,#2a2a2c);color:var(--text-primary,#fff);font-size:13px;cursor:pointer;word-break:break-all;";
          pick.addEventListener("click", () => apply(e.path));
          const enter = document.createElement("button");
          enter.type = "button";
          enter.textContent = "打开";
          enter.title = `进入 ${e.name}`;
          enter.style.cssText =
            "padding:8px 12px;border-radius:8px;border:0.5px solid var(--separator,rgba(255,255,255,0.14));background:transparent;color:var(--label-2,#999);font-size:13px;cursor:pointer;";
          enter.addEventListener("click", () => render(e.path));
          row.appendChild(pick);
          row.appendChild(enter);
          list.appendChild(row);
        });
        if (data && data.parent) {
          const up = document.createElement("button");
          up.type = "button";
          up.textContent = "返回上一级";
          up.style.cssText =
            "padding:6px 10px;border-radius:8px;border:0.5px dashed var(--separator,rgba(255,255,255,0.14));background:transparent;color:var(--label-2,#999);font-size:12px;cursor:pointer;";
          up.addEventListener("click", () => render(data.parent));
          list.appendChild(up);
        }
      })
      .catch(() => {
        dirLine.textContent = "目录扫描失败，可手动输入完整路径。";
      });
  };
  render(spec.current || "");
}
function browseCaptionImageDir() {
  const input = $("caption-image-dir");
  if (!input || input.disabled) return;
  openDirPicker({
    title: "选择图片目录",
    current: input.value || "",
    onPick: (v) => {
      input.value = v;
    },
  });
}
// XPU-webui END
// ==========================================
//  Samples
// ==========================================
async function loadCheckpoints() {
  if (!currentJob) return;
  const jobAtStart = currentJob;
  const files = await api(`/api/jobs/${currentJob}/checkpoints`);
  if (currentJob !== jobAtStart) return; // job changed while fetching
  const select = $("gen-lora-select");
  // Save current selection
  const currentVal = select.value;
  select.innerHTML = '<option value="">基础模型（无 LoRA）</option>';
  files.forEach((f) => {
    const opt = document.createElement("option");
    opt.value = f.path;
    opt.textContent = `${f.name} (${new Date(f.mtime).toLocaleString()})`;
    select.appendChild(opt);
  });
  // Restore selection if exists
  const data = localStorage.getItem(`prompt_transient_${currentJob}`);
  let savedLora = null;
  if (data) {
    try {
      savedLora = JSON.parse(data).selected_lora;
    } catch (e) { }
  }
  const valToRestore = currentVal || savedLora;
  if (
    valToRestore &&
    Array.from(select.options).some((o) => o.value === valToRestore)
  ) {
    select.value = valToRestore;
  }
}
// Sample State
let sampleState = {
  selectedPaths: new Set(),
  lastSelectedPath: null,
  groups: {}, // enum -> [images]
  allImages: [], // flat list for index lookup
  isExplicitMultiSelect: false,
};
async function loadSamples(isUpdate = false) {
  if (!currentJob) return;
  const images = await api(`/api/jobs/${currentJob}/samples`);
  const container = $("samples-grid");
  const empty = $("samples-empty");
  if (!images || images.length === 0) {
    if (!isUpdate) {
      container.classList.add("hidden");
      empty.classList.remove("hidden");
    }
    return;
  }
  empty.classList.add("hidden");
  container.classList.remove("hidden");
  // Load manual order from localStorage
  const savedOrder = loadManualOrder();
  const orderMap = new Map();
  if (savedOrder) {
    savedOrder.forEach((item, index) => {
      orderMap.set(item.path, { group: item.group, index: index });
    });
  }
  // 1. Group Images
  const groups = {};
  images.forEach((img) => {
    let groupKey;
    if (orderMap.has(img.path)) {
      groupKey = orderMap.get(img.path).group;
    } else {
      const match = img.name.match(/_(\d{2,})_\d{14}/);
      groupKey = match ? match[1] : "default";
    }
    if (!groups[groupKey]) groups[groupKey] = [];
    groups[groupKey].push(img);
  });
  sampleState.groups = groups;
  sampleState.allImages = images;
  // 2. Render Groups
  container.innerHTML = "";
  const sortedGroupKeys = Object.keys(groups).sort((a, b) => {
    if (a === "default") return 1;
    if (b === "default") return -1;
    return parseInt(a) - parseInt(b);
  });
  sortedGroupKeys.forEach((key) => {
    const groupDiv = document.createElement("div");
    groupDiv.className = "sample-group";
    groupDiv.dataset.group = key;
    const header = document.createElement("div");
    header.className = "group-header";
    header.textContent =
      key === "default" ? "未分组" : `提示词 ${parseInt(key) + 1}`;
    const gridDiv = document.createElement("div");
    gridDiv.className = "group-grid";
    gridDiv.addEventListener("dragover", handleDragOver);
    gridDiv.addEventListener("drop", handleDrop);
    // Sort images in group.
    // If they have a saved index, use it. Otherwise, use mtime (newest first).
    groups[key].sort((a, b) => {
      const orderA = orderMap.get(a.path);
      const orderB = orderMap.get(b.path);
      if (orderA && orderB) return orderA.index - orderB.index;
      if (orderA) return 1; // Saved items come after new items?
      if (orderB) return -1;
      return b.mtime - a.mtime; // Default newest first for items without saved order
    });
    groups[key].forEach((img) => {
      createSampleCard(img, gridDiv);
    });
    groupDiv.appendChild(header);
    groupDiv.appendChild(gridDiv);
    container.appendChild(groupDiv);
  });
  if (!window._samplesInitialized) {
    initSampleInteractions();
    window._samplesInitialized = true;
  }
  updateSelectionVisuals();
}
function saveManualOrder() {
  if (!currentJob) return;
  const order = [];
  document.querySelectorAll(".sample-group").forEach((group) => {
    const groupKey = group.dataset.group;
    group.querySelectorAll(".sample-card").forEach((card) => {
      order.push({
        path: card.dataset.path,
        group: groupKey,
      });
    });
  });
  localStorage.setItem(`sample_order_${currentJob}`, JSON.stringify(order));
}
function loadManualOrder() {
  if (!currentJob) return null;
  const data = localStorage.getItem(`sample_order_${currentJob}`);
  try {
    return data ? JSON.parse(data) : null;
  } catch (e) {
    return null;
  }
}
function createSampleCard(img, container) {
  const card = document.createElement("div");
  card.className = "sample-card";
  card.draggable = true;
  card.dataset.path = img.path;
  card.dataset.name = img.name;
  card.dataset.mtime = img.mtime; // for sorting reference
  // Check selection state
  if (sampleState.selectedPaths.has(img.path)) {
    card.classList.add("selected");
  }
  card.innerHTML = `
        <img src="${img.path}" alt="${escapeHtml(img.name)}" loading="lazy" draggable="false">
        <div class="sample-name">${escapeHtml(img.name)}</div>
        <button class="btn-delete-card" title="删除图片">删除</button>
    `;
  // Delete Card Logic
  card.querySelector(".btn-delete-card").addEventListener("click", (e) => {
    e.stopPropagation(); // Don't trigger selection/lightbox
    showConfirm("删除图片", `确定删除「${img.name}」吗？`, () => {
      deleteSamples([img.path]);
    });
  });
  // Click Selection Logic (Selection + Open Lightbox)
  card.addEventListener("click", (e) => handleSampleClick(e, img, card));
  // Drag Events
  card.addEventListener("dragstart", handleDragStart);
  card.addEventListener("dragover", handleDragOver);
  card.addEventListener("drop", handleDrop);
  card.addEventListener("dragenter", (e) => e.preventDefault());
  container.appendChild(card);
}
// ==========================================
//  Sample Interactions
// ==========================================
// ==========================================
//  Box Selection (Rubber Band)
// ==========================================
let boxSelection = {
  isSelecting: false,
  startX: 0,
  startY: 0,
  element: null,
};
function initSampleInteractions() {
  // Keyboard Navigation
  document.addEventListener("keydown", handleGlobalKeydown);
  // Batch Delete Button
  const btnDelete = $("btn-delete-selected");
  if (btnDelete) {
    btnDelete.addEventListener("click", () => {
      const count = sampleState.selectedPaths.size;
      if (count > 0) {
        showConfirm(
          "批量删除图片",
          `确定删除选中的 ${count} 张图片吗？`,
          () => {
            deleteSamples(Array.from(sampleState.selectedPaths));
          },
        );
      }
    });
  }
  // Box Selection Listeners (on container)
  const container = $("samples-grid"); // This might be hidden initially?
  // We can attach to document or a wrapper.
  // Attaching to 'samples-grid' is safest if it exists.
  if (container) {
    container.addEventListener("mousedown", handleBoxStart);
  }
  document.addEventListener("mousemove", handleBoxMove);
  document.addEventListener("mouseup", handleBoxEnd);
}
function handleBoxStart(e) {
  if (e.target.closest(".sample-card")) return;
  if (e.button !== 0) return;
  boxSelection.isSelecting = true;
  sampleState.isExplicitMultiSelect = true;
  boxSelection.startX = e.pageX;
  boxSelection.startY = e.pageY;
  // Create selection box element
  if (!boxSelection.element) {
    const el = document.createElement("div");
    el.className = "selection-box";
    document.body.appendChild(el);
    boxSelection.element = el;
  }
  const el = boxSelection.element;
  el.style.left = e.pageX + "px";
  el.style.top = e.pageY + "px";
  el.style.width = "0px";
  el.style.height = "0px";
  el.style.display = "block";
  if (!e.ctrlKey && !e.shiftKey) {
    clearSelection();
  }
}
function handleBoxMove(e) {
  if (!boxSelection.isSelecting) return;
  e.preventDefault(); // Stop text selection
  const currentX = e.pageX;
  const currentY = e.pageY;
  const minX = Math.min(boxSelection.startX, currentX);
  const maxX = Math.max(boxSelection.startX, currentX);
  const minY = Math.min(boxSelection.startY, currentY);
  const maxY = Math.max(boxSelection.startY, currentY);
  const el = boxSelection.element;
  el.style.left = minX + "px";
  el.style.top = minY + "px";
  el.style.width = maxX - minX + "px";
  el.style.height = maxY - minY + "px";
  // Update selection in real-time
  updateBoxSelection(minX, minY, maxX, maxY, e.ctrlKey);
}
function handleBoxEnd(e) {
  if (!boxSelection.isSelecting) return;
  boxSelection.isSelecting = false;
  if (boxSelection.element) {
    boxSelection.element.style.display = "none";
  }
}
function updateBoxSelection(x1, y1, x2, y2, isCtrl) {
  const cards = document.querySelectorAll(".sample-card");
  cards.forEach((card) => {
    const rect = card.getBoundingClientRect();
    // Get card coordinates relative to page (since box uses pageX/Y)
    const cardX1 = rect.left + window.scrollX;
    const cardY1 = rect.top + window.scrollY;
    const cardX2 = cardX1 + rect.width;
    const cardY2 = cardY1 + rect.height;
    // Check intersection
    const isOverlapping = !(
      cardX1 > x2 ||
      cardX2 < x1 ||
      cardY1 > y2 ||
      cardY2 < y1
    );
    if (isOverlapping) {
      sampleState.selectedPaths.add(card.dataset.path);
    } else if (!isCtrl) {
      // If not holding Ctrl, box selection is "set" logic, but real-time clearing
      // of things outside box is tricky if we started with a selection.
      // Simplified: Box Selection ADDS to selection during drag.
      // If we want "Select ONLY these", we cleared at start.
      // Scaling back: Standard behavior is Additive if Box touches.
      // To be strict:
      // If we cleared at start, then sampleState contains only what is currently overlapping.
      // But we need to NOT delete things we just added in this drag session if we shrink box.
      // This requires "initialSelection" state. Too complex for raw JS in one function.
      // CURRENT LOGIC: additive only during move.
      // If user shrinks box, items stay selected. (Minor UX quirk but acceptable).
    }
  });
  updateSelectionVisuals();
}
function handleSampleClick(e, img, card) {
  // Lightbox triggers on double click or specific action?
  // User request: "arrow keys to move... even if user is open a specific image"
  // Standard UI: Click = Select, Double Click = Open?
  // Or Click = Open?
  // Plan: Click = Select. Double Click = Lightbox.
  // If modifier keys are used, strictly selection.
  // BUT user said "open a specific image", implying lightbox.
  // Let's implement: Click selects. Double click opens.
  // Also, if you just click and no modifiers, maybe open?
  // "select multiple images then they can drag" -> implies single click might select.
  // Hybrid approach:
  // Simple Click: Selects (and clears others)
  // Ctrl+Click: Toggles
  // Shift+Click: Range
  // Double Click: Open Lightbox
  if (e.ctrlKey || e.metaKey) {
    sampleState.isExplicitMultiSelect = true;
    toggleSelection(img.path);
  } else if (e.shiftKey) {
    sampleState.isExplicitMultiSelect = true;
    selectRange(img.path);
  } else {
    // Simple click: Select and Open Lightbox
    sampleState.isExplicitMultiSelect = false;
    selectSingle(img.path);
    openLightbox(img.path, img.name);
  }
  sampleState.lastSelectedPath = img.path;
}
// Better to attach dblclick to card in createSampleCard, adding it here implies logic change
// Lets add logic in createSampleCard wrapper
// (Modified createSampleCard above needs dblclick listener)
function selectSingle(path) {
  sampleState.selectedPaths.clear();
  sampleState.selectedPaths.add(path);
  updateSelectionVisuals();
}
function toggleSelection(path) {
  if (sampleState.selectedPaths.has(path)) {
    sampleState.selectedPaths.delete(path);
  } else {
    sampleState.selectedPaths.add(path);
  }
  updateSelectionVisuals();
}
function selectRange(targetPath) {
  if (!sampleState.lastSelectedPath) {
    selectSingle(targetPath);
    return;
  }
  // Find indices in the flattened visual list
  // To do this right, we need the current visual DOM order
  const allCards = Array.from(document.querySelectorAll(".sample-card"));
  const startIdx = allCards.findIndex(
    (c) => c.dataset.path === sampleState.lastSelectedPath,
  );
  const endIdx = allCards.findIndex((c) => c.dataset.path === targetPath);
  if (startIdx === -1 || endIdx === -1) return;
  const [min, max] = [Math.min(startIdx, endIdx), Math.max(startIdx, endIdx)];
  // Add range
  // If ctrl not held, clear others? Standard behavior is usually yes for Shift-click
  // But lets keep it additive for now or clear?
  // Windows Explorer: Shift-click clears previous selection (except anchor)
  // Let's clear for simplicity.
  sampleState.selectedPaths.clear();
  for (let i = min; i <= max; i++) {
    sampleState.selectedPaths.add(allCards[i].dataset.path);
  }
  updateSelectionVisuals();
}
function updateSelectionVisuals() {
  const isMultiRoot =
    sampleState.selectedPaths.size > 1 || sampleState.isExplicitMultiSelect;
  const count = sampleState.selectedPaths.size;
  // Batch delete button
  const btnDelete = $("btn-delete-selected");
  if (btnDelete) {
    if (count > 0) {
      btnDelete.classList.remove("hidden");
      btnDelete.textContent = `删除 (${count})`;
    } else {
      btnDelete.classList.add("hidden");
    }
  }
  // Toggle multi-select mode on all grids
  document.querySelectorAll(".group-grid").forEach((grid) => {
    grid.classList.toggle("multi-select-mode", isMultiRoot);
  });
  document.querySelectorAll(".sample-card").forEach((card) => {
    if (sampleState.selectedPaths.has(card.dataset.path)) {
      card.classList.add("selected");
    } else {
      card.classList.remove("selected");
    }
  });
}
function clearSelection() {
  sampleState.selectedPaths.clear();
  updateSelectionVisuals();
}
// Drag and Drop Logic
function handleDragStart(e) {
  const path = e.target.closest(".sample-card").dataset.path;
  // If dragging an unselected item, select it first
  if (!sampleState.selectedPaths.has(path)) {
    selectSingle(path);
  }
  e.dataTransfer.setData(
    "text/plain",
    JSON.stringify(Array.from(sampleState.selectedPaths)),
  );
  e.dataTransfer.effectAllowed = "move";
  e.target.closest(".sample-card").classList.add("dragging");
}
function handleDragOver(e) {
  e.preventDefault();
  e.dataTransfer.dropEffect = "move";
  // Remove existing drag indicators
  document
    .querySelectorAll(".drag-over-left, .drag-over-right, .drag-over-grid")
    .forEach((el) => {
      el.classList.remove(
        "drag-over-left",
        "drag-over-right",
        "drag-over-grid",
      );
    });
  const targetCard = e.target.closest(".sample-card");
  const targetGrid = e.target.closest(".group-grid");
  if (targetCard) {
    const rect = targetCard.getBoundingClientRect();
    const relX = e.clientX - rect.left;
    if (relX < rect.width / 2) {
      targetCard.classList.add("drag-over-left");
    } else {
      targetCard.classList.add("drag-over-right");
    }
  } else if (targetGrid) {
    // Visual feedback for dropping into the grid background
    targetGrid.classList.add("drag-over-grid");
  }
}
function handleDrop(e) {
  e.preventDefault();
  document
    .querySelectorAll(".drag-over-left, .drag-over-right, .drag-over-grid")
    .forEach((el) => {
      el.classList.remove(
        "drag-over-left",
        "drag-over-right",
        "drag-over-grid",
      );
    });
  const targetCard = e.target.closest(".sample-card");
  const targetGrid = e.target.closest(".group-grid");
  if (!targetGrid) return;
  try {
    const paths = JSON.parse(e.dataTransfer.getData("text/plain"));
    const allCards = Array.from(document.querySelectorAll(".sample-card"));
    const cardsToMove = allCards.filter((c) => paths.includes(c.dataset.path));
    if (targetCard) {
      const rect = targetCard.getBoundingClientRect();
      const relX = e.clientX - rect.left;
      const insertBefore = relX < rect.width / 2;
      cardsToMove.forEach((card) => {
        if (insertBefore) {
          targetGrid.insertBefore(card, targetCard);
        } else {
          targetGrid.insertBefore(card, targetCard.nextSibling);
        }
      });
    } else {
      // Drop in grid background -> Append to end
      cardsToMove.forEach((card) => {
        targetGrid.appendChild(card);
      });
    }
    cardsToMove.forEach((card) => card.classList.remove("dragging"));
    // Save the new state permanently
    saveManualOrder();
  } catch (err) {
    console.error("Drop error", err);
  }
}
// Keyboard Navigation & Lightbox
function handleGlobalKeydown(e) {
  // Lightbox navigation
  const lightbox = document.querySelector(".lightbox");
  if (lightbox) {
    const currentSrc = lightbox.querySelector("img").getAttribute("src");
    handleLightboxNavigation(e, currentSrc, lightbox);
    return;
  }
  // Grid navigation (Arrow Keys)
  // Only if focus is not in an input
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  if (e.key.startsWith("Arrow")) {
    e.preventDefault();
    navigateGrid(e.key, e.ctrlKey);
  }
  if (e.key === "Enter") {
    const selected = Array.from(sampleState.selectedPaths);
    if (selected.length === 1) {
      const card = document.querySelector(
        `.sample-card[data-path="${selected[0]}"]`,
      );
      openLightbox(selected[0], card ? card.dataset.name : "");
    }
  }
}
// Navigation Helper
function calculateNextIndex(allCards, currentIdx, direction) {
  if (currentIdx === -1) return 0;
  let nextIdx = currentIdx;
  if (direction === "ArrowRight")
    nextIdx = Math.min(currentIdx + 1, allCards.length - 1);
  if (direction === "ArrowLeft") nextIdx = Math.max(currentIdx - 1, 0);
  if (direction === "ArrowUp" || direction === "ArrowDown") {
    const currentRect = allCards[currentIdx].getBoundingClientRect();
    const currentCenter = currentRect.left + currentRect.width / 2;
    const currentY = currentRect.top + currentRect.height / 2;
    let bestDist = Infinity;
    let bestCandidate = -1;
    allCards.forEach((c, i) => {
      if (i === currentIdx) return;
      const r = c.getBoundingClientRect();
      const y = r.top + r.height / 2;
      const x = r.left + r.width / 2;
      // Metric: Minimize vertical dist first, then horizontal.
      const distV = Math.abs(y - currentY);
      const distH = Math.abs(x - currentCenter);
      const score = distV * 2 + distH;
      if (
        (direction === "ArrowUp" && y < currentRect.top) ||
        (direction === "ArrowDown" && y > currentRect.bottom)
      ) {
        if (score < bestDist) {
          bestDist = score;
          bestCandidate = i;
        }
      }
    });
    if (bestCandidate !== -1) nextIdx = bestCandidate;
  }
  return nextIdx;
}
function navigateGrid(direction, isCtrl) {
  // Find current focus (last selected)
  // If no selection, select first
  const allCards = Array.from(document.querySelectorAll(".sample-card"));
  if (allCards.length === 0) return;
  let idx = -1;
  if (sampleState.lastSelectedPath) {
    idx = allCards.findIndex(
      (c) => c.dataset.path === sampleState.lastSelectedPath,
    );
  }
  if (idx === -1) {
    selectSingle(allCards[0].dataset.path);
    allCards[0].scrollIntoView({ block: "center" });
    sampleState.lastSelectedPath = allCards[0].dataset.path;
    return;
  }
  const nextIdx = calculateNextIndex(allCards, idx, direction);
  if (nextIdx !== idx) {
    const path = allCards[nextIdx].dataset.path;
    if (!isCtrl) {
      selectSingle(path);
    } else {
      selectSingle(path);
    }
    allCards[nextIdx].scrollIntoView({ block: "nearest" });
    sampleState.lastSelectedPath = path; // Update visual focus anchor
  }
}
function openLightbox(src, name) {
  // Remove existing
  const existing = document.querySelector(".lightbox");
  if (existing) existing.remove();
  const lb = document.createElement("div");
  lb.className = "lightbox";
  lb.innerHTML = `
        <div class="lightbox-title">${name || ""}</div>
        <img src="${src}">
        <div class="lightbox-metadata hidden"></div>
        <div class="lightbox-nav">
            方向键切换图片 | ESC 关闭
        </div>
    `;
  // Click background to close
  lb.addEventListener("click", (e) => {
    if (e.target === lb) lb.remove();
  });
  document.body.appendChild(lb);
  loadLightboxMetadata(src, lb);
  // Auto-fade navigation hint after 3s
  setTimeout(() => {
    const nav = lb.querySelector(".lightbox-nav");
    if (nav) nav.style.opacity = "0";
  }, 3000);
}
function handleLightboxNavigation(e, currentSrc, lightbox) {
  if (e.key === "Escape") {
    lightbox.remove();
    return;
  }
  if (!e.key.startsWith("Arrow")) return;
  e.preventDefault();
  // Find current index
  const allCards = Array.from(document.querySelectorAll(".sample-card"));
  const idx = allCards.findIndex((c) => c.dataset.path === currentSrc);
  if (idx === -1) return;
  const nextIdx = calculateNextIndex(allCards, idx, e.key);
  if (nextIdx !== idx) {
    const nextCard = allCards[nextIdx];
    const nextPath = nextCard.dataset.path;
    const nextName = nextCard.dataset.name;
    lightbox.querySelector("img").src = nextPath;
    const titleEl = lightbox.querySelector(".lightbox-title");
    if (titleEl) titleEl.textContent = nextName || "";
    // Update metadata
    loadLightboxMetadata(nextPath, lightbox);
    // Also update selection in background
    selectSingle(nextPath);
    nextCard.scrollIntoView({ block: "nearest" });
  }
}
async function loadLightboxMetadata(path, lightbox) {
  const metaEl = lightbox.querySelector(".lightbox-metadata");
  if (!metaEl) return;
  // Convert path from /api/jobs/NAME/samples/... to /api/jobs/NAME/metadata/...
  const metaUrl = path.replace("/samples/", "/metadata/");
  try {
    const res = await fetch(metaUrl);
    if (!res.ok) throw new Error();
    const data = await res.json();
    if (data.parameters) {
      metaEl.textContent = data.parameters;
      metaEl.classList.remove("hidden");
    } else {
      metaEl.classList.add("hidden");
    }
  } catch (e) {
    metaEl.classList.add("hidden");
  }
}
// Add double click listener helper
function addDoubleClick(element, callback) {
  let lastClick = 0;
  element.addEventListener("click", (e) => {
    const now = new Date().getTime();
    if (now - lastClick < 300) {
      callback(e);
    }
    lastClick = now;
  });
}
// ==========================================
//  TensorBoard
// ==========================================
let tbUrl = null;
async function checkTensorBoard() {
  if (!currentJob) return;
  const status = await api(`/api/jobs/${currentJob}/tensorboard/status`);
  updateTbState(status.running, status.url);
}
function updateTbState(running, url) {
  $("btn-tb-launch").classList.toggle("hidden", running);
  $("btn-tb-stop").classList.toggle("hidden", !running);
  $("btn-tb-open").classList.toggle("hidden", !running);
  $("tb-status").textContent = running
    ? `运行中 · 端口 ${new URL(url).port}`
    : "未运行";
  $("tb-status").style.color = running ? "var(--success)" : "var(--text-muted)";
  if (running && url) {
    tbUrl = url;
    $("tb-placeholder").classList.add("hidden");
    $("tb-iframe").classList.remove("hidden");
    // Only set src if it changed
    if ($("tb-iframe").src !== url) {
      $("tb-iframe").src = url;
    }
  } else {
    tbUrl = null;
    $("tb-placeholder").classList.remove("hidden");
    $("tb-iframe").classList.add("hidden");
    $("tb-iframe").src = "";
  }
}
async function launchTensorBoard() {
  if (!currentJob) return;
  $("btn-tb-launch").disabled = true;
  $("btn-tb-launch").textContent = "启动中…";
  const result = await api(`/api/jobs/${currentJob}/tensorboard`, {
    method: "POST",
  });
  if (result.error) {
    alert(result.error);
    $("btn-tb-launch").disabled = false;
    $("btn-tb-launch").textContent = "启动";
    return;
  }
  // Give TensorBoard a moment to start
  setTimeout(() => {
    updateTbState(true, result.url);
    $("btn-tb-launch").disabled = false;
    $("btn-tb-launch").textContent = "启动";
    showToast("TensorBoard 已启动");
  }, 2000);
}
async function stopTensorBoard() {
  if (!currentJob) return;
  await api(`/api/jobs/${currentJob}/tensorboard/stop`, { method: "POST" });
  updateTbState(false, null);
  showToast("TensorBoard 已停止");
}
// ==========================================
//  Global Settings
// ==========================================
function applyTheme(theme) {
  const t = theme || "github-dark";
  document.documentElement.setAttribute("data-theme", t);
  localStorage.setItem("ui_theme", t);
}
// Build dynamic global settings tabs from architecture registry
function buildGlobalSettingsTabs(registry) {
  const nav = $("global-tabs-nav");
  const content = $("global-tabs-content");
  // Clear old dynamic tabs (keep the static Application tab)
  nav.innerHTML = "";
  content.querySelectorAll(".gtab-pane-dynamic").forEach((el) => el.remove());
  const archs = registry.architectures;
  let isFirst = true;
  for (const [archId, arch] of Object.entries(archs)) {
    // Tab button
    const btn = document.createElement("button");
    btn.className = "tab" + (isFirst ? " active" : "");
    btn.dataset.gtab = archId;
    btn.textContent = arch.display_name + " 模型";
    nav.appendChild(btn);
    // Tab pane
    const pane = document.createElement("div");
    pane.id = `gtab-${archId}`;
    pane.className =
      "gtab-pane gtab-pane-dynamic" + (isFirst ? " active" : " hidden");
    for (const [configKey, pathDef] of Object.entries(arch.global_paths)) {
      const group = document.createElement("div");
      group.className = "form-group";
      group.innerHTML = `
                <label>${pathDef.label}</label>
                <input type="text" id="cfg-global-${configKey}" placeholder="${pathDef.placeholder}">
            `;
      pane.appendChild(group);
    }
    // All-in-One sync button
    if (arch.all_in_one && arch.all_in_one_source_key) {
      const syncGroup = document.createElement("div");
      syncGroup.style.marginTop = "8px";
      syncGroup.innerHTML = `
                <button class="btn btn-secondary btn-sm" id="btn-sync-${archId}">设为 All-in-One 检查点</button>
                <small style="display: block; margin-top: 4px;">把第一个路径复制到该架构的其他路径输入框。</small>
            `;
      pane.appendChild(syncGroup);
    }
    // Insert before the static Application tab
    content.insertBefore(pane, $("gtab-app"));
    isFirst = false;
  }
  // Application tab button (always last)
  const appBtn = document.createElement("button");
  appBtn.className = "tab";
  appBtn.dataset.gtab = "app";
  appBtn.textContent = "应用设置";
  nav.appendChild(appBtn);
  // Bind tab switching
  nav.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      nav.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      content
        .querySelectorAll(".gtab-pane, .gtab-pane-dynamic")
        .forEach((p) => {
          p.classList.remove("active");
          p.classList.add("hidden");
        });
      tab.classList.add("active");
      const pane = $(`gtab-${tab.dataset.gtab}`);
      if (pane) {
        pane.classList.remove("hidden");
        pane.classList.add("active");
      }
    });
  });
  // Bind all-in-one sync buttons
  for (const [archId, arch] of Object.entries(archs)) {
    if (arch.all_in_one && arch.all_in_one_source_key) {
      const syncBtn = $(`btn-sync-${archId}`);
      if (syncBtn) {
        syncBtn.addEventListener("click", () => {
          const sourceInput = $(`cfg-global-${arch.all_in_one_source_key}`);
          if (sourceInput && sourceInput.value) {
            for (const configKey of Object.keys(arch.global_paths)) {
              $(`cfg-global-${configKey}`).value = sourceInput.value;
            }
            showToast(`${arch.display_name} 路径已同步！`);
          }
        });
      }
    }
  }
}
async function loadGlobalSettings() {
  // Fetch registry if not cached
  if (!archRegistry) {
    archRegistry = await api("/api/architectures");
    buildGlobalSettingsTabs(archRegistry);
  }
  const config = await api("/api/global-config");
  // Populate path inputs dynamically from registry
  for (const [archId, arch] of Object.entries(archRegistry.architectures)) {
    for (const configKey of Object.keys(arch.global_paths)) {
      const input = $(`cfg-global-${configKey}`);
      if (input) input.value = config.model_paths?.[configKey] || "";
    }
  }
  $("cfg-global-venv").value = config.venv_path || "";
  // Theme
  const theme = config.ui?.theme || "github-dark";
  $("cfg-theme").value = theme;
  applyTheme(theme);
  // Background settings
  const pos = config.ui?.background_position || "50% 50%";
  const dim = config.ui?.dim_level ?? 70;
  const brightness = config.ui?.brightness_level ?? 100;
  const blur = config.ui?.blur_level ?? 10;
  const textShadow = config.ui?.text_shadow_size ?? 0;
  $("cfg-bg-dim").value = dim;
  $("val-bg-dim").textContent = dim + "%";
  $("cfg-bg-brightness").value = brightness;
  $("val-bg-brightness").textContent = brightness + "%";
  $("cfg-bg-blur").value = blur;
  $("val-bg-blur").textContent = blur + "px";
  $("cfg-text-shadow").value = textShadow;
  $("val-text-shadow").textContent = textShadow + "px";
  if (config.ui?.background) {
    applyBackground(
      config.ui.background,
      pos,
      dim,
      brightness,
      blur,
      textShadow,
    );
    $("bg-visual-controls").classList.remove("hidden");
  } else {
    $("bg-pos-group").classList.add("hidden");
    $("bg-visual-controls").classList.add("hidden");
  }
}
async function saveGlobalSettings() {
  // Read existing config first to preserve bg settings
  const existingConfig = await api("/api/global-config");
  // Build model_paths dynamically from registry
  const model_paths = {};
  if (archRegistry) {
    for (const [archId, arch] of Object.entries(archRegistry.architectures)) {
      for (const configKey of Object.keys(arch.global_paths)) {
        const input = $(`cfg-global-${configKey}`);
        if (input) model_paths[configKey] = input.value;
      }
    }
  }
  const config = {
    model_paths,
    venv_path: $("cfg-global-venv").value,
    ui: {
      ...(existingConfig.ui || {}),
      theme: $("cfg-theme").value,
      background_position: `${bgPosPercent.x.toFixed(1)}% ${bgPosPercent.y.toFixed(1)}%`,
      dim_level: parseInt($("cfg-bg-dim").value),
      brightness_level: parseInt($("cfg-bg-brightness").value),
      blur_level: parseInt($("cfg-bg-blur").value),
      text_shadow_size: parseInt($("cfg-text-shadow").value),
    },
  };
  // Apply theme immediately
  applyTheme(config.ui.theme);
  // Live update background if one exists
  if (existingConfig?.ui?.background) {
    applyBackground(
      existingConfig.ui.background,
      config.ui.background_position,
      config.ui.dim_level,
      config.ui.brightness_level,
      config.ui.blur_level,
      config.ui.text_shadow_size,
    );
  }
  await api("/api/global-config", { method: "PUT", body: config });
  closeModal("modal-global-settings");
  showToast("全局设置已保存");
}
// === Background Image Functions ===
function applyBackground(
  url,
  position = "50% 50%",
  dim = 70,
  brightness = 100,
  blur = 10,
  textShadow = 0,
) {
  const appContainer = document.querySelector(".app");
  const preview = $("bg-drag-preview");
  const handle = $("bg-drag-handle");
  // Cache for early load
  localStorage.setItem(
    "ui_background",
    JSON.stringify({ url, position, dim, brightness, blur, textShadow }),
  );
  // Remove the early-load style once we have the real container
  const earlyStyle = document.getElementById("early-bg");
  if (earlyStyle) earlyStyle.remove();
  if (url && url !== "none" && url !== "") {
    const root = document.documentElement;
    appContainer.style.backgroundImage = `url('${url}')`;
    appContainer.style.backgroundPosition = position;
    appContainer.classList.add("has-bg");
    root.style.setProperty("--bg-dim", dim / 100);
    root.style.setProperty("--bg-brightness", brightness / 100);
    root.style.setProperty("--bg-blur", blur + "px");
    root.style.setProperty("--text-shadow-size", textShadow + "px");
    preview.style.backgroundImage = `url('${url}')`;
    preview.style.backgroundPosition = position;
    const parts = position.split(" ");
    if (parts.length === 2) {
      bgPosPercent.x = parseFloat(parts[0]);
      bgPosPercent.y = parseFloat(parts[1]);
      handle.style.left = bgPosPercent.x + "%";
      handle.style.top = bgPosPercent.y + "%";
    }
    $("btn-remove-bg").classList.remove("hidden");
    $("bg-pos-group").classList.remove("hidden");
    $("bg-visual-controls").classList.remove("hidden");
  } else {
    appContainer.style.backgroundImage = "none";
    appContainer.classList.remove("has-bg");
    $("btn-remove-bg").classList.add("hidden");
    $("bg-pos-group").classList.add("hidden");
    $("bg-visual-controls").classList.add("hidden");
  }
}
// Drag logic
function updateBgPosFromMouse(e) {
  const container = $("bg-drag-container");
  const rect = container.getBoundingClientRect();
  let x = ((e.clientX - rect.left) / rect.width) * 100;
  let y = ((e.clientY - rect.top) / rect.height) * 100;
  x = Math.max(0, Math.min(100, x));
  y = Math.max(0, Math.min(100, y));
  bgPosPercent = { x, y };
  const posStr = `${x.toFixed(1)}% ${y.toFixed(1)}%`;
  $("bg-drag-handle").style.left = x + "%";
  $("bg-drag-handle").style.top = y + "%";
  $("bg-drag-preview").style.backgroundPosition = posStr;
  document.querySelector(".app").style.backgroundPosition = posStr;
}
$("bg-drag-container").onmousedown = (e) => {
  isDraggingBg = true;
  updateBgPosFromMouse(e);
};
window.addEventListener("mousemove", (e) => {
  if (isDraggingBg) updateBgPosFromMouse(e);
});
window.addEventListener("mouseup", () => {
  isDraggingBg = false;
});
// Upload handler
$("cfg-bg-upload").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = async (event) => {
    const base64 = event.target.result;
    const res = await api("/api/global/background", {
      method: "POST",
      body: { image: base64 },
    });
    if (res.success) {
      const config = await api("/api/global-config");
      const pos = `${bgPosPercent.x}% ${bgPosPercent.y}%`;
      const dim = parseInt($("cfg-bg-dim").value);
      const brightness = parseInt($("cfg-bg-brightness").value);
      const blur = parseInt($("cfg-bg-blur").value);
      const textShadow = parseInt($("cfg-text-shadow").value);
      applyBackground(res.url, pos, dim, brightness, blur, textShadow);
      // Save to global config
      config.ui = config.ui || {};
      config.ui.background = res.url;
      config.ui.background_position = pos;
      config.ui.dim_level = dim;
      config.ui.brightness_level = brightness;
      config.ui.blur_level = blur;
      config.ui.text_shadow_size = textShadow;
      await api("/api/global-config", { method: "PUT", body: config });
      showToast("背景图已更新！");
    }
  };
  reader.readAsDataURL(file);
};
// Remove handler
$("btn-remove-bg").onclick = async () => {
  await api("/api/global/background", { method: "DELETE" });
  applyBackground(null);
  const config = await api("/api/global-config");
  if (config.ui) delete config.ui.background;
  await api("/api/global-config", { method: "PUT", body: config });
  showToast("背景图已移除");
};
// Slider live previews
$("cfg-bg-dim").oninput = (e) => {
  $("val-bg-dim").textContent = e.target.value + "%";
  document.documentElement.style.setProperty("--bg-dim", e.target.value / 100);
};
$("cfg-bg-brightness").oninput = (e) => {
  $("val-bg-brightness").textContent = e.target.value + "%";
  document.documentElement.style.setProperty(
    "--bg-brightness",
    e.target.value / 100,
  );
};
$("cfg-bg-blur").oninput = (e) => {
  $("val-bg-blur").textContent = e.target.value + "px";
  document.documentElement.style.setProperty(
    "--bg-blur",
    e.target.value + "px",
  );
};
$("cfg-text-shadow").oninput = (e) => {
  $("val-text-shadow").textContent = e.target.value + "px";
  document.documentElement.style.setProperty(
    "--text-shadow-size",
    e.target.value + "px",
  );
};
// Theme change handler (live preview)
$("cfg-theme").onchange = (e) => {
  applyTheme(e.target.value);
};
// ==========================================
//  Modals & Helpers
// ==========================================
function openModal(id) {
  $(id).classList.remove("hidden");
}
function closeModal(id) {
  $(id).classList.add("hidden");
}
function showConfirm(title, message, onConfirm) {
  $("confirm-title").textContent = title;
  $("confirm-message").textContent = message;
  const actions = $("confirm-actions");
  actions.innerHTML = "";
  const cancelBtn = document.createElement("button");
  cancelBtn.className = "btn btn-ghost";
  cancelBtn.textContent = "取消";
  cancelBtn.onclick = () => closeModal("modal-confirm");
  const confirmBtn = document.createElement("button");
  confirmBtn.className = "btn btn-danger";
  confirmBtn.textContent = "确定";
  confirmBtn.onclick = () => {
    closeModal("modal-confirm");
    onConfirm();
  };
  actions.appendChild(cancelBtn);
  actions.appendChild(confirmBtn);
  openModal("modal-confirm");
}
function showToast(msg, variant) {
  const toast = document.createElement("div");
  // XPU-webui BEGIN: warn 变体 = 黄色警告样式（t-21 扩展需求④）；其余行为不变
  const warnStyle =
    variant === "warn"
      ? "background: rgba(255,204,0,0.14); border: 1px solid rgba(255,204,0,0.55);"
      : "";
  toast.style.cssText = `
        position: fixed; bottom: 20px; right: 20px; z-index: 300;
        padding: 12px 20px; border-radius: 8px;
        background: var(--bg-tertiary); border: 1px solid var(--border);
        color: var(--text-primary); font-size: 0.9rem;
        box-shadow: var(--shadow); animation: fadeIn 0.2s;
    ${warnStyle}
    `;
  toast.textContent = msg;
  document.body.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transition = "opacity 0.3s";
    setTimeout(() => toast.remove(), 300);
  }, 2000);
}
function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}
// ==========================================
//  Tabs
// ==========================================
document.querySelectorAll(".tab").forEach((tab) => {
  // don't attach this listener if it's a global tab
  if (tab.closest("#global-tabs-nav")) return;
  tab.addEventListener("click", () => {
    document
      .querySelectorAll(".tab:not(#global-tabs-nav .tab)")
      .forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((p) => {
      p.classList.remove("active");
      p.classList.add("hidden");
    });
    tab.classList.add("active");
    const pane = $(`tab-${tab.dataset.tab}`);
    pane.classList.remove("hidden");
    pane.classList.add("active");
    localStorage.setItem("lastTab", tab.dataset.tab);
    // Stop polling if switching away from samples (or just reset it)
    if (samplesPollTimer) {
      clearInterval(samplesPollTimer);
      samplesPollTimer = null;
    }
    // Auto-refresh data on tab switch
    if (tab.dataset.tab === "samples") {
      loadSamples();
      samplesPollTimer = setInterval(() => loadSamples(true), 3000);
    }
    if (tab.dataset.tab === "prompts") loadPrompts();
    if (tab.dataset.tab === "tensorboard") checkTensorBoard();
  });
});
// Global tab switching and sync buttons are now handled
// dynamically inside buildGlobalSettingsTabs()
// ==========================================
//  Event Listeners
// ==========================================
$("cfg-enable-sampling").addEventListener("change", (e) => {
  $("group-sample-every").classList.toggle("hidden", !e.target.checked);
});
document.querySelectorAll('input[name="duration-unit"]').forEach((el) => {
  el.addEventListener("change", updateDurationUnit);
});
function updateDurationUnit() {
  const unit = document.querySelector(
    'input[name="duration-unit"]:checked',
  ).value;
  const isEpochs = unit === "epochs";
  $("schedule-epochs").classList.toggle("hidden", !isEpochs);
  $("schedule-steps").classList.toggle("hidden", isEpochs);
  $("container-sample-every-epochs").classList.toggle("hidden", !isEpochs);
  $("container-sample-every-steps").classList.toggle("hidden", isEpochs);
}
// Multiple Datasets
const btnAddDataset = $("btn-add-dataset");
if (btnAddDataset) {
  btnAddDataset.addEventListener("click", () => addSubset(true));
}
// New Job
$("btn-new-job").addEventListener("click", () => {
  $("new-job-name").value = "my_job";
  openModal("modal-new-job");
  $("new-job-name").focus();
});
$("btn-create-job").addEventListener("click", async () => {
  const name = $("new-job-name").value.trim();
  if (!name) return;
  const result = await api("/api/jobs", { method: "POST", body: { name } });
  if (result.error) {
    alert(result.error);
    return;
  }
  closeModal("modal-new-job");
  await loadJobs();
  selectJob(result.name);
  showToast("任务已创建");
});
// Load GPUs from server
async function loadGPUs() {
  const container = $("cfg-gpu-selection");
  try {
    const gpus = await api("/api/system/gpus");
    container.innerHTML = "";
    if (gpus.length === 0) {
      container.innerHTML =
        "<small>未检测到 NVIDIA GPU（仅 CPU）。</small>";
      return;
    }
    gpus.forEach((gpu) => {
      const card = document.createElement("div");
      card.className = "gpu-card selected"; // Default to all selected
      card.dataset.index = gpu.index;
      card.id = `gpu-card-${gpu.index}`;
      card.innerHTML = `
                <div class="gpu-index">GPU ${gpu.index}</div>
                <div class="gpu-name" title="${gpu.name}">${gpu.name}</div>
                <div class="gpu-mem">${gpu.memory}</div>
                <div class="gpu-status">
                    <div class="status-dot"></div>
                    <span class="gpu-status-text">空闲</span>
                </div>
                <input type="checkbox" name="gpu-select" value="${gpu.index}" checked id="gpu-${gpu.index}">
            `;
      card.addEventListener("click", (e) => {
        const checkbox = card.querySelector("input");
        if (e.target.tagName === "INPUT") {
          card.classList.toggle("selected", e.target.checked);
          updateMultiGPUUI();
          checkDirty();
          return;
        }
        checkbox.checked = !checkbox.checked;
        card.classList.toggle("selected", checkbox.checked);
        updateMultiGPUUI();
        checkDirty();
      });
      container.appendChild(card);
    });
    updateGPUActivity();
    updateMultiGPUUI();
  } catch (err) {
    console.error("Failed to load GPUs:", err);
    container.innerHTML = `<small style="color:red">错误：${err.message}</small>`;
  }
}
// Show the correct mode panel, hide the others.
// Panels use only the "hidden" class for visibility — no disabled-section.
function applyMultiGpuMode(mode) {
  const ddpGroup   = $("group-ddp-opts");
  const fsdpGroup  = $("group-fsdp");
  const fsdp2Group = $("group-fsdp2");
  const dsGroup    = $("group-deepspeed");
  const tpGroup    = $("group-tp-sp");
  if (!ddpGroup || !fsdpGroup || !tpGroup) return;

  ddpGroup.classList.toggle("hidden",   mode !== "ddp");
  fsdpGroup.classList.toggle("hidden",  mode !== "fsdp");
  if (fsdp2Group) fsdp2Group.classList.toggle("hidden", mode !== "fsdp2");
  if (dsGroup) dsGroup.classList.toggle("hidden", mode !== "deepspeed");
  tpGroup.classList.toggle("hidden",    mode !== "tp_sp");

  // Keep hidden checkbox in sync so reconcileFSDPConflicts still works
  const fsdpToggle = $("cfg-use-fsdp");
  if (fsdpToggle) fsdpToggle.checked = (mode === "fsdp" || mode === "fsdp2");

  updateCudaDirectForTpSp();
  updateDeepspeedOffloadUI();
}

function updateCudaDirectForTpSp() {
  const cudaGroup  = $("group-cuda-direct");
  const cudaToggle = $("cfg-use-cuda-direct");
  if (!cudaGroup || !cudaToggle) return;

  const mode   = $("cfg-multigpu-mode")?.value;
  const lockCudaDirect = mode === "tp_sp" || mode === "deepspeed";

  cudaGroup.classList.toggle("disabled-section", lockCudaDirect);
  cudaToggle.disabled = lockCudaDirect;
  if (lockCudaDirect) cudaToggle.checked = false;
}

function updateDeepspeedOffloadUI() {
  const optDevice = $("cfg-ds-offload-optimizer-device");
  const paramDevice = $("cfg-ds-offload-param-device");
  const optNvmeGroup = $("ds-offload-opt-nvme-group");
  const paramNvmeGroup = $("ds-offload-param-nvme-group");
  if (!optDevice || !paramDevice || !optNvmeGroup || !paramNvmeGroup) return;

  optNvmeGroup.classList.toggle("hidden", optDevice.value !== "nvme");
  paramNvmeGroup.classList.toggle("hidden", paramDevice.value !== "nvme");
}

function updateMultiGPUUI() {
  const modeGroup   = $("group-multigpu-mode");
  const cudaGroup   = $("group-cuda-direct");
  const cudaToggle  = $("cfg-use-cuda-direct");
  if (!cudaGroup || !cudaToggle) return;

  const count = document.querySelectorAll('input[name="gpu-select"]:checked').length;

  if (count > 1) {
    if (modeGroup) modeGroup.classList.remove("disabled-section");
    cudaGroup.classList.remove("disabled-section");
    // Keep tp_degree in sync with actual GPU count — the server uses GPU count
    // directly, so this just keeps the display honest.
    const tpDegreeInput = $("cfg-tp-degree");
    if (tpDegreeInput) tpDegreeInput.value = count;
    const tpBackend = $("cfg-tp-backend");
    if (tpBackend && !tpBackend.value) tpBackend.value = "auto";
    const spToggle = $("cfg-sequence-parallel");
    if (spToggle) spToggle.checked = true;
    applyMultiGpuMode($("cfg-multigpu-mode")?.value || "ddp");
  } else {
    // Single GPU — disable mode selector and cuda-direct, hide all panels
    if (modeGroup) modeGroup.classList.add("disabled-section");
    cudaGroup.classList.add("disabled-section");
    cudaToggle.checked = false;
    ["group-ddp-opts", "group-fsdp", "group-fsdp2", "group-deepspeed", "group-tp-sp"].forEach(id => {
      const el = $(id);
      if (el) el.classList.add("hidden");
    });
    const fsdpToggle = $("cfg-use-fsdp");
    if (fsdpToggle) fsdpToggle.checked = false;
  }
}
// Global state for restoring manual offloading values
let lastBlocksValue = "0";
let lastActivationValue = "none";
function reconcileFSDPConflicts() {
  const fsdpToggle = $("cfg-use-fsdp");
  const cudaDirectToggle = $("cfg-use-cuda-direct");
  const blocksInput = $("cfg-blocks-to-swap");
  const activationSelect = $("cfg-activation-offload");
  const blocksGroup = $("group-blocks-to-swap");
  const activationGroup = $("group-activation-offload");
  const strategySelect = $("cfg-fsdp-sharding-strategy");
  if (!fsdpToggle) return;
  if (fsdpToggle.checked) {
    // SAVE CURRENT VALUES before zeroing them (but only if they aren't already 0/none due to a previous toggle)
    if (blocksInput.value !== "0") lastBlocksValue = blocksInput.value;
    if (activationSelect.value !== "none")
      lastActivationValue = activationSelect.value;
    // FORCE TO 0 / NONE
    blocksInput.value = "0";
    activationSelect.value = "none";
    // DISABLE GROUPS
    if (blocksGroup) blocksGroup.classList.add("disabled-section");
    if (activationGroup) activationGroup.classList.add("disabled-section");
  } else {
    // RESTORE PREVIOUS VALUES
    blocksInput.value = lastBlocksValue;
    activationSelect.value = lastActivationValue;
    // ENABLE GROUPS
    if (blocksGroup) blocksGroup.classList.remove("disabled-section");
    if (activationGroup) activationGroup.classList.remove("disabled-section");
  }
  // SHARDING STRATEGY FILTERING (CUDA Direct / Windows compatibility)
  if (strategySelect) {
    const h1 = strategySelect.querySelector('option[value="4"]');
    const h2 = strategySelect.querySelector('option[value="5"]');
    if (cudaDirectToggle && cudaDirectToggle.checked) {
      if (h1) h1.disabled = true;
      if (h2) h2.disabled = true;
      // If current selection was a hybrid one, reset to FULL_SHARD
      if (strategySelect.value === "4" || strategySelect.value === "5") {
        strategySelect.value = "1";
      }
    } else {
      if (h1) h1.disabled = false;
      if (h2) h2.disabled = false;
    }
    // Force update of info box
    if (window.updateFSDPInfoBox) window.updateFSDPInfoBox();
  }
  // TORCH COMPILE vs CUDA DIRECT (mutually exclusive)
  const torchCompileToggle = $("cfg-torch-compile");
  const torchCompileGroup = $("group-torch-compile");
  if (cudaDirectToggle && torchCompileToggle && torchCompileGroup) {
    if (cudaDirectToggle.checked) {
      // Save state before disabling
      if (torchCompileToggle.checked) window._lastTorchCompile = true;
      torchCompileToggle.checked = false;
      torchCompileGroup.classList.add("disabled-section");
    } else {
      torchCompileGroup.classList.remove("disabled-section");
      // Restore previous state if it was saved
      if (window._lastTorchCompile) {
        torchCompileToggle.checked = true;
        window._lastTorchCompile = false;
      }
    }
  }
}
// Global initialization for extra elements
document.addEventListener("DOMContentLoaded", () => {
  const fsdpToggle = $("cfg-use-fsdp");
  const cudaDirectToggle = $("cfg-use-cuda-direct");
  const blocksInput = $("cfg-blocks-to-swap");
  const activationSelect = $("cfg-activation-offload");
  // EXPOSE for usage in other scripts or reactive functions
  window.updateFSDPInfoBox = () => {
    const strategySelect = $("cfg-fsdp-sharding-strategy");
    const fsdpInfo = $("cfg-fsdp-strategy-info");
    if (!strategySelect || !fsdpInfo) return;
    const strategyMap = {
      1: "<strong>FULL_SHARD</strong>：把优化器状态、梯度和参数分片到所有 GPU，显存节省最多。",
      2: "<strong>SHARD_GRAD_OP</strong>：分片优化器状态和梯度（相当于 ZeRO-2），比 FULL_SHARD 快但更占显存。",
      3: "<strong>NO_SHARD</strong>：<strong>与 DDP 相同</strong>，不推荐用于正式训练",
      4: "<strong>HYBRID_SHARD</strong>：在节点内分片优化器状态、梯度和参数，每个节点保留完整副本，用于多节点训练。",
      5: "<strong>HYBRID_SHARD_ZERO2</strong>：在节点内分片优化器状态和梯度，每个节点保留完整副本。",
    };
    fsdpInfo.innerHTML =
      strategyMap[strategySelect.value] || "选择分片策略后显示说明。";
  };
  // Multi-GPU mode selector
  const modeSelect = $("cfg-multigpu-mode");
  if (modeSelect) {
    modeSelect.addEventListener("change", (e) => {
      applyMultiGpuMode(e.target.value);
      reconcileFSDPConflicts();
    });
  }
  const dsOptDevice = $("cfg-ds-offload-optimizer-device");
  const dsParamDevice = $("cfg-ds-offload-param-device");
  if (dsOptDevice) dsOptDevice.addEventListener("change", updateDeepspeedOffloadUI);
  if (dsParamDevice) dsParamDevice.addEventListener("change", updateDeepspeedOffloadUI);
  // fsdpToggle is a hidden input
  if (cudaDirectToggle) {
    cudaDirectToggle.addEventListener("change", reconcileFSDPConflicts);
    // Auto Wrap Policy visibility toggle
    $("cfg-fsdp-auto-wrap-policy").addEventListener("change", (e) => {
      $("fsdp-layer-wrap-group").classList.toggle(
        "hidden",
        e.target.value !== "TRANSFORMER_BASED_WRAP",
      );
      $("fsdp-size-wrap-group").classList.toggle(
        "hidden",
        e.target.value !== "SIZE_BASED_WRAP",
      );
    });
    const fsdp2WrapPolicy = $("cfg-fsdp2-auto-wrap-policy");
    if (fsdp2WrapPolicy) {
      fsdp2WrapPolicy.addEventListener("change", (e) => {
        $("fsdp2-layer-wrap-group").classList.toggle(
          "hidden",
          e.target.value !== "TRANSFORMER_BASED_WRAP",
        );
        $("fsdp2-size-wrap-group").classList.toggle(
          "hidden",
          e.target.value !== "SIZE_BASED_WRAP",
        );
      });
    }
  }
  // Manual value tracking: Update "last known" value when user changes it MANUALLY
  if (blocksInput) {
    blocksInput.addEventListener("change", () => {
      if (!fsdpToggle || !fsdpToggle.checked)
        lastBlocksValue = blocksInput.value;
    });
  }
  if (activationSelect) {
    activationSelect.addEventListener("change", () => {
      if (!fsdpToggle || !fsdpToggle.checked)
        lastActivationValue = activationSelect.value;
    });
  }
  const strategySelect = $("cfg-fsdp-sharding-strategy");
  if (strategySelect) {
    strategySelect.addEventListener("change", window.updateFSDPInfoBox);
    window.updateFSDPInfoBox(); // Initial call
  }
  updateDeepspeedOffloadUI();
  // Initial reconcile call
  reconcileFSDPConflicts();
});
// Load GPUs for generation (separate from training GPU selection)
async function loadGenGPUs() {
  const container = $("gen-gpu-selection");
  if (!container) return;
  try {
    const gpus = await api("/api/system/gpus");
    container.innerHTML = "";
    if (gpus.length === 0) {
      container.innerHTML = "<small>未检测到 NVIDIA GPU。</small>";
      return;
    }
    gpus.forEach((gpu, i) => {
      const card = document.createElement("div");
      card.className = "gpu-card" + (i === 0 ? " selected" : "");
      card.dataset.index = gpu.index;
      card.id = `gen-gpu-card-${gpu.index}`;
      card.innerHTML = `
                <div class="gpu-index">GPU ${gpu.index}</div>
                <div class="gpu-name" title="${gpu.name}">${gpu.name}</div>
                <div class="gpu-mem">${gpu.memory}</div>
                <input type="checkbox" name="gen-gpu-select" value="${gpu.index}" ${i === 0 ? "checked" : ""} id="gen-gpu-${gpu.index}">
            `;
      const cb = card.querySelector("input[type=checkbox]");
      card.addEventListener("click", (e) => {
        if (e.target.tagName === "INPUT") {
          card.classList.toggle("selected", e.target.checked);
          updateGenGPULabel();
          return;
        }
        cb.checked = !cb.checked;
        card.classList.toggle("selected", cb.checked);
        updateGenGPULabel();
      });
      container.appendChild(card);
    });
    updateGenGPULabel();
  } catch (err) {
    console.error("Failed to load gen GPUs:", err);
    container.innerHTML = `<small style="color:red">错误：${err.message}</small>`;
  }
}
function getSelectedGenGPUs() {
  const checked = document.querySelectorAll(
    'input[name="gen-gpu-select"]:checked',
  );
  return Array.from(checked)
    .map((c) => c.value)
    .join(",");
}
function restoreGenGPUSelection(gpuIds) {
  if (!gpuIds) return;
  const ids = gpuIds.split(",").map((s) => s.trim());
  document.querySelectorAll('input[name="gen-gpu-select"]').forEach((cb) => {
    cb.checked = ids.includes(cb.value);
    const card = cb.closest(".gpu-card");
    if (card) card.classList.toggle("selected", cb.checked);
  });
  updateGenGPULabel();
}
function updateGenGPULabel() {
  const label = $("gen-gpu-mode-label");
  const optionsDiv = $("gen-multi-gpu-options");
  if (!label) return;
  const selected = document.querySelectorAll(
    'input[name="gen-gpu-select"]:checked',
  );
  if (selected.length > 1) {
    label.textContent = "— 多 GPU";
    label.style.color = "var(--success)";
    if (optionsDiv) optionsDiv.style.display = "block";
  } else {
    label.textContent = "";
    label.style.color = "";
    if (optionsDiv) optionsDiv.style.display = "none";
  }
}
async function updateGPUActivity() {
  try {
    const res = await fetch("/api/gpu/activity");
    if (!res.ok) return;
    const activity = await res.json(); // { "0": "training", "1": "sampling" }
    document.querySelectorAll(".gpu-card").forEach((card) => {
      const index = card.dataset.index;
      const status = activity[index] || "idle";
      const textEl = card.querySelector(".gpu-status-text");
      card.classList.remove("active-training", "active-sampling");
      if (status === "training") {
        card.classList.add("active-training");
        textEl.textContent = "训练中";
      } else if (status === "sampling") {
        card.classList.add("active-sampling");
        textEl.textContent = "采样中";
      } else {
        textEl.textContent = "空闲";
      }
    });
  } catch (err) {
    // Silently fail polling
  }
}
$("btn-cancel-job").addEventListener("click", () =>
  closeModal("modal-new-job"),
);
// Enter key in new job name
$("new-job-name").addEventListener("keydown", (e) => {
  if (e.key === "Enter") $("btn-create-job").click();
});
// Save
$("btn-save").addEventListener("click", saveJob);
// Keyboard shortcut: Ctrl+S
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey && e.key === "s") {
    e.preventDefault();
    if (currentJob && isDirty) saveJob();
  }
});
// Clone
$("btn-clone").addEventListener("click", () => {
  if (!currentJob) return;
  // Calculate default name
  let defaultName = `${currentJob}_copy`;
  let counter = 1;
  const uniqueName = (base) => {
    const jobItems = document.querySelectorAll(".job-name");
    for (let item of jobItems) {
      if (item.textContent === base) return false;
    }
    return true;
  };
  while (!uniqueName(defaultName)) {
    counter++;
    defaultName = `${currentJob}_copy_${counter}`;
  }
  // Open Modal
  $("clone-job-name").value = defaultName;
  openModal("modal-clone-job");
  $("clone-job-name").focus();
  $("clone-job-name").select();
});
// Confirm Clone
$("btn-confirm-clone").addEventListener("click", async () => {
  const newName = $("clone-job-name").value.trim();
  if (!newName) return;
  const result = await api(`/api/jobs/${currentJob}/clone`, {
    method: "POST",
    body: { newName: newName },
  });
  if (result.error) {
    alert(result.error);
    return;
  }
  closeModal("modal-clone-job");
  await loadJobs();
  selectJob(result.name);
  showToast("任务已克隆");
});
// Cancel Clone
$("btn-cancel-clone").addEventListener("click", () =>
  closeModal("modal-clone-job"),
);
// Enter key in clone job name
$("clone-job-name").addEventListener("keydown", (e) => {
  if (e.key === "Enter") $("btn-confirm-clone").click();
});
// Delete
$("btn-delete").addEventListener("click", () => {
  if (!currentJob) return;
  showConfirm(
    "删除任务",
    `确定删除「${currentJob}」及其全部文件吗？此操作不可撤销。`,
    async () => {
      const deletedJob = currentJob;
      await api(`/api/jobs/${deletedJob}`, { method: "DELETE" });
      // Clean up all localStorage keys for the deleted job
      localStorage.removeItem(`prompt_transient_${deletedJob}`);
      localStorage.removeItem(`sample_order_${deletedJob}`);
      localStorage.removeItem("lastJob");
      currentJob = null;
      isDirty = false;
      $("btn-save").classList.add("hidden");
      $("btn-discard").classList.add("hidden");
      emptyState.classList.remove("hidden");
      jobEditor.classList.add("hidden");
      await loadJobs();
      showToast("任务已删除");
    },
  );
});
// Train
$("btn-run").addEventListener("click", async () => {
  if (!currentJob) return;
  // XPU-webui BEGIN: 必填路径校验 + 存在性确认（t-21 扩展需求④）
  if (!validateModelBarForRun()) return;
  const missingFiles = await checkModelBarPathsExist();
  if (missingFiles.length > 0) {
    const ok = confirm(
      `以下路径文件不存在：\n${missingFiles.join("\n")}\n\n仍要开始训练吗？`,
    );
    if (!ok) return;
  }
  // XPU-webui END
  let warningMsg = "";
  // Check sampling Logic
  if ($("cfg-enable-sampling").checked && currentPrompts.length === 0) {
    warningMsg =
      "已开启训练中采样，但还没有任何提示词。\n\n将在不出图的情况下继续训练…\n\n";
  }
  // Auto-save first
  if (isDirty) await saveJob();
  const result = await api(`/api/jobs/${currentJob}/train/start`, {
    method: "POST",
  });
  if (result.error) {
    alert(result.error);
    return;
  }
  updateRunningState(true);
  consoleOutput.textContent = "";
  if (warningMsg) appendConsole(warningMsg);
  // Auto-switch to console tab
  document.querySelector('[data-tab="console"]').click();
  showToast("训练已开始");
});
// Generate
$("btn-gen-sample").addEventListener("click", async () => {
  if (!currentJob) return;
  savePromptTransientSettings();
  if (isDirty) await saveJob();
  if (currentPrompts.length === 0) {
    showToast("请先添加采样提示词");
    return;
  }
  const payload = {};
  const loraPath = $("gen-lora-select").value;
  if (loraPath) {
    payload.network_weights = loraPath;
    payload.network_mul = parseFloat($("gen-lora-mul").value) || 1.0;
  }
  // Add Anima generation params
  payload.flow_shift = parseFloat($("cfg-flow-shift").value) || 3.0;
  payload.flash_attn = $("gen-flash-attn").checked;
  payload.sage_attn = $("gen-sage-attn").checked;
  payload.gen_gpu_ids = getSelectedGenGPUs();
  payload.gen_multi_gpu_mode = $("gen-multi-gpu-mode").value;
  const result = await api(`/api/jobs/${currentJob}/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: Object.assign(payload, {
      keep_loaded: $("chk-keep-loaded").checked,
    }),
  });
  if (result.error) {
    alert(result.error);
    return;
  }
  appendConsole(
    `开始生成…\n${loraPath ? `使用 LoRA：${loraPath}（强度 x${payload.network_mul}）` : "（使用基础模型）"}\nFlow Shift：${payload.flow_shift}\n\n`,
  );
  showToast("生成任务已开始");
});
// Unload Model
$("btn-unload-model").addEventListener("click", async () => {
  if (!currentJob) return;
  showToast("正在卸载模型…");
  const result = await api(`/api/jobs/${currentJob}/unload`, {
    method: "POST",
  });
  if (result.success) {
    showToast(result.message || "模型已卸载");
  } else {
    alert(result.error);
  }
});
$("btn-refresh-checkpoints").addEventListener("click", () => {
  loadCheckpoints();
  showToast("检查点列表已刷新");
});
// Stop
$("btn-stop").addEventListener("click", () => {
  if (!currentJob) return;
  showConfirm(
    "停止训练",
    `确定停止「${currentJob}」的训练吗？`,
    async () => {
      await api(`/api/jobs/${currentJob}/train/stop`, { method: "POST" });
      updateRunningState(false);
      showToast("训练已停止");
    },
  );
});
// Console clear
$("btn-clear-console").addEventListener("click", () => {
  consoleOutput.textContent = "等待训练开始…";
});
// Samples refresh
$("btn-refresh-samples").addEventListener("click", loadSamples);
// TensorBoard
$("btn-tb-launch").addEventListener("click", launchTensorBoard);
$("btn-tb-stop").addEventListener("click", () => {
  showConfirm(
    "停止 TensorBoard",
    "确定停止此任务的 TensorBoard 服务吗？",
    stopTensorBoard,
  );
});
$("btn-tb-open").addEventListener("click", () => {
  if (tbUrl) window.open(tbUrl, "_blank");
});
// Global Settings
$("btn-global-settings").addEventListener("click", () => {
  loadGlobalSettings();
  openModal("modal-global-settings");
});
$("btn-close-global").addEventListener("click", () =>
  closeModal("modal-global-settings"),
);
$("btn-save-global").addEventListener("click", saveGlobalSettings);
// Prompts
$("btn-add-prompt").addEventListener("click", addPrompt);
$("btn-apply-global").addEventListener("click", applyGlobalSettings);
// Persistence for Prompt Tab settings
[
  "gen-lora-select",
  "gen-lora-mul",
  "chk-keep-loaded",
  "gen-flash-attn",
  "gen-multi-gpu-mode",
  "global-w",
  "global-h",
  "global-s",
  "global-l",
  "global-d",
].forEach((id) => {
  $(id).addEventListener("change", savePromptTransientSettings);
  if ($(id).tagName === "INPUT") {
    $(id).addEventListener("input", savePromptTransientSettings);
  }
});
// Job Settings
$("btn-open-folder").addEventListener("click", async () => {
  if (!currentJob) return;
  await api(`/api/jobs/${currentJob}/open-folder`, { method: "POST" });
});
$("btn-clear-logs").addEventListener("click", () => {
  if (!currentJob) return;
  showConfirm(
    "清空日志",
    "确定删除此任务的全部 TensorBoard 日志吗？",
    async () => {
      await api(`/api/jobs/${currentJob}/clear-logs`, { method: "POST" });
      showToast("日志已清空");
    },
  );
});
$("btn-reset-config").addEventListener("click", () => {
  if (!currentJob) return;
  showConfirm(
    "重置配置",
    "确定把所有设置恢复为模板默认值吗？",
    async () => {
      await api(`/api/jobs/${currentJob}/reset-config`, { method: "POST" });
      selectJob(currentJob);
      showToast("配置已恢复为默认值");
    },
  );
});
// Close modals on backdrop click
document.querySelectorAll(".modal").forEach((modal) => {
  modal.addEventListener("click", (e) => {
    if (e.target === modal) {
      modal.classList.add("hidden");
    }
  });
});
// ==========================================
//  Progressive Resolution Schedule
// ==========================================
function renderProgressivePhases() {
  const resList = ($("cfg-resolution").value || "")
    .split(",").map(r => parseInt(r.trim())).filter(r => r > 0);
  const container = $("progressive-reso-phases");
  if (!container) return;

  // Preserve existing fraction values by index before clearing
  const existing = Array.from(container.querySelectorAll(".prog-reso-frac"))
    .map(el => parseFloat(el.value) || 0);

  container.innerHTML = "";

  if (resList.length < 2) {
    container.innerHTML = '<small>请先在上方填至少 2 个分辨率，才能配置阶段。</small>';
    updateProgressiveSum();
    return;
  }

  const defaultFrac = +(1 / resList.length).toFixed(2);

  // All phases go in a single form-row so they appear side-by-side
  const row = document.createElement("div");
  row.className = "form-row";

  resList.forEach((r, i) => {
    const group = document.createElement("div");
    group.className = "form-group";

    const label = document.createElement("label");
    label.textContent = `${r}px`;

    const input = document.createElement("input");
    input.type = "number";
    input.className = "prog-reso-frac";
    input.min = "0.01";
    input.max = "0.99";
    input.step = "0.01";
    input.value = (existing[i] !== undefined && existing[i] > 0)
      ? existing[i].toFixed(2) : defaultFrac.toFixed(2);

    const hint = document.createElement("small");
    hint.textContent = `${Math.round(parseFloat(input.value) * 100)}% 的步数`;

    input.addEventListener("input", () => {
      hint.textContent = `${Math.round(parseFloat(input.value) * 100)}% 的步数`;
      updateProgressiveSum();
    });

    group.appendChild(label);
    group.appendChild(input);
    group.appendChild(hint);
    row.appendChild(group);
  });

  container.appendChild(row);

  // Restore fractions when loading from a saved config
  if (window._pendingProgressiveSchedule) {
    const fracs = window._pendingProgressiveSchedule
      .split(",").map(p => parseFloat(p.split(":")[1]) || 0);
    container.querySelectorAll(".prog-reso-frac").forEach((inp, i) => {
      if (fracs[i] !== undefined) {
        inp.value = fracs[i].toFixed(2);
        inp.dispatchEvent(new Event("input"));
      }
    });
    window._pendingProgressiveSchedule = null;
  }

  updateProgressiveSum();
}

function updateProgressiveSum() {
  const inputs = document.querySelectorAll(".prog-reso-frac");
  const sum = Array.from(inputs).reduce((acc, el) => acc + (parseFloat(el.value) || 0), 0);
  const hint = $("progressive-reso-sum-hint");
  if (!hint) return;
  const ok = Math.abs(sum - 1.0) < 0.015;
  const sumStr = `合计：${sum.toFixed(2)}`;
  // Show sum inline in the hint text with colour
  hint.innerHTML = `每个比例是该分辨率占总步数的份额，总和必须为 1.0。 &nbsp;<span style="font-weight:600;color:${ok ? "var(--success,#4caf50)" : "var(--error,#f44336)"}">${sumStr}</span>`;
}

// Toggle panel visibility and re-render phases
document.addEventListener("change", (e) => {
  if (e.target.id === "cfg-progressive-reso") {
    const panel = $("progressive-reso-panel");
    if (e.target.checked) {
      panel.classList.remove("hidden");
      renderProgressivePhases();
    } else {
      panel.classList.add("hidden");
    }
  }
});

// Re-render phases when the resolution list changes
document.addEventListener("input", (e) => {
  if (e.target.id === "cfg-resolution" && $("cfg-progressive-reso")?.checked) {
    renderProgressivePhases();
  }
});

// ==========================================
//  Init
// ==========================================
async function init() {
  // 1. FAST LOAD: Apply cached visual settings immediately (Flicker prevention)
  const cachedTheme = localStorage.getItem("ui_theme");
  if (cachedTheme) applyTheme(cachedTheme);
  const cachedBg = localStorage.getItem("ui_background");
  if (cachedBg) {
    try {
      const bg = JSON.parse(cachedBg);
      applyBackground(
        bg.url,
        bg.position,
        bg.dim,
        bg.brightness,
        bg.blur,
        bg.textShadow,
      );
    } catch (e) { }
  }
  // 2. Normal Init
  connectWS();
  await loadJobs();
  // Start status polling
  setInterval(updateGPUActivity, 3000);
  // Watch for config changes
  document.addEventListener("input", (e) => {
    if (e.target.id && e.target.id.startsWith("cfg-")) {
      checkDirty();
    }
  });
  document.addEventListener("change", (e) => {
    if (e.target.id && e.target.id.startsWith("cfg-")) {
      checkDirty();
    }
  });
  // Optimizer custom bindings
  $("cfg-optimizer").addEventListener("change", updateOptimizerOptions);
  $("cfg-lr-scheduler").addEventListener("change", updateLrSchedulerOptions);
  // Activation offload <-> blocks to swap mutual exclusivity
  $("cfg-activation-offload").addEventListener(
    "change",
    updateActivationOffloadUI,
  );
  // Discard Button
  $("btn-discard").addEventListener("click", discardChanges);
  // XPU-webui BEGIN: 模型类型切换 + 模型栏全部浏览按钮（t-21；扩展需求①②）
  document
    .querySelectorAll('#job-model-type input[name="model-type"]')
    .forEach((radio) => radio.addEventListener("change", onModelTypeChange));
  $("btn-browse-base-model").addEventListener("click", browseBaseModel);
  $("btn-browse-sdxl-te").addEventListener("click", () =>
    browseModelBarInput("job-sdxl-te", "type=sdxl&field=te", "选择文本编码器（可选，留空 = 内嵌）"),
  );
  $("btn-browse-sdxl-vae").addEventListener("click", () =>
    browseModelBarInput("job-sdxl-vae", "type=sdxl&field=vae", "选择 SDXL VAE（可选，留空 = 内嵌）"),
  );
  $("btn-browse-anima-dit").addEventListener("click", () =>
    browseModelBarInput("job-anima-dit", "type=anima&field=dit", "选择 Anima DiT 底模"),
  );
  $("btn-browse-anima-te").addEventListener("click", () =>
    browseModelBarInput("job-anima-te", "type=anima&field=te", "选择文本编码器（Qwen3）"),
  );
  $("btn-browse-anima-vae").addEventListener("click", () =>
    browseModelBarInput("job-anima-vae", "type=anima&field=vae", "选择 Anima VAE"),
  );
  // 模型栏字段手动编辑也纳入 dirty 检测（应用默认只监听 cfg-* 前缀）
  [
    "job-base-model",
    "job-sdxl-te",
    "job-sdxl-vae",
    "job-anima-dit",
    "job-anima-te",
    "job-anima-vae",
  ].forEach((id) => {
    const el = $(id);
    if (el) {
      el.addEventListener("input", checkDirty);
      el.addEventListener("change", checkDirty);
    }
  });
  // XPU-webui END
  // XPU-webui BEGIN: 打标标签页控件绑定 + 状态轮询（t-22）
  $("btn-caption-start").addEventListener("click", captionStart);
  $("btn-caption-stop").addEventListener("click", captionStopConfirm);
  $("btn-caption-clear").addEventListener("click", () => {
    captionConsoleEl.textContent = "等待打标开始…";
    $("caption-stats").classList.add("hidden");
  });
  $("btn-caption-browse").addEventListener("click", browseCaptionImageDir);
  // 风格切换时显示/隐藏 WD14 阈值（仅英文 tag / SDXL 使用）
  document.querySelectorAll('input[name="caption-style"]').forEach((r) => {
    r.addEventListener("change", updateCaptionThresholdVisibility);
  });
  updateCaptionThresholdVisibility();
  setInterval(captionTick, 500);
  captionTick();
  // XPU-webui END
  // Mutual exclusivity for Flash/Sage Attention
  const enforceMutualAttention = (flashId, sageId) => {
    const flash = $(flashId);
    const sage = $(sageId);
    if (!flash || !sage) return;
    flash.addEventListener("change", () => {
      if (flash.checked) sage.checked = false;
      if (flashId.startsWith("gen-")) savePromptTransientSettings();
    });
    sage.addEventListener("change", () => {
      if (sage.checked) flash.checked = false;
      if (flashId.startsWith("gen-")) savePromptTransientSettings();
    });
  };
  enforceMutualAttention("gen-flash-attn", "gen-sage-attn");
  // Restore Job
  const lastJob = localStorage.getItem("lastJob");
  if (lastJob) {
    const jobExists = Array.from(
      document.querySelectorAll(".job-item .job-name"),
    ).some((el) => el.textContent === lastJob);
    if (jobExists) {
      await selectJob(lastJob);
    } else {
      localStorage.removeItem("lastJob");
    }
  }
  // Restore Tab
  const lastTab = localStorage.getItem("lastTab");
  if (lastTab && currentJob) {
    const tabEl = document.querySelector(`.tab[data-tab="${lastTab}"]`);
    if (tabEl) tabEl.click();
  }
  // 3. Sync Settings: Load from server and refresh cache
  const globalConfig = await api("/api/global-config");
  if (globalConfig?.ui?.theme) {
    applyTheme(globalConfig.ui.theme);
  }
  // Apply saved background
  if (globalConfig?.ui?.background) {
    applyBackground(
      globalConfig.ui.background,
      globalConfig.ui.background_position || "50% 50%",
      globalConfig.ui.dim_level ?? 70,
      globalConfig.ui.brightness_level ?? 100,
      globalConfig.ui.blur_level ?? 10,
      globalConfig.ui.text_shadow_size ?? 0,
    );
  } else {
    applyBackground("none");
  }
}
init();
window.addEventListener("beforeunload", () => savePromptTransientSettings());


