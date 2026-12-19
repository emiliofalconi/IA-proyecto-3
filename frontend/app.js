/**
 * Main controller for Heist RL — Escape del Museo Láser.
 * Single rAF loop drives renderer.frame(nowMs), eased brain visualizations,
 * and throttled (~8 Hz) diffed DOM telemetry updates.
 */

(() => {
  const $ = (id) => document.getElementById(id);

  const audio = new window.HeistAudio();
  const canvas = $("museum-canvas");
  const renderer = new window.MuseumRenderer(canvas, audio);

  const chartCanvas = $("chart-canvas");
  const compassCanvas = $("compass-canvas");
  const netCanvas = $("net-canvas");

  // Cached element references
  const elConnDot = $("conn-dot");
  const elConnLabel = $("conn-label");
  const elModelArch = $("model-arch");
  const elLevelTitle = $("level-title");
  const elLevelSubtitle = $("level-subtitle");
  const elInputSeed = $("input-seed");

  const elPhase = $("narrator-phase");
  const elHeadline = $("narrator-headline");
  const elDetail = $("narrator-detail");

  const elHudAlive = $("hud-alive");
  const elHudDiamonds = $("hud-diamonds");
  const elHudEscapes = $("hud-escapes");
  const elHudStep = $("hud-step");
  const elMaxSteps = $("input-max-steps");

  const elBtnPause = $("btn-pause");
  const elIconPause = $("icon-pause");
  const elIconPlay = $("icon-play");
  const elBtnBurst = $("btn-burst");
  const elBurstFill = $("burst-bar-fill");
  const elBurstLabel = $("burst-label");
  const elBtnQuickLoad = $("btn-quick-load");
  const elBtnEval = $("btn-eval");
  const elBtnHuman = $("btn-human");
  const elHumanBanner = $("human-banner");
  const elEditorBanner = $("editor-banner");
  const elToast = $("toast");

  const elTogLidar = $("tog-lidar");
  const elTogCones = $("tog-cones");
  const elTogTrails = $("tog-trails");
  const elTogSound = $("tog-sound");
  const elIconSoundOff = $("icon-sound-off");
  const elIconSoundOn = $("icon-sound-on");
  const elSoundLabel = $("sound-label");

  const elKpiEpisode = $("kpi-episode");
  const elKpiTrainSteps = $("kpi-train-steps");
  const elKpiBestEscape = $("kpi-best-escape");
  const elKpiTotalEscapes = $("kpi-total-escapes");
  const elKpiEpsilon = $("kpi-epsilon");
  const elEpsBar = $("eps-bar");
  const elKpiLoss = $("kpi-loss");
  const elKpiBuffer = $("kpi-buffer");
  const elKpiSps = $("kpi-sps");

  const elHudVval = $("hud-vval");
  const elHudAction = $("hud-action");

  const elLrTitle = $("lr-title");
  const elLrBody = $("lr-body");
  const elTimelineFeed = $("timeline-feed");

  const elSelModels = $("sel-models");
  const elInputModelName = $("input-model-name");
  const elGenPopover = $("gen-world-popover");
  const elGenBtn = $("btn-gen-world");
  const elBtnVariedMaps = $("btn-varied-maps");
  const elGuideModal = $("guide-modal");

  const levelBtns = Array.from(document.querySelectorAll(".lvl-btn"));
  const speedBtns = Array.from(document.querySelectorAll(".spd-btn"));
  const editorBtns = Array.from(document.querySelectorAll(".ed-btn"));
  const deckTabs = Array.from(document.querySelectorAll(".deck-tab"));

  // Reduced motion preference
  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  let prefersReducedMotion = reducedMotionQuery.matches;
  reducedMotionQuery.addEventListener("change", (ev) => {
    prefersReducedMotion = ev.matches;
  });

  // ───────────────────────────────────────────────────────────────────────────
  // Minimal-write DOM helpers
  // ───────────────────────────────────────────────────────────────────────────

  const textCache = new WeakMap();
  const classCache = new WeakMap();
  const scaleCache = new WeakMap();
  const boolCache = new WeakMap();

  function setText(el, val) {
    const str = String(val);
    if (textCache.get(el) === str) return;
    textCache.set(el, str);
    el.textContent = str;
  }

  function setClass(el, cls) {
    if (classCache.get(el) === cls) return;
    classCache.set(el, cls);
    el.className = cls;
  }

  function setHidden(el, hidden) {
    const key = "hidden";
    let map = boolCache.get(el);
    if (!map) {
      map = {};
      boolCache.set(el, map);
    }
    if (map[key] === hidden) return;
    map[key] = hidden;
    el.classList.toggle("hidden", hidden);
  }

  function setPressed(el, active) {
    const key = "pressed";
    let map = boolCache.get(el);
    if (!map) {
      map = {};
      boolCache.set(el, map);
    }
    if (map[key] === active) return;
    map[key] = active;
    el.classList.toggle("active", active);
    el.setAttribute("aria-pressed", active ? "true" : "false");
  }

  function setTabSelected(el, selected) {
    const key = "selected";
    let map = boolCache.get(el);
    if (!map) {
      map = {};
      boolCache.set(el, map);
    }
    if (map[key] === selected) return;
    map[key] = selected;
    el.classList.toggle("active", selected);
    if (el.getAttribute("role") === "tab") {
      el.setAttribute("aria-selected", selected ? "true" : "false");
    }
  }

  function setScaleX(el, fraction) {
    const clamped = Math.max(0, Math.min(1, fraction));
    const rounded = Math.round(clamped * 1000) / 1000;
    if (scaleCache.get(el) === rounded) return;
    scaleCache.set(el, rounded);
    el.style.transform = `scaleX(${rounded})`;
  }

  // ───────────────────────────────────────────────────────────────────────────
  // Application State
  // ───────────────────────────────────────────────────────────────────────────

  let ws = null;
  let reconnectTimer = null;
  let toastTimer = null;

  let history = [];
  let latestState = null;
  let lastModelsJson = "";

  // Dirty flags for rAF coalescing
  let panelDirty = false;
  let forcePanelNow = false;
  let chartDirty = true;
  let lastPanelUpdate = 0;
  const PANEL_INTERVAL_MS = 125; // ~8 Hz max DOM updates

  // Pending log & summary updates (coalesced per panel update)
  const MAX_LOG_ITEMS = 42;
  let pendingLogEntries = [];
  let pendingRoundSummary = null;
  let pendingPrevEpisode = null;

  // Optimistic local overrides for crisp immediate click feedback
  const optimistic = {
    paused: null,
    pausedUntil: 0,
    speed: null,
    speedUntil: 0,
    evalMode: null,
    evalUntil: 0,
    human: null,
    humanUntil: 0,
    variedMaps: null,
    variedMapsUntil: 0,
    burstPending: false,
    burstUntil: 0,
  };

  // Eased brain telemetry state
  const BRAIN_INTERVAL_MS = 33; // max 30 fps
  const BRAIN_TAU_MS = 120;
  let lastBrainDraw = 0;
  let brainForceDraw = true;
  let targetTelemetry = null;
  let displayTelemetry = null;

  // Human keyboard state
  const keysDown = new Set();
  let lastHumanAction = -1;
  let humanModeActive = false;

  // Live map editor state
  let editorTool = "none";

  const ACTION_SPANISH = {
    0: "esperar en sigilo",
    1: "avanzar al norte",
    2: "avanzar al noreste",
    3: "avanzar al este",
    4: "avanzar al sureste",
    5: "avanzar al sur",
    6: "avanzar al suroeste",
    7: "avanzar al oeste",
    8: "avanzar al noroeste",
  };

  const EDITOR_HINTS = {
    pillar: "Editor: haz clic en el plano para colocar un pilar (bloquea conos y recalcula rutas).",
    laser: "Editor: haz clic y arrastra para instalar una barrera láser temporizada.",
    camera: "Editor: haz clic para instalar una cámara de vigilancia rotativa.",
    erase: "Editor: haz clic sobre un pilar, láser o cámara para eliminarlo.",
  };

  function send(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(obj));
    }
  }

  function showToast(msg) {
    setText(elToast, msg);
    setHidden(elToast, false);
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => setHidden(elToast, true), 3000);
  }

  // ───────────────────────────────────────────────────────────────────────────
  // Timeline & Round Summary (Node-based, coalesced per panel update)
  // ───────────────────────────────────────────────────────────────────────────

  function queueLog(kind, tag, parts) {
    pendingLogEntries.push({ kind, tag, parts });
    if (pendingLogEntries.length > MAX_LOG_ITEMS * 2) {
      pendingLogEntries.splice(0, pendingLogEntries.length - MAX_LOG_ITEMS);
    }
  }

  function queueTimelineEvents(events, episode, step) {
    if (!events || !events.length) return;
    const tag = `R${episode + 1}·#${step}`;
    for (const ev of events) {
      const who = ev.human ? "Tú" : `Agente #${ev.agent_id}`;
      if (ev.type === "elim") {
        const cause =
          ev.cause === "laser"
            ? "eliminado por barrera láser (-40)"
            : ev.cause === "guard"
              ? "detectado por un guardia (-40)"
              : "detectado por una cámara (-40)";
        queueLog("elim", tag, [{ bold: who }, { text: ` ${cause}` }]);
      } else if (ev.type === "diamond") {
        queueLog("diamond", tag, [
          { bold: who },
          { text: " robó el diamante (+28) y huye a extracción" },
        ]);
      } else if (ev.type === "escape") {
        queueLog("escape", tag, [
          { bold: who },
          { text: " completó un escape limpio (+55)" },
        ]);
      }
    }
  }

  function createTimelineRow(entry) {
    const row = document.createElement("div");
    row.className = `tl-item ${entry.kind}`;

    const time = document.createElement("span");
    time.className = "tl-time";
    time.textContent = entry.tag;

    const msg = document.createElement("span");
    msg.className = "tl-msg";
    for (const part of entry.parts) {
      if (part.bold !== undefined) {
        const strong = document.createElement("strong");
        strong.textContent = part.bold;
        msg.appendChild(strong);
      } else if (part.text !== undefined) {
        msg.appendChild(document.createTextNode(part.text));
      }
    }

    row.appendChild(time);
    row.appendChild(msg);
    return row;
  }

  function flushPendingLogs() {
    if (!pendingLogEntries.length) return;

    const emptyEl = elTimelineFeed.querySelector(".tl-empty");
    if (emptyEl) emptyEl.remove();

    // Insert newest entries at the top in chronological order so the newest ends up first
    for (let i = 0; i < pendingLogEntries.length; i++) {
      const node = createTimelineRow(pendingLogEntries[i]);
      elTimelineFeed.insertBefore(node, elTimelineFeed.firstChild);
    }
    pendingLogEntries.length = 0;

    while (elTimelineFeed.children.length > MAX_LOG_ITEMS) {
      elTimelineFeed.lastElementChild.remove();
    }
  }

  function flushRoundSummary() {
    if (!pendingRoundSummary) return;
    const epRec = pendingRoundSummary;
    const prev = pendingPrevEpisode;
    pendingRoundSummary = null;
    pendingPrevEpisode = null;

    setText(elLrTitle, `Resumen de la ronda #${epRec.episode}`);

    const deltaR = prev ? epRec.mean_reward - prev.mean_reward : 0;
    let verdict = "El escuadrón sigue mapeando peligros y ajustando pesos DQN.";
    if (epRec.escapes > 0) {
      verdict = `${epRec.escapes} agente(s) completaron el robo y escaparon (${epRec.escape_rate}%).`;
    } else if (epRec.diamonds > 0) {
      verdict = `${epRec.diamonds} agente(s) robaron el diamante y aprenden la ruta de regreso.`;
    } else if (epRec.mean_reward > 15) {
      verdict = "Ya superan la primera barrera láser y evitan parte del patio central.";
    }

    const frag = document.createDocumentFragment();
    frag.appendChild(document.createTextNode("Recompensa media: "));
    const rStrong = document.createElement("strong");
    rStrong.textContent = epRec.mean_reward.toFixed(1);
    frag.appendChild(rStrong);

    if (prev) {
      const trendSpan = document.createElement("span");
      if (deltaR >= 1.5) {
        trendSpan.className = "lr-trend-up";
        trendSpan.textContent = ` (+${deltaR.toFixed(1)})`;
      } else if (deltaR <= -1.5) {
        trendSpan.className = "lr-trend-down";
        trendSpan.textContent = ` (${deltaR.toFixed(1)})`;
      } else {
        trendSpan.className = "lr-trend-flat";
        trendSpan.textContent = " (estable)";
      }
      frag.appendChild(trendSpan);
    }

    frag.appendChild(
      document.createTextNode(
        ` · ${epRec.diamonds} diamantes · ${epRec.escapes} escapes · ${epRec.eliminations} eliminados`
      )
    );

    const verdictEl = document.createElement("span");
    verdictEl.className = "lr-verdict";
    verdictEl.textContent = verdict;
    frag.appendChild(verdictEl);

    elLrBody.replaceChildren(frag);
  }

  // ───────────────────────────────────────────────────────────────────────────
  // Brain Telemetry Easing (Q-compass & Neural Net)
  // ───────────────────────────────────────────────────────────────────────────

  function cloneArray(arr) {
    return Array.isArray(arr) ? arr.slice() : [];
  }

  function easeArray(cur, target, alpha) {
    if (!target || !target.length) return 0;
    if (!cur || cur.length !== target.length) {
      return 1;
    }
    let maxDiff = 0;
    for (let i = 0; i < target.length; i++) {
      const diff = target[i] - cur[i];
      const absDiff = Math.abs(diff);
      if (absDiff > maxDiff) maxDiff = absDiff;
      cur[i] = absDiff < 0.0005 ? target[i] : cur[i] + diff * alpha;
    }
    return maxDiff;
  }

  function stepBrainTelemetry(dtMs, nowMs) {
    if (!targetTelemetry) return;

    const alpha = prefersReducedMotion ? 1 : 1 - Math.exp(-Math.max(0, dtMs) / BRAIN_TAU_MS);
    let maxDiff = 0;

    if (!displayTelemetry) {
      displayTelemetry = {
        best_action: targetTelemetry.best_action,
        state_value: targetTelemetry.state_value,
        q_values: cloneArray(targetTelemetry.q_values),
        layers: {
          input: cloneArray(targetTelemetry.layers?.input),
          h1: cloneArray(targetTelemetry.layers?.h1),
          h2: cloneArray(targetTelemetry.layers?.h2),
        },
      };
      brainForceDraw = true;
    } else {
      if (displayTelemetry.best_action !== targetTelemetry.best_action) {
        displayTelemetry.best_action = targetTelemetry.best_action;
        brainForceDraw = true;
      }
      displayTelemetry.state_value = targetTelemetry.state_value;

      if (
        !displayTelemetry.q_values ||
        displayTelemetry.q_values.length !== (targetTelemetry.q_values?.length || 0)
      ) {
        displayTelemetry.q_values = cloneArray(targetTelemetry.q_values);
        brainForceDraw = true;
      } else {
        maxDiff = Math.max(maxDiff, easeArray(displayTelemetry.q_values, targetTelemetry.q_values, alpha));
      }

      const tLayers = targetTelemetry.layers || {};
      const dLayers = displayTelemetry.layers;
      for (const key of ["input", "h1", "h2"]) {
        const tgt = tLayers[key] || [];
        if (!dLayers[key] || dLayers[key].length !== tgt.length) {
          dLayers[key] = cloneArray(tgt);
          brainForceDraw = true;
        } else {
          maxDiff = Math.max(maxDiff, easeArray(dLayers[key], tgt, alpha));
        }
      }
    }

    const settled = maxDiff < 0.002 && !brainForceDraw;
    if (settled) return;
    if (nowMs - lastBrainDraw < BRAIN_INTERVAL_MS) return;

    lastBrainDraw = nowMs;
    brainForceDraw = false;
    window.RLCharts.drawQCompass(compassCanvas, displayTelemetry);
    window.RLCharts.drawNeuralNet(netCanvas, displayTelemetry);
  }

  // ───────────────────────────────────────────────────────────────────────────
  // Panel DOM Updates (~8 Hz max, diffed writes)
  // ───────────────────────────────────────────────────────────────────────────

  function updatePanels(nowMs) {
    flushRoundSummary();
    flushPendingLogs();

    if (chartDirty) {
      chartDirty = false;
      window.RLCharts.drawLearningChart(chartCanvas, history);
    }

    if (!latestState) return;

    const msg = latestState;
    const r = msg.render;
    const a = msg.agent;
    const c = msg.control;
    const t = msg.totals;
    const tel = msg.telemetry;

    // Resolve optimistic states vs server states
    const isPaused =
      optimistic.paused !== null && nowMs < optimistic.pausedUntil
        ? optimistic.paused
        : Boolean(c.paused);
    if (Boolean(c.paused) === optimistic.paused) optimistic.paused = null;

    const currentSpeed =
      optimistic.speed !== null && nowMs < optimistic.speedUntil
        ? optimistic.speed
        : c.speed;
    if (c.speed === optimistic.speed) optimistic.speed = null;

    const evalMode =
      optimistic.evalMode !== null && nowMs < optimistic.evalUntil
        ? optimistic.evalMode
        : Boolean(a.eval_mode);
    if (Boolean(a.eval_mode) === optimistic.evalMode) optimistic.evalMode = null;

    humanModeActive =
      optimistic.human !== null && nowMs < optimistic.humanUntil
        ? optimistic.human
        : Boolean(c.human_enabled);
    if (Boolean(c.human_enabled) === optimistic.human) optimistic.human = null;

    const burstRunning = Boolean(c.burst_running) || (optimistic.burstPending && nowMs < optimistic.burstUntil);
    if (c.burst_running) optimistic.burstPending = false;

    const variedMaps =
      optimistic.variedMaps !== null && nowMs < optimistic.variedMapsUntil
        ? optimistic.variedMaps
        : Boolean(c.varied_maps);
    if (Boolean(c.varied_maps) === optimistic.variedMaps) optimistic.variedMaps = null;

    // Header & Level info
    setText(
      elModelArch,
      `Double Dueling DQN · ${(a.total_params / 1000).toFixed(1)}k · ${a.device.toUpperCase()}`
    );
    setText(elLevelTitle, r.level_name);
    setText(elLevelSubtitle, r.level_subtitle);

    for (const btn of levelBtns) {
      setTabSelected(btn, Number(btn.dataset.level) === r.level_id);
    }
    setPressed(elBtnVariedMaps, variedMaps);
    if (
      r.level_id === 0 &&
      r.seed !== null &&
      r.seed !== undefined &&
      document.activeElement !== elInputSeed
    ) {
      elInputSeed.value = String(r.seed);
    }

    // Status line: phase, headline, detail, fixed-width counters
    if (evalMode) {
      setText(elPhase, "Modo demo");
      setClass(elPhase, "phase-badge phase-master");
    } else if (t.best_escape_rate >= 30 || a.epsilon < 0.22) {
      setText(elPhase, "Estrategia maestra");
      setClass(elPhase, "phase-badge phase-master");
    } else if (a.epsilon < 0.62 || t.diamonds > 0) {
      setText(elPhase, "Aprendiendo sigilo");
      setClass(elPhase, "phase-badge phase-learn");
    } else {
      setText(elPhase, "Exploración");
      setClass(elPhase, "phase-badge");
    }

    const deadNow = Math.max(0, r.num_agents - r.alive_count - r.extracted_count);
    if (burstRunning) {
      const done = c.burst_running ? c.burst_done : 0;
      const target = c.burst_running ? c.burst_target : 40;
      setText(elHeadline, `Entrenamiento acelerado en curso (${done} de ${target} rondas)`);
      setText(
        elDetail,
        `PyTorch procesa experiencias en paralelo (${a.train_steps.toLocaleString()} pasos de gradiente).`
      );
    } else {
      const focused = r.agents.find((ag) => ag.focused && ag.alive);
      if (focused && tel) {
        const actText = ACTION_SPANISH[tel.best_action] || "moverse";
        const goalTxt = focused.has_diamond
          ? "lleva el diamante hacia extracción"
          : "avanza hacia el diamante";
        const reason =
          tel.best_action === 0
            ? " — detecta peligro cercano y espera"
            : ` — decide ${actText} (V=${tel.state_value.toFixed(1)})`;
        setText(elHeadline, `Agente líder #${focused.id} ${goalTxt}${reason}`);
      } else {
        setText(elHeadline, `Ronda #${r.episode + 1} cerrando: preparando siguiente escuadrón.`);
      }

      const phaseTip = evalMode
        ? "Sin exploración aleatoria (ε=0)."
        : a.epsilon > 0.6
          ? `Exploración alta (ε=${a.epsilon.toFixed(2)}): prueban rutas nuevas.`
          : `Explotando política (ε=${a.epsilon.toFixed(2)}): aplican lo aprendido.`;
      setText(
        elDetail,
        `${r.alive_count} vivos, ${deadNow} eliminados, ${r.diamond_carriers} con diamante, ${r.extracted_count} escapes. ${phaseTip}`
      );
    }

    setText(elHudAlive, `${r.alive_count}/${r.num_agents}`);
    setText(elHudDiamonds, r.diamond_carriers);
    setText(elHudEscapes, r.extracted_count);
    setText(elHudStep, `${r.step}/${r.max_steps}`);
    if (document.activeElement !== elMaxSteps) elMaxSteps.value = r.max_steps;

    // Dock row 1: pause, speeds, turbo burst button, demo mode
    setPressed(elBtnPause, isPaused);
    setHidden(elIconPause, isPaused);
    setHidden(elIconPlay, !isPaused);
    elBtnPause.setAttribute("aria-label", isPaused ? "Reanudar simulación" : "Pausar simulación");

    for (const btn of speedBtns) {
      setPressed(btn, btn.dataset.speed === currentSpeed);
    }

    if (burstRunning) {
      const done = c.burst_running ? c.burst_done : 0;
      const target = Math.max(1, c.burst_running ? c.burst_target : 40);
      const frac = c.burst_running ? done / target : 0.03;
      elBtnBurst.classList.add("is-running");
      elBtnBurst.disabled = true;
      setScaleX(elBurstFill, frac);
      setText(elBurstLabel, `${done} de ${target} rondas`);
    } else {
      elBtnBurst.classList.remove("is-running");
      elBtnBurst.disabled = false;
      setScaleX(elBurstFill, 0);
      setText(elBurstLabel, "Entrenar 40 rondas");
    }

    setPressed(elBtnEval, evalMode);
    setPressed(elBtnHuman, humanModeActive);
    setHidden(elHumanBanner, !humanModeActive);

    // Compact metrics
    setText(elKpiEpisode, r.episode);
    setText(elKpiTrainSteps, `${a.train_steps.toLocaleString()} pasos grad.`);
    setText(elKpiBestEscape, `${t.best_escape_rate}%`);
    const winSuffix = t.best_window != null ? ` · 10r ${t.best_window}%` : "";
    setText(elKpiTotalEscapes, `${t.escapes} escapes · ${t.diamonds} diam.${winSuffix}`);
    setText(elKpiEpsilon, evalMode ? "0.00 (Demo)" : a.epsilon.toFixed(3));
    setScaleX(elEpsBar, evalMode ? 0 : a.epsilon);
    setText(elKpiLoss, a.loss.toFixed(3));
    setText(
      elKpiBuffer,
      `${(a.buffer_size / 1000).toFixed(1)}k / ${Math.round(a.buffer_capacity / 1000)}k exp.`
    );
    const sps = typeof c.steps_per_sec === "number" ? c.steps_per_sec : 0;
    setText(elKpiSps, `${sps.toLocaleString()} pasos/s`);

    // Brain meta pills
    if (tel) {
      setText(elHudVval, `V(s): ${tel.state_value.toFixed(1)}`);
      setText(elHudAction, `Acción: ${window.RLCharts.COMPASS_LABELS[tel.best_action]}`);
    }

    // Models dropdown sync + quick-load button
    const modelsList = msg.models || [];
    const mJson = JSON.stringify(modelsList);
    if (mJson !== lastModelsJson) {
      lastModelsJson = mJson;
      const prev = elSelModels.value;
      const hasPretrained = modelsList.some((m) => m.name === "nivel1_entrenado.pt");
      setHidden(elBtnQuickLoad, !hasPretrained);

      const frag = document.createDocumentFragment();
      if (!modelsList.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "Sin modelos guardados";
        frag.appendChild(opt);
      } else {
        for (const m of modelsList) {
          const opt = document.createElement("option");
          opt.value = m.name;
          opt.textContent = `${m.name} (${m.size_kb} KB)`;
          frag.appendChild(opt);
        }
      }
      elSelModels.replaceChildren(frag);
      if (prev && modelsList.some((m) => m.name === prev)) {
        elSelModels.value = prev;
      }
    }
  }

  // ───────────────────────────────────────────────────────────────────────────
  // Single requestAnimationFrame Loop
  // ───────────────────────────────────────────────────────────────────────────

  let lastFrameTime = performance.now();

  function tick(nowMs) {
    const dtMs = Math.min(100, Math.max(0, nowMs - lastFrameTime));
    lastFrameTime = nowMs;

    // 1. Render museum arena via parallel renderer contract
    if (typeof renderer.frame === "function") {
      renderer.frame(nowMs);
    }

    // 2. Ease & draw compass + neural net (max 30 fps, skip when settled)
    stepBrainTelemetry(dtMs, nowMs);

    // 3. Throttled DOM panel updates (~8 Hz max, or immediate on user click)
    if (panelDirty && (forcePanelNow || nowMs - lastPanelUpdate >= PANEL_INTERVAL_MS)) {
      panelDirty = false;
      forcePanelNow = false;
      lastPanelUpdate = nowMs;
      updatePanels(nowMs);
    }

    requestAnimationFrame(tick);
  }

  // Observe chart container resizes so DPR & layout stay crisp
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.target === chartCanvas) {
          chartDirty = true;
          panelDirty = true;
        } else if (entry.target === compassCanvas || entry.target === netCanvas) {
          brainForceDraw = true;
        }
      }
    });
    ro.observe(chartCanvas);
    ro.observe(compassCanvas);
    ro.observe(netCanvas);
  }

  // ───────────────────────────────────────────────────────────────────────────
  // WebSocket Connection & Server Message Ingestion
  // ───────────────────────────────────────────────────────────────────────────

  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);

    ws.onopen = () => {
      setClass(elConnDot, "status-dot online");
      setText(elConnLabel, "Conectado");
    };

    ws.onclose = () => {
      setClass(elConnDot, "status-dot offline");
      setText(elConnLabel, "Reconectando...");
      clearTimeout(reconnectTimer);
      reconnectTimer = setTimeout(connect, 1400);
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type !== "state") return;
      handleServerState(msg);
    };
  }

  function handleServerState(msg) {
    latestState = msg;

    // Contract: push state to renderer (it ingests events and renders in frame())
    if (typeof renderer.pushState === "function") {
      renderer.pushState(msg.render);
    }

    // History & new episodes
    if (msg.history) {
      history = msg.history;
      chartDirty = true;
      if (history.length) {
        pendingRoundSummary = history[history.length - 1];
        pendingPrevEpisode = history.length >= 2 ? history[history.length - 2] : null;
      }
    } else if (msg.new_episodes && msg.new_episodes.length) {
      for (const ep of msg.new_episodes) {
        const prev = history.length ? history[history.length - 1] : null;
        history.push(ep);
        if (history.length > 350) history.shift();
        pendingRoundSummary = ep;
        pendingPrevEpisode = prev;
        queueLog("round", `Fin #${ep.episode}`, [
          { bold: `Ronda #${ep.episode}` },
          {
            text: `: media ${ep.mean_reward.toFixed(1)} · ${ep.diamonds} diam. · ${ep.escapes} escapes · ${ep.eliminations} elim.`,
          },
        ]);
      }
      chartDirty = true;
    }

    // Queue step events for coalesced log flush
    queueTimelineEvents(msg.render.events, msg.render.episode, msg.render.step);

    // Update target telemetry for rAF brain easing
    if (msg.telemetry) {
      targetTelemetry = msg.telemetry;
    }

    if (msg.toast) {
      showToast(msg.toast);
    }

    panelDirty = true;
  }

  // ───────────────────────────────────────────────────────────────────────────
  // UI Controls & Wiring
  // ───────────────────────────────────────────────────────────────────────────

  deckTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      deckTabs.forEach((b) => setTabSelected(b, b === btn));
      $("pane-log").classList.toggle("active", target === "log");
      $("pane-models").classList.toggle("active", target === "models");
    });
  });

  function setGenPopoverOpen(open) {
    setHidden(elGenPopover, !open);
    elGenBtn.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      setTimeout(() => elInputSeed.focus(), 0);
    }
  }

  function submitProceduralSeed() {
    const raw = elInputSeed.value.trim();
    if (!raw || !/^-?\d+$/.test(raw)) {
      showToast("Ingresa una semilla numérica válida");
      elInputSeed.focus();
      return;
    }
    const seed = Number.parseInt(raw, 10);
    send({ cmd: "generate_world", seed });
    setGenPopoverOpen(false);
  }

  levelBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const lvl = Number(btn.dataset.level);
      if (lvl === 0) {
        const isClosed = elGenPopover.classList.contains("hidden");
        setGenPopoverOpen(isClosed);
        return;
      }
      setGenPopoverOpen(false);
      send({ cmd: "set_level", level: lvl });
    });
  });

  $("btn-generate-map").addEventListener("click", submitProceduralSeed);
  elBtnVariedMaps.addEventListener("click", () => {
    const cur =
      optimistic.variedMaps !== null && performance.now() < optimistic.variedMapsUntil
        ? optimistic.variedMaps
        : Boolean(latestState?.control?.varied_maps);
    const next = !cur;
    optimistic.variedMaps = next;
    optimistic.variedMapsUntil = performance.now() + 450;
    panelDirty = true;
    forcePanelNow = true;
    send({ cmd: "varied_maps", value: next });
  });
  elInputSeed.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      submitProceduralSeed();
    } else if (ev.key === "Escape") {
      setGenPopoverOpen(false);
    }
  });

  document.addEventListener("click", (ev) => {
    if (elGenPopover.classList.contains("hidden")) return;
    if (!ev.target.closest(".level-tabs-wrap")) {
      setGenPopoverOpen(false);
    }
  });

  elBtnPause.addEventListener("click", () => {
    const currentlyPaused =
      optimistic.paused !== null && performance.now() < optimistic.pausedUntil
        ? optimistic.paused
        : Boolean(latestState?.control?.paused);
    const next = !currentlyPaused;
    optimistic.paused = next;
    optimistic.pausedUntil = performance.now() + 450;
    panelDirty = true;
    forcePanelNow = true;
    send({ cmd: "pause", value: next });
  });

  speedBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const spd = btn.dataset.speed;
      optimistic.speed = spd;
      optimistic.speedUntil = performance.now() + 450;
      panelDirty = true;
      forcePanelNow = true;
      send({ cmd: "speed", value: spd });
    });
  });

  elBtnBurst.addEventListener("click", () => {
    if (elBtnBurst.disabled) return;
    optimistic.burstPending = true;
    optimistic.burstUntil = performance.now() + 1500;
    panelDirty = true;
    forcePanelNow = true;
    send({ cmd: "train_burst", episodes: 40 });
  });

  elBtnQuickLoad.addEventListener("click", () => {
    optimistic.evalMode = true;
    optimistic.evalUntil = performance.now() + 450;
    send({ cmd: "load_model", name: "nivel1_entrenado.pt" });
    send({ cmd: "eval_mode", value: true });
    queueLog("round", "Modelo", [
      { text: "Cargado " },
      { bold: "nivel1_entrenado.pt" },
      { text: " en modo demo (ε=0)" },
    ]);
    panelDirty = true;
    forcePanelNow = true;
  });

  elTogLidar.addEventListener("click", () => {
    renderer.showLidar = !renderer.showLidar;
    setPressed(elTogLidar, renderer.showLidar);
  });

  elTogCones.addEventListener("click", () => {
    renderer.showCones = !renderer.showCones;
    setPressed(elTogCones, renderer.showCones);
  });

  elTogTrails.addEventListener("click", () => {
    renderer.showTrails = !renderer.showTrails;
    setPressed(elTogTrails, renderer.showTrails);
  });

  elTogSound.addEventListener("click", () => {
    const on = audio.toggle();
    setPressed(elTogSound, on);
    setHidden(elIconSoundOff, on);
    setHidden(elIconSoundOn, !on);
    setText(elSoundLabel, on ? "Sonido activo" : "Sonido");
    elTogSound.setAttribute("aria-label", on ? "Silenciar sonido" : "Activar sonido");
  });

  elBtnHuman.addEventListener("click", () => {
    const next = !humanModeActive;
    optimistic.human = next;
    optimistic.humanUntil = performance.now() + 450;
    humanModeActive = next;
    panelDirty = true;
    forcePanelNow = true;
    send({ cmd: "human_mode", value: next });
  });

  elBtnEval.addEventListener("click", () => {
    const cur =
      optimistic.evalMode !== null && performance.now() < optimistic.evalUntil
        ? optimistic.evalMode
        : Boolean(latestState?.agent?.eval_mode);
    const next = !cur;
    optimistic.evalMode = next;
    optimistic.evalUntil = performance.now() + 450;
    panelDirty = true;
    forcePanelNow = true;
    send({ cmd: "eval_mode", value: next });
  });

  elMaxSteps.addEventListener("change", () => {
    const n = Math.round(Number(elMaxSteps.value));
    if (!n) return;
    elMaxSteps.value = Math.min(2000, Math.max(100, n));
    send({ cmd: "set_max_steps", value: Number(elMaxSteps.value) });
  });

  $("sel-squad").addEventListener("change", (e) => {
    send({ cmd: "set_squad", count: Number(e.target.value) });
  });

  $("btn-save-model").addEventListener("click", () => {
    const name = elInputModelName.value.trim() || `museo_nivel${latestState?.render?.level_id || 1}`;
    send({ cmd: "save_model", name });
  });

  $("btn-load-model").addEventListener("click", () => {
    const name = elSelModels.value;
    if (!name) {
      showToast("Primero guarda un modelo o selecciona uno");
      return;
    }
    send({ cmd: "load_model", name });
  });

  $("btn-reset-brain").addEventListener("click", () => {
    pendingLogEntries.length = 0;
    pendingRoundSummary = null;
    pendingPrevEpisode = null;

    const empty = document.createElement("div");
    empty.className = "tl-empty";
    empty.textContent = "Esperando los primeros eventos del museo...";
    elTimelineFeed.replaceChildren(empty);

    setText(elLrTitle, "Resumen de la última ronda");
    elLrBody.textContent =
      "Red neuronal reiniciada a cero. Observa en la bitácora cómo comienza desde la exploración inicial.";
    send({ cmd: "reset_brain" });
  });

  $("btn-reset-map").addEventListener("click", () => {
    send({ cmd: "editor_reset_map" });
  });

  // Guide Modal
  function closeGuideModal() {
    setHidden(elGuideModal, true);
  }

  $("btn-guide").addEventListener("click", () => setHidden(elGuideModal, false));
  $("btn-close-guide").addEventListener("click", closeGuideModal);
  elGuideModal.addEventListener("click", (e) => {
    if (e.target === elGuideModal) closeGuideModal();
  });

  // ───────────────────────────────────────────────────────────────────────────
  // Live Map Editor
  // ───────────────────────────────────────────────────────────────────────────

  editorBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      editorTool = btn.dataset.tool;
      renderer.editorTool = editorTool;
      renderer.laserDragStart = null;
      editorBtns.forEach((b) => setPressed(b, b === btn));
      if (editorTool === "none") {
        setHidden(elEditorBanner, true);
        canvas.style.cursor = "default";
      } else {
        setText(elEditorBanner, EDITOR_HINTS[editorTool] || "");
        setHidden(elEditorBanner, false);
        canvas.style.cursor = "crosshair";
      }
    });
  });

  function canvasCoords(ev) {
    const rect = canvas.getBoundingClientRect();
    const logicalW = renderer.logicalW || 900;
    const logicalH = renderer.logicalH || 560;
    return {
      x: ((ev.clientX - rect.left) / rect.width) * logicalW,
      y: ((ev.clientY - rect.top) / rect.height) * logicalH,
    };
  }

  canvas.addEventListener("mousemove", (ev) => {
    renderer.hoverPos = canvasCoords(ev);
  });

  canvas.addEventListener("mouseleave", () => {
    renderer.hoverPos = null;
  });

  canvas.addEventListener("mousedown", (ev) => {
    if (editorTool === "none") return;
    const pt = canvasCoords(ev);
    if (editorTool === "pillar") {
      send({ cmd: "editor_add_pillar", x: pt.x, y: pt.y });
    } else if (editorTool === "camera") {
      send({ cmd: "editor_add_camera", x: pt.x, y: pt.y });
    } else if (editorTool === "erase") {
      send({ cmd: "editor_remove", x: pt.x, y: pt.y });
    } else if (editorTool === "laser") {
      renderer.laserDragStart = pt;
    }
  });

  canvas.addEventListener("mouseup", (ev) => {
    if (editorTool === "laser" && renderer.laserDragStart) {
      const end = canvasCoords(ev);
      const start = renderer.laserDragStart;
      renderer.laserDragStart = null;
      send({ cmd: "editor_add_laser", x1: start.x, y1: start.y, x2: end.x, y2: end.y });
    }
  });

  // ───────────────────────────────────────────────────────────────────────────
  // Global Keyboard Shortcuts & Human vs AI Input
  // ───────────────────────────────────────────────────────────────────────────

  function computeHumanAction() {
    const up = keysDown.has("ArrowUp") || keysDown.has("KeyW");
    const down = keysDown.has("ArrowDown") || keysDown.has("KeyS");
    const left = keysDown.has("ArrowLeft") || keysDown.has("KeyA");
    const right = keysDown.has("ArrowRight") || keysDown.has("KeyD");
    const dx = (right ? 1 : 0) - (left ? 1 : 0);
    const dy = (down ? 1 : 0) - (up ? 1 : 0);

    if (dx === 0 && dy === -1) return 1; // N
    if (dx === 1 && dy === -1) return 2; // NE
    if (dx === 1 && dy === 0) return 3;  // E
    if (dx === 1 && dy === 1) return 4;  // SE
    if (dx === 0 && dy === 1) return 5;  // S
    if (dx === -1 && dy === 1) return 6; // SW
    if (dx === -1 && dy === 0) return 7; // W
    if (dx === -1 && dy === -1) return 8;// NW
    return 0; // WAIT
  }

  function syncHumanInput() {
    if (!humanModeActive) return;
    const act = computeHumanAction();
    if (act !== lastHumanAction) {
      lastHumanAction = act;
      send({ cmd: "human_input", action: act });
    }
  }

  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (!elGuideModal.classList.contains("hidden")) {
        closeGuideModal();
        return;
      }
      if (!elGenPopover.classList.contains("hidden")) {
        setGenPopoverOpen(false);
        return;
      }
    }

    if (ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT") return;
    if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space"].includes(ev.code)) {
      if (humanModeActive) ev.preventDefault();
    }
    keysDown.add(ev.code);
    syncHumanInput();
  });

  window.addEventListener("keyup", (ev) => {
    keysDown.delete(ev.code);
    syncHumanInput();
  });

  // Start rAF loop & connect to WebSocket
  requestAnimationFrame(tick);
  connect();
})();
