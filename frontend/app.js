/**
 * Main controller for HEIST RL — Escape del Museo Láser.
 * Manages WebSocket connection to Python PyTorch DQN backend,
 * real-time Tactical Narrator ("¿Qué está pasando?"),
 * chronological Event & Round History Feed ("¿Qué pasó?"),
 * Human vs AI keyboard controls, and Live Map Editor.
 */

(() => {
  const $ = (id) => document.getElementById(id);

  const audio = new window.HeistAudio();
  const canvas = $("museum-canvas");
  const renderer = new window.MuseumRenderer(canvas, audio);

  const chartCanvas = $("chart-canvas");
  const compassCanvas = $("compass-canvas");
  const netCanvas = $("net-canvas");

  let ws = null;
  let reconnectTimer = null;
  let history = [];
  let latestState = null;
  let lastModelsJson = "";
  let toastTimer = null;
  let timelineItems = [];
  let lastNarratorFrame = 0;

  // Human keyboard state
  const keysDown = new Set();
  let lastHumanAction = -1;
  let humanModeActive = false;

  // Live map editor state
  let editorTool = "none";

  const ACTION_SPANISH = {
    0: "ESPERAR en sigilo",
    1: "avanzar al Norte (↑)",
    2: "avanzar al Noreste (↗)",
    3: "avanzar al Este (→)",
    4: "avanzar al Sureste (↘)",
    5: "avanzar al Sur (↓)",
    6: "avanzar al Suroeste (↙)",
    7: "avanzar al Oeste (←)",
    8: "avanzar al Noroeste (↖)",
  };

  function send(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(obj));
    }
  }

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 3000);
  }

  // ───────────────────────────────────────────────────────────────────────────
  // Live Tactical Narrator & Chronological Timeline ("Qué pasa y qué pasó")
  // ───────────────────────────────────────────────────────────────────────────

  function pushTimeline(kind, tag, htmlText) {
    timelineItems.unshift({ kind, tag, htmlText });
    if (timelineItems.length > 42) timelineItems.pop();
    renderTimeline();
  }

  function renderTimeline() {
    const feed = $("timeline-feed");
    if (!timelineItems.length) {
      feed.innerHTML = `<div class="tl-empty">Esperando los primeros eventos del museo...</div>`;
      return;
    }
    feed.innerHTML = timelineItems
      .map(
        (it) =>
          `<div class="tl-item ${it.kind}"><span class="tl-time">${it.tag}</span><span>${it.htmlText}</span></div>`
      )
      .join("");
  }

  function ingestTimelineEvents(events, episode, step) {
    if (!events || !events.length) return;
    const tag = `Ep.${episode + 1}·#${step}`;
    for (const ev of events) {
      const who = ev.human ? "<strong>TÚ</strong>" : `Agente #${ev.agent_id}`;
      if (ev.type === "elim") {
        const causeTxt =
          ev.cause === "laser"
            ? "⚡ eliminado por <b>barrera láser</b> (-20)"
            : ev.cause === "guard"
              ? "👁 detectado por un <b>guardia</b> (-20)"
              : "📹 detectado por una <b>cámara</b> (-20)";
        pushTimeline("elim", tag, `${who} ${causeTxt}`);
      } else if (ev.type === "diamond") {
        pushTimeline("diamond", tag, `◆ ¡${who} <b>robó el Diamante</b>! (+28) — Ahora huye a Extracción`);
      } else if (ev.type === "escape") {
        pushTimeline("escape", tag, `🏆 ¡${who} completó un <b>ESCAPE LIMPIO</b>! (+55)`);
      }
    }
  }

  function updateRoundSummary(epRec) {
    if (!epRec) return;
    const prev = history.length >= 2 ? history[history.length - 2] : null;
    const deltaR = prev ? epRec.mean_reward - prev.mean_reward : 0;
    const trend =
      !prev
        ? ""
        : deltaR >= 1.5
          ? ` <span style="color:#34d399">(▲ +${deltaR.toFixed(1)} mejor que la anterior)</span>`
          : deltaR <= -1.5
            ? ` <span style="color:#fda4af">(▼ ${deltaR.toFixed(1)})</span>`
            : ` <span style="color:#94a3b8">(estable)</span>`;

    let verdict = "El escuadrón sigue mapeando peligros y ajustando pesos DQN.";
    if (epRec.escapes > 0) {
      verdict = `¡Éxito táctico! ${epRec.escapes} agente(s) completaron el robo y escaparon (${epRec.escape_rate}%).`;
    } else if (epRec.diamonds > 0) {
      verdict = `Buen avance: ${epRec.diamonds} agente(s) robaron el Diamante, ahora aprenden la ruta de regreso.`;
    } else if (epRec.mean_reward > 15) {
      verdict = "Ya superan la primera barrera láser y evitan parte del patio central.";
    }

    $("last-round-summary").innerHTML = `
      <div class="lr-title">📊 Qué pasó en la Ronda #${epRec.episode}</div>
      <div class="lr-body">
        Recompensa media: <strong>${epRec.mean_reward.toFixed(1)}</strong>${trend} ·
        ◆ <strong>${epRec.diamonds}</strong> robos ·
        ✓ <strong>${epRec.escapes}</strong> escapes ·
        ✕ <strong>${epRec.eliminations}</strong> eliminados.<br/>
        <span style="color:#94a3b8">${verdict}</span>
      </div>
    `;

    pushTimeline(
      "round",
      `Fin #${epRec.episode}`,
      `📊 <b>Ronda #${epRec.episode}</b>: Recomp. media <b>${epRec.mean_reward.toFixed(1)}</b> · ${epRec.diamonds} ◆ · ${epRec.escapes} escapes · ${epRec.eliminations} eliminados`
    );
  }

  function updateLiveNarrator(msg) {
    // Throttle narrator text updates slightly (~5 Hz) so prose stays comfortably readable
    const now = performance.now();
    if (now - lastNarratorFrame < 220) return;
    lastNarratorFrame = now;

    const r = msg.render;
    const a = msg.agent;
    const t = msg.totals;
    const tel = msg.telemetry;
    const badge = $("narrator-badge") || $("narrator-phase");

    // 1. Determine AI learning stage badge
    if (a.eval_mode) {
      badge.textContent = "🎯 SOLO DEMO (ε=0)";
      badge.className = "narrator-badge phase-master";
    } else if (t.best_escape_rate >= 30 || a.epsilon < 0.22) {
      badge.textContent = "🏆 ESTRATEGIA MAESTRA";
      badge.className = "narrator-badge phase-master";
    } else if (a.epsilon < 0.62 || t.diamonds > 0) {
      badge.textContent = "🧠 APRENDIENDO SIGILO";
      badge.className = "narrator-badge phase-learn";
    } else {
      badge.textContent = "🧪 EXPLORACIÓN INICIAL";
      badge.className = "narrator-badge";
    }

    // 2. Describe what is happening RIGHT NOW with the focused agent & squad
    const focused = r.agents.find((ag) => ag.focused && ag.alive);
    const deadNow = r.num_agents - r.alive_count - r.extracted_count;

    if (msg.control.burst_running) {
      $("narrator-headline").textContent = `Entrenamiento turbo activo (${msg.control.burst_done}/${msg.control.burst_target} episodios)...`;
      $("narrator-detail").textContent = `PyTorch está ejecutando miles de experiencias paralelas y ajustando la red Double Dueling DQN (${a.train_steps.toLocaleString()} pasos de gradiente).`;
      return;
    }

    if (focused && tel) {
      const actText = ACTION_SPANISH[tel.best_action] || "moverse";
      const goalTxt = focused.has_diamond
        ? "lleva el ◆ DIAMANTE y huye hacia la Extracción"
        : "infiltra el museo rumbo al ◆ Diamante";
      const whyWait =
        tel.best_action === 0
          ? " — detectó peligro cercano por LIDAR y espera el momento seguro."
          : ` (decisión DQN: ${actText}, valor V(s)=${tel.state_value.toFixed(1)}).`;

      $("narrator-headline").textContent = `Ahora: Agente Líder #${focused.id} ${goalTxt}${whyWait}`;
    } else {
      $("narrator-headline").textContent = `Ronda #${r.episode + 1} cerrando: preparando el siguiente escuadrón con pesos actualizados.`;
    }

    // 3. Squad live summary line
    const phaseTip = a.eval_mode
      ? "Modo demostración activo: cero decisiones aleatorias."
      : a.epsilon > 0.6
        ? `Exploración alta (ε=${a.epsilon.toFixed(2)}): prueban rutas al azar y aprenden de cada eliminación.`
        : `Explotando conocimiento (ε=${a.epsilon.toFixed(2)}): aplican lo aprendido sobre láseres y conos de visión.`;

    $("narrator-detail").textContent =
      `En esta ronda: ${r.alive_count} vivos, ${deadNow} eliminados, ${r.diamond_carriers} con diamante, ${r.extracted_count} escapes. ${phaseTip}`;
  }

  // ───────────────────────────────────────────────────────────────────────────
  // WebSocket Connection & State Sync
  // ───────────────────────────────────────────────────────────────────────────

  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);

    ws.onopen = () => {
      $("conn-dot").className = "status-dot online";
      $("conn-label").textContent = "PyTorch Backend Conectado";
    };

    ws.onclose = () => {
      $("conn-dot").className = "status-dot offline";
      $("conn-label").textContent = "Reconectando con Python...";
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

    if (msg.history) {
      history = msg.history;
      window.RLCharts.drawLearningChart(chartCanvas, history);
      if (history.length) {
        updateRoundSummary(history[history.length - 1]);
      }
    } else if (msg.new_episodes && msg.new_episodes.length) {
      for (const ep of msg.new_episodes) {
        history.push(ep);
        if (history.length > 350) history.shift();
        updateRoundSummary(ep);
      }
      window.RLCharts.drawLearningChart(chartCanvas, history);
    }

    if (msg.toast) showToast(msg.toast);

    const r = msg.render;
    const a = msg.agent;
    const c = msg.control;
    const t = msg.totals;

    // Render Museum Canvas + Events + Timeline
    renderer.ingestEvents(r.events);
    ingestTimelineEvents(r.events, r.episode, r.step);
    renderer.render(r);

    // Update live Narrator
    updateLiveNarrator(msg);

    // Header & Level info
    $("model-arch").textContent = `PyTorch Double Dueling DQN (${(a.total_params / 1000).toFixed(1)}k params · ${a.device.toUpperCase()})`;
    $("level-title").textContent = `${r.level_name}`;
    $("level-subtitle").textContent = r.level_subtitle;

    document.querySelectorAll(".lvl-btn").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.level) === r.level_id);
    });
    if (r.level_id === 0 && r.seed !== null && r.seed !== undefined && document.activeElement !== $("input-seed")) {
      $("input-seed").value = String(r.seed);
    }

    // Wave pills
    $("hud-alive").textContent = `${r.alive_count}/${r.num_agents}`;
    $("hud-diamonds").textContent = r.diamond_carriers;
    $("hud-escapes").textContent = r.extracted_count;
    $("hud-step").textContent = `${r.step}/${r.max_steps}`;

    // Playback & mode controls
    $("btn-pause").textContent = c.paused ? "▶" : "⏸";
    document.querySelectorAll(".spd-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.speed === c.speed);
    });

    humanModeActive = Boolean(c.human_enabled);
    $("btn-human").classList.toggle("active", humanModeActive);
    $("human-banner").classList.toggle("hidden", !humanModeActive);
    $("btn-eval").classList.toggle("active", Boolean(a.eval_mode));

    // Burst progress bar
    const burstWrap = $("burst-bar-wrap");
    const burstBtn = $("btn-burst");
    if (c.burst_running) {
      burstWrap.classList.remove("hidden");
      burstBtn.disabled = true;
      const pct = Math.round((100 * c.burst_done) / Math.max(1, c.burst_target));
      $("burst-bar-fill").style.width = `${pct}%`;
      $("burst-bar-text").textContent = `Entrenando Double Dueling DQN en PyTorch: ${c.burst_done} / ${c.burst_target} episodios (${pct}%)`;
    } else {
      burstWrap.classList.add("hidden");
      burstBtn.disabled = false;
    }

    // KPI Cards
    $("kpi-episode").textContent = r.episode;
    $("kpi-train-steps").textContent = `${a.train_steps.toLocaleString()} pasos grad.`;
    $("kpi-best-escape").textContent = `${t.best_escape_rate}%`;
    $("kpi-total-escapes").textContent = `${t.escapes} escapes · ${t.diamonds} ◆`;
    const epsDisplay = a.eval_mode ? "0.00 (Demo)" : a.epsilon.toFixed(3);
    $("kpi-epsilon").textContent = epsDisplay;
    $("eps-bar").style.width = `${Math.round((a.eval_mode ? 0 : a.epsilon) * 100)}%`;
    $("kpi-loss").textContent = a.loss.toFixed(3);
    $("kpi-buffer").textContent = `${(a.buffer_size / 1000).toFixed(1)}k / ${Math.round(a.buffer_capacity / 1000)}k exp.`;

    // Neural Brain Telemetry
    if (msg.telemetry) {
      $("hud-vval").textContent = `V(s): ${msg.telemetry.state_value.toFixed(1)}`;
      $("hud-action").textContent = `ACT: ${window.RLCharts.COMPASS_LABELS[msg.telemetry.best_action]}`;
      window.RLCharts.drawQCompass(compassCanvas, msg.telemetry);
      window.RLCharts.drawNeuralNet(netCanvas, msg.telemetry);
    }

    // Models dropdown sync + quick-load button for pre-trained model
    const mJson = JSON.stringify(msg.models || []);
    if (mJson !== lastModelsJson) {
      lastModelsJson = mJson;
      const sel = $("sel-models");
      const prev = sel.value;
      sel.innerHTML = "";
      const hasPretrained = (msg.models || []).some((m) => m.name === "nivel1_entrenado.pt");
      $("btn-quick-load").classList.toggle("hidden", !hasPretrained);

      if (!msg.models || !msg.models.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "— Sin modelos guardados —";
        sel.appendChild(opt);
      } else {
        for (const m of msg.models) {
          const opt = document.createElement("option");
          opt.value = m.name;
          opt.textContent = `${m.name} (${m.size_kb} KB)`;
          sel.appendChild(opt);
        }
        if (prev && msg.models.some((m) => m.name === prev)) sel.value = prev;
      }
    }
  }

  // ───────────────────────────────────────────────────────────────────────────
  // UI Controls & Tabs Wiring
  // ───────────────────────────────────────────────────────────────────────────

  document.querySelectorAll(".deck-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".deck-tab").forEach((b) => b.classList.toggle("active", b === btn));
      $("pane-log").classList.toggle("active", target === "log");
      $("pane-models").classList.toggle("active", target === "models");
    });
  });

  const genPopover = $("gen-world-popover");
  const genBtn = $("btn-gen-world");
  const seedInput = $("input-seed");

  function setGenPopoverOpen(open) {
    genPopover.classList.toggle("hidden", !open);
    genBtn.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      setTimeout(() => seedInput.focus(), 0);
    }
  }

  function submitProceduralSeed() {
    const raw = seedInput.value.trim();
    if (!raw || !/^-?\d+$/.test(raw)) {
      showToast("Ingresa una semilla numérica válida");
      seedInput.focus();
      return;
    }
    const seed = Number.parseInt(raw, 10);
    send({ cmd: "generate_world", seed });
    setGenPopoverOpen(false);
  }

  document.querySelectorAll(".lvl-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const lvl = Number(btn.dataset.level);
      if (lvl === 0) {
        const isClosed = genPopover.classList.contains("hidden");
        setGenPopoverOpen(isClosed);
        return;
      }
      setGenPopoverOpen(false);
      send({ cmd: "set_level", level: lvl });
    });
  });

  $("btn-generate-map").addEventListener("click", submitProceduralSeed);
  seedInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      submitProceduralSeed();
    } else if (ev.key === "Escape") {
      setGenPopoverOpen(false);
    }
  });

  document.addEventListener("click", (ev) => {
    if (genPopover.classList.contains("hidden")) return;
    if (!ev.target.closest(".level-tabs-wrap")) {
      setGenPopoverOpen(false);
    }
  });

  $("btn-pause").addEventListener("click", () => {
    const currentlyPaused = latestState?.control?.paused || false;
    send({ cmd: "pause", value: !currentlyPaused });
  });

  document.querySelectorAll(".spd-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      send({ cmd: "speed", value: btn.dataset.speed });
    });
  });

  $("btn-burst").addEventListener("click", () => {
    send({ cmd: "train_burst", episodes: 40 });
  });

  $("btn-quick-load").addEventListener("click", () => {
    send({ cmd: "load_model", name: "nivel1_entrenado.pt" });
    send({ cmd: "eval_mode", value: true });
    pushTimeline("round", "Modelo", "🏆 Cargado <b>nivel1_entrenado.pt</b> en Modo Demostración (ε=0)");
  });

  $("tog-lidar").addEventListener("click", (e) => {
    renderer.showLidar = !renderer.showLidar;
    e.currentTarget.classList.toggle("active", renderer.showLidar);
  });

  $("tog-cones").addEventListener("click", (e) => {
    renderer.showCones = !renderer.showCones;
    e.currentTarget.classList.toggle("active", renderer.showCones);
  });

  $("tog-trails").addEventListener("click", (e) => {
    renderer.showTrails = !renderer.showTrails;
    e.currentTarget.classList.toggle("active", renderer.showTrails);
  });

  $("tog-sound").addEventListener("click", (e) => {
    const on = audio.toggle();
    e.currentTarget.classList.toggle("active", on);
    e.currentTarget.textContent = on ? "🔊 Sonido ON" : "🔇 Sonido";
  });

  $("btn-human").addEventListener("click", () => {
    send({ cmd: "human_mode", value: !humanModeActive });
  });

  $("btn-eval").addEventListener("click", () => {
    const cur = latestState?.agent?.eval_mode || false;
    send({ cmd: "eval_mode", value: !cur });
  });

  $("sel-squad").addEventListener("change", (e) => {
    send({ cmd: "set_squad", count: Number(e.target.value) });
  });

  $("btn-save-model").addEventListener("click", () => {
    const name = $("input-model-name").value.trim() || `museo_nivel${latestState?.render?.level_id || 1}`;
    send({ cmd: "save_model", name });
  });

  $("btn-load-model").addEventListener("click", () => {
    const name = $("sel-models").value;
    if (!name) {
      showToast("Primero guarda un modelo o selecciona uno");
      return;
    }
    send({ cmd: "load_model", name });
  });

  $("btn-reset-brain").addEventListener("click", () => {
    timelineItems = [];
    renderTimeline();
    $("last-round-summary").innerHTML = `
      <div class="lr-title">📊 Resumen de la última ronda</div>
      <div class="lr-body">Red neuronal reiniciada a cero. Observa en la bitácora cómo comienza desde la exploración inicial.</div>
    `;
    send({ cmd: "reset_brain" });
  });

  $("btn-reset-map").addEventListener("click", () => {
    send({ cmd: "editor_reset_map" });
  });

  // Presentation Guide Modal
  $("btn-guide").addEventListener("click", () => $("guide-modal").classList.remove("hidden"));
  $("btn-close-guide").addEventListener("click", () => $("guide-modal").classList.add("hidden"));
  $("guide-modal").addEventListener("click", (e) => {
    if (e.target.id === "guide-modal") $("guide-modal").classList.add("hidden");
  });

  // ───────────────────────────────────────────────────────────────────────────
  // Live Map Editor ("Modo Profesor")
  // ───────────────────────────────────────────────────────────────────────────

  const EDITOR_HINTS = {
    pillar: "🛠️ EDITOR: Haz clic en el plano para colocar un PILAR (ocluye conos y recalcula rutas)",
    laser: "🛠️ EDITOR: Haz clic y ARRASTRA para instalar una BARRERA LÁSER temporizada",
    camera: "🛠️ EDITOR: Haz clic para instalar una CÁMARA de vigilancia rotativa",
    erase: "🛠️ EDITOR: Haz clic sobre un pilar, láser o cámara para ELIMINARLO",
  };

  document.querySelectorAll(".ed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      editorTool = btn.dataset.tool;
      renderer.editorTool = editorTool;
      renderer.laserDragStart = null;
      document.querySelectorAll(".ed-btn").forEach((b) => b.classList.toggle("active", b === btn));
      const banner = $("editor-banner");
      if (editorTool === "none") {
        banner.classList.add("hidden");
        canvas.style.cursor = "default";
      } else {
        banner.textContent = EDITOR_HINTS[editorTool] || "";
        banner.classList.remove("hidden");
        canvas.style.cursor = "crosshair";
      }
    });
  });

  function canvasCoords(ev) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((ev.clientX - rect.left) / rect.width) * renderer.logicalW,
      y: ((ev.clientY - rect.top) / rect.height) * renderer.logicalH,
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
  // Human vs AI Keyboard Input (WASD / Arrow Keys -> 9 Discrete Actions)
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

  // Connect!
  connect();
})();
