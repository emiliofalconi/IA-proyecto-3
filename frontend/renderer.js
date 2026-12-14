/**
 * AAA Architectural Noir-Heist HTML5 Canvas Renderer.
 * Combines custom generated luxury museum textures (obsidian marble floor,
 * ornate glass display cases, carved Art Deco marble pillars, glowing sapphire diamond)
 * with high-detail procedural stealth characters, volumetric occluded lighting cones,
 * plasma lasers, sparks, ambient alarm vignette, and live map editor previews.
 */
class MuseumRenderer {
  constructor(canvas, audio) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.audio = audio;
    this.logicalW = 900;
    this.logicalH = 560;
    this._backingW = 0;
    this._backingH = 0;
    this._dpr = 1;
    this._cssW = this.logicalW;
    this._cssH = this.logicalH;
    this._resizeObserver = null;
    this._setupHiDPI();

    this.showLidar = true;
    this.showCones = true;
    this.showTrails = true;

    this.particles = [];
    this.floatTexts = [];
    this.pulseRings = [];
    this.alarmFlash = 0;
    this.celebrateFlash = 0;

    this.editorTool = "none";
    this.hoverPos = null;
    this.laserDragStart = null;
    this.frameTick = 0;

    // Interpolation queue & timing
    this._queue = [];
    this._lastPushTime = null;
    this._emaInterval = null;
    this._targetDelay = 52;
    this._delay = 52;
    this._lastFrameTime = null;
    this._tabWasHidden = false;

    // Offscreen caches & vignette cache
    this._floorCanvas = null;
    this._floorKey = null;
    this._obstaclesCanvas = null;
    this._obsKey = null;
    this._vignetteGrad = null;
    this._vignetteKey = null;

    if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
      document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
          this._tabWasHidden = true;
        } else if (this._tabWasHidden) {
          this._tabWasHidden = false;
          if (this._queue.length > 1) {
            this._queue = [this._queue[this._queue.length - 1]];
          }
          this._lastFrameTime = null;
          this._lastPushTime = null;
        }
      });
    }

    // Load custom luxury museum artwork assets
    this.assets = {};
    this._loadAsset("floor", "/static/assets/museum_floor.jpg");
    this._loadAsset("display", "/static/assets/display_case.jpg");
    this._loadAsset("pillar", "/static/assets/marble_pillar.jpg");
    this._loadAsset("diamond", "/static/assets/diamond_gem.jpg");
  }

  _loadAsset(key, url) {
    if (typeof Image === "undefined") return;
    const img = new Image();
    img.src = url;
    img.onload = () => {
      this.assets[key] = img;
    };
  }

  _setupHiDPI() {
    const rect = typeof this.canvas.getBoundingClientRect === "function" ? this.canvas.getBoundingClientRect() : null;
    const cssW = this.canvas.clientWidth || (rect && rect.width) || this.logicalW;
    const cssH = this.canvas.clientHeight || (rect && rect.height) || this.logicalH;
    this._cssW = cssW;
    this._cssH = cssH;
    this._updateCanvasSize(cssW, cssH);

    if (!this._resizeObserver && typeof ResizeObserver === "function") {
      this._resizeObserver = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const cr = entry.contentRect;
          if (cr && cr.width > 0 && cr.height > 0) {
            this._cssW = cr.width;
            this._cssH = cr.height;
            this._updateCanvasSize(cr.width, cr.height);
          }
        }
      });
      this._resizeObserver.observe(this.canvas);
    }
  }

  _updateCanvasSize(cssW, cssH) {
    if (!cssW || !cssH || cssW <= 0 || cssH <= 0) return;
    const dpr = Math.min(2, (typeof window !== "undefined" && window.devicePixelRatio) || 1);
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (targetW <= 0 || targetH <= 0) return;
    if (
      this._backingW === targetW &&
      this._backingH === targetH &&
      this._dpr === dpr &&
      this.canvas.width === targetW &&
      this.canvas.height === targetH
    ) {
      return;
    }
    this._backingW = targetW;
    this._backingH = targetH;
    this._dpr = dpr;
    this.canvas.width = targetW;
    this.canvas.height = targetH;
    this.ctx.setTransform(targetW / this.logicalW, 0, 0, targetH / this.logicalH, 0, 0);
  }

  _syncDpr() {
    const dpr = Math.min(2, (typeof window !== "undefined" && window.devicePixelRatio) || 1);
    if (dpr !== this._dpr && this._cssW > 0 && this._cssH > 0) {
      this._updateCanvasSize(this._cssW, this._cssH);
    }
  }

  _computeFloorKey(state) {
    const W = state.width || this.logicalW;
    const H = state.height || this.logicalH;
    const dx = state.diamond ? state.diamond[0] : 0;
    const dy = state.diamond ? state.diamond[1] : 0;
    return `${W},${H},${dx},${dy}`;
  }

  _computeObsKey(state) {
    const W = state.width || this.logicalW;
    const H = state.height || this.logicalH;
    const obs = state.obstacles;
    if (!obs || !obs.length) return `${W},${H}|`;
    let key = `${W},${H}|`;
    for (let i = 0; i < obs.length; i++) {
      const o = obs[i];
      key += `${o.x},${o.y},${o.w},${o.h},${o.kind};`;
    }
    return key;
  }

  pushState(state) {
    if (!state) return;
    const now = performance.now();
    const entry = {
      state,
      t: now,
      floorKey: this._computeFloorKey(state),
      obsKey: this._computeObsKey(state),
    };

    if (typeof document !== "undefined" && document.hidden) {
      this._tabWasHidden = true;
      this._queue = [entry];
      this._lastPushTime = null;
    } else {
      if (this._lastPushTime !== null) {
        const interval = now - this._lastPushTime;
        if (interval > 0 && interval <= 500) {
          this._emaInterval = this._emaInterval === null ? interval : this._emaInterval * 0.8 + interval * 0.2;
          this._targetDelay = Math.max(40, Math.min(200, 1.3 * this._emaInterval));
        }
      }
      this._lastPushTime = now;
      this._queue.push(entry);
      while (this._queue.length > 8) {
        this._queue.shift();
      }
    }

    this.ingestEvents(state.events);
  }

  frame(nowMs) {
    if (this._queue.length === 0) return;
    const now = typeof nowMs === "number" ? nowMs : performance.now();
    const rawDt = this._lastFrameTime === null ? 0 : now - this._lastFrameTime;
    const dtMs = Math.max(0, Math.min(100, rawDt));
    this._lastFrameTime = now;

    this._syncDpr();

    if (dtMs > 0) {
      const k = 1 - Math.exp(-(dtMs / 1000) * 4);
      this._delay = Math.max(40, Math.min(200, this._delay + (this._targetDelay - this._delay) * k));
    }

    const tickDelta = (dtMs / 1000) * 30;
    this.frameTick += tickDelta;

    const q = this._queue;
    const playback = now - this._delay;
    let drawState;
    let floorKey;
    let obsKey;

    if (q.length === 1 || playback <= q[0].t) {
      drawState = q[0].state;
      floorKey = q[0].floorKey;
      obsKey = q[0].obsKey;
    } else if (playback >= q[q.length - 1].t) {
      if (q.length > 1) q.splice(0, q.length - 1);
      drawState = q[0].state;
      floorKey = q[0].floorKey;
      obsKey = q[0].obsKey;
    } else {
      let idx = 0;
      for (let i = 0; i < q.length - 1; i++) {
        if (q[i].t <= playback && playback <= q[i + 1].t) {
          idx = i;
          break;
        }
      }
      if (idx > 0) q.splice(0, idx);
      const a = q[0];
      const b = q[1];
      if (!this._canInterpolate(a.state, b.state)) {
        const useB = playback >= b.t;
        const chosen = useB ? b : a;
        drawState = chosen.state;
        floorKey = chosen.floorKey;
        obsKey = chosen.obsKey;
      } else {
        const span = b.t - a.t;
        const alpha = span > 0 ? Math.max(0, Math.min(1, (playback - a.t) / span)) : 1;
        drawState = alpha <= 0 ? a.state : this._interpolateState(a.state, b.state, alpha);
        floorKey = a.floorKey;
        obsKey = a.obsKey;
      }
    }

    this._renderScene(drawState, tickDelta, floorKey, obsKey);
  }

  _canInterpolate(sA, sB) {
    if (sA.episode !== sB.episode) return false;
    if (sA.level_id !== sB.level_id) return false;
    if ((sA.seed ?? null) !== (sB.seed ?? null)) return false;
    if (typeof sA.step === "number" && typeof sB.step === "number" && sB.step < sA.step) return false;
    return true;
  }

  _lerpAngle(a0, a1, t) {
    const diff = Math.atan2(Math.sin(a1 - a0), Math.cos(a1 - a0));
    return a0 + diff * t;
  }

  _interpolateState(sA, sB, t) {
    const bAgentsById = new Map();
    if (sB.agents) {
      for (let i = 0; i < sB.agents.length; i++) {
        bAgentsById.set(sB.agents[i].id, sB.agents[i]);
      }
    }
    let focusedA = null;
    let focusedB = null;
    const agents = sA.agents
      ? sA.agents.map((agA) => {
          if (agA.focused && agA.alive) focusedA = agA;
          if (!agA.alive) return agA;
          const agB = bAgentsById.get(agA.id);
          if (!agB) return agA;
          const ix = agA.x + (agB.x - agA.x) * t;
          const iy = agA.y + (agB.y - agA.y) * t;
          const ifacing = this._lerpAngle(agA.facing, agB.facing, t);
          const trail = agA.trail && agA.trail.length > 0 ? agA.trail.concat([[ix, iy]]) : agA.trail;
          return { ...agA, x: ix, y: iy, facing: ifacing, trail };
        })
      : sA.agents;

    if (focusedA && sB.agents) {
      for (let i = 0; i < sB.agents.length; i++) {
        const agB = sB.agents[i];
        if (agB.focused) {
          focusedB = agB;
          break;
        }
      }
    }

    let focused_rays = sA.focused_rays;
    if (
      focusedA &&
      focusedB &&
      focusedA.id === focusedB.id &&
      sA.focused_rays &&
      sB.focused_rays &&
      sA.focused_rays.length > 0 &&
      sA.focused_rays.length === sB.focused_rays.length
    ) {
      focused_rays = sA.focused_rays.map((rA, i) => {
        const rB = sB.focused_rays[i];
        return {
          ...rA,
          x2: rA.x2 + (rB.x2 - rA.x2) * t,
          y2: rA.y2 + (rB.y2 - rA.y2) * t,
        };
      });
    }

    const bGuardsById = new Map();
    if (sB.guards) {
      for (let i = 0; i < sB.guards.length; i++) {
        const g = sB.guards[i];
        bGuardsById.set(g.id != null ? g.id : i, g);
      }
    }
    const guards = sA.guards
      ? sA.guards.map((gA, i) => {
          const gB = bGuardsById.get(gA.id != null ? gA.id : i);
          if (!gB) return gA;
          const cone =
            gA.cone && gB.cone && gA.cone.length === gB.cone.length
              ? gA.cone.map((pA, k) => {
                  const pB = gB.cone[k];
                  return [pA[0] + (pB[0] - pA[0]) * t, pA[1] + (pB[1] - pA[1]) * t];
                })
              : gA.cone;
          return {
            ...gA,
            x: gA.x + (gB.x - gA.x) * t,
            y: gA.y + (gB.y - gA.y) * t,
            facing: this._lerpAngle(gA.facing, gB.facing, t),
            cone,
          };
        })
      : sA.guards;

    const bCamsById = new Map();
    if (sB.cameras) {
      for (let i = 0; i < sB.cameras.length; i++) {
        const c = sB.cameras[i];
        bCamsById.set(c.id != null ? c.id : i, c);
      }
    }
    const cameras = sA.cameras
      ? sA.cameras.map((cA, i) => {
          const cB = bCamsById.get(cA.id != null ? cA.id : i);
          if (!cB) return cA;
          const cone =
            cA.cone && cB.cone && cA.cone.length === cB.cone.length
              ? cA.cone.map((pA, k) => {
                  const pB = cB.cone[k];
                  return [pA[0] + (pB[0] - pA[0]) * t, pA[1] + (pB[1] - pA[1]) * t];
                })
              : cA.cone;
          return {
            ...cA,
            facing: this._lerpAngle(cA.facing, cB.facing, t),
            cone,
          };
        })
      : sA.cameras;

    let human = sA.human;
    if (sA.human && sB.human && sA.human.alive) {
      const hA = sA.human;
      const hB = sB.human;
      const hx = hA.x + (hB.x - hA.x) * t;
      const hy = hA.y + (hB.y - hA.y) * t;
      const hfacing = this._lerpAngle(hA.facing, hB.facing, t);
      const htrail = hA.trail && hA.trail.length > 0 ? hA.trail.concat([[hx, hy]]) : hA.trail;
      human = { ...hA, x: hx, y: hy, facing: hfacing, trail: htrail };
    }

    const bLasersById = new Map();
    if (sB.lasers) {
      for (let i = 0; i < sB.lasers.length; i++) {
        const ls = sB.lasers[i];
        bLasersById.set(ls.id != null ? ls.id : i, ls);
      }
    }
    const lasers = sA.lasers
      ? sA.lasers.map((lA, i) => {
          const lB = bLasersById.get(lA.id != null ? lA.id : i);
          if (!lB) return lA;
          const pA = lA.phase || 0;
          const pB = lB.phase || 0;
          if (lA.active === lB.active && lA.warning === lB.warning && pB >= pA) {
            return { ...lA, phase: pA + (pB - pA) * t };
          }
          return lA;
        })
      : sA.lasers;

    return {
      ...sA,
      agents,
      guards,
      cameras,
      human,
      lasers,
      focused_rays,
    };
  }

  ingestEvents(events) {
    if (!events || !events.length) return;
    for (const ev of events) {
      if (ev.type === "elim") {
        const col = ev.cause === "laser" ? "#ff2a55" : ev.cause === "guard" ? "#f59e0b" : "#c084fc";
        this._spawnBurst(ev.x, ev.y, col, 18);
        this.pulseRings.push({ x: ev.x, y: ev.y, r: 4, maxR: 40, color: col, alpha: 0.95 });
        const icon = ev.cause === "laser" ? "LÁSER" : ev.cause === "guard" ? "GUARDIA" : "CÁMARA";
        const label = ev.human ? "¡CAZADO!" : `${icon} -20`;
        this.floatTexts.push({ x: ev.x, y: ev.y - 12, text: label, color: col, life: 42, maxLife: 42 });
        this.alarmFlash = Math.min(1.0, this.alarmFlash + 0.35);
        this.audio?.playElim(ev.cause);
      } else if (ev.type === "diamond") {
        this._spawnBurst(ev.x, ev.y, "#38bdf8", 24);
        this._spawnBurst(ev.x, ev.y, "#f5c84b", 10);
        this.pulseRings.push({ x: ev.x, y: ev.y, r: 6, maxR: 58, color: "#38bdf8", alpha: 1.0 });
        this.floatTexts.push({ x: ev.x, y: ev.y - 16, text: "◆ DIAMANTE +28", color: "#7dd3fc", life: 52, maxLife: 52 });
        this.celebrateFlash = Math.min(1.0, this.celebrateFlash + 0.3);
        this.audio?.playDiamond();
      } else if (ev.type === "escape") {
        this._spawnBurst(ev.x, ev.y, "#10b981", 28);
        this._spawnBurst(ev.x, ev.y, "#f5c84b", 16);
        this.pulseRings.push({ x: ev.x, y: ev.y, r: 8, maxR: 68, color: "#34d399", alpha: 1.0 });
        const txt = ev.human ? "¡ESCAPASTE!" : "¡ESCAPE +55!";
        this.floatTexts.push({ x: ev.x, y: ev.y - 16, text: txt, color: "#6ee7b7", life: 60, maxLife: 60 });
        this.celebrateFlash = Math.min(1.0, this.celebrateFlash + 0.55);
        this.audio?.playEscape();
      }
    }
  }

  _spawnBurst(x, y, color, count) {
    for (let i = 0; i < count; i++) {
      const ang = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.45;
      const spd = 1.4 + Math.random() * 3.8;
      this.particles.push({
        x,
        y,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd,
        color,
        life: 24 + Math.floor(Math.random() * 18),
        maxLife: 42,
        size: 1.6 + Math.random() * 2.5,
      });
    }
    if (this.particles.length > 250) {
      this.particles.splice(0, this.particles.length - 250);
    }
  }

  _createOffscreenCanvas() {
    if (typeof document !== "undefined" && typeof document.createElement === "function") {
      return document.createElement("canvas");
    }
    if (typeof OffscreenCanvas !== "undefined") {
      return new OffscreenCanvas(1, 1);
    }
    return null;
  }

  _drawCachedFloor(ctx, W, H, state, entryFloorKey) {
    if (!this._floorCanvas) {
      this._floorCanvas = this._createOffscreenCanvas();
    }
    if (!this._floorCanvas) {
      this._drawMuseumFloor(ctx, W, H, state);
      return;
    }
    const bw = this._backingW || Math.round(W * this._dpr);
    const bh = this._backingH || Math.round(H * this._dpr);
    const key = `${bw}x${bh}:${this._dpr}:${this.assets.floor ? 1 : 0}:${entryFloorKey}`;
    if (this._floorKey !== key) {
      if (this._floorCanvas.width !== bw) this._floorCanvas.width = bw;
      if (this._floorCanvas.height !== bh) this._floorCanvas.height = bh;
      const fctx = this._floorCanvas.getContext("2d");
      fctx.setTransform(bw / this.logicalW, 0, 0, bh / this.logicalH, 0, 0);
      fctx.clearRect(0, 0, W, H);
      this._drawMuseumFloor(fctx, W, H, state);
      this._floorKey = key;
    }
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(this._floorCanvas, 0, 0);
    ctx.restore();
  }

  _drawCachedObstacles(ctx, W, H, state, entryObsKey) {
    if (!this._obstaclesCanvas) {
      this._obstaclesCanvas = this._createOffscreenCanvas();
    }
    if (!this._obstaclesCanvas) {
      for (const obs of state.obstacles) {
        this._drawObstacle(ctx, obs);
      }
      return;
    }
    const bw = this._backingW || Math.round(W * this._dpr);
    const bh = this._backingH || Math.round(H * this._dpr);
    const obsAssets = (this.assets.display ? 1 : 0) | (this.assets.pillar ? 2 : 0);
    const key = `${bw}x${bh}:${this._dpr}:${obsAssets}:${entryObsKey}`;
    if (this._obsKey !== key) {
      if (this._obstaclesCanvas.width !== bw) this._obstaclesCanvas.width = bw;
      if (this._obstaclesCanvas.height !== bh) this._obstaclesCanvas.height = bh;
      const octx = this._obstaclesCanvas.getContext("2d");
      octx.setTransform(bw / this.logicalW, 0, 0, bh / this.logicalH, 0, 0);
      octx.clearRect(0, 0, W, H);
      for (const obs of state.obstacles) {
        this._drawObstacle(octx, obs);
      }
      this._obsKey = key;
    }
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(this._obstaclesCanvas, 0, 0);
    ctx.restore();
  }

  _renderScene(state, tickDelta, floorKey, obsKey) {
    if (!state) return;
    const ctx = this.ctx;
    const W = state.width || 900;
    const H = state.height || 560;
    const bw = this._backingW || Math.round(this.logicalW * this._dpr);
    const bh = this._backingH || Math.round(this.logicalH * this._dpr);
    ctx.setTransform(bw / this.logicalW, 0, 0, bh / this.logicalH, 0, 0);

    // 1. Luxury Midnight Marble Floor Texture + Architectural Lighting (cached)
    this._drawCachedFloor(ctx, W, H, state, floorKey);

    // 2. Royal Carpet Accent & Tactical Zones (Spawn, Extraction, Diamond Vault)
    const anyCarrying = (state.diamond_carriers || 0) > 0 || (state.human && state.human.has_diamond);
    this._drawZonePad(ctx, state.spawn[0], state.spawn[1], 32, "rgba(56, 189, 248, 0.14)", "rgba(56, 189, 248, 0.6)", "ENTRADA");
    this._drawExtractionPad(ctx, state.exit[0], state.exit[1], anyCarrying);
    this._drawDiamondPedestal(ctx, state.diamond[0], state.diamond[1], anyCarrying);

    // 3. Guard Patrol Routes (subtle tactical gold dashes)
    ctx.save();
    ctx.setLineDash([5, 6]);
    ctx.strokeStyle = "rgba(245, 158, 11, 0.2)";
    ctx.lineWidth = 1.4;
    for (const g of state.guards) {
      if (g.waypoints && g.waypoints.length >= 2) {
        ctx.beginPath();
        ctx.moveTo(g.waypoints[0][0], g.waypoints[0][1]);
        for (let i = 1; i < g.waypoints.length; i++) {
          ctx.lineTo(g.waypoints[i][0], g.waypoints[i][1]);
        }
        if (g.waypoints.length > 2) ctx.closePath();
        ctx.stroke();
      }
    }
    ctx.restore();

    // 4. Volumetric Occluded Vision Cones (Guards & Cameras)
    if (this.showCones) {
      for (const g of state.guards) {
        this._drawVisionCone(
          ctx,
          g.cone,
          g.x,
          g.y,
          g.alert ? "rgba(255, 42, 85, 0.48)" : "rgba(251, 191, 36, 0.27)",
          g.alert ? "rgba(255, 42, 85, 0.9)" : "rgba(251, 191, 36, 0.55)",
          false
        );
      }
      for (const c of state.cameras) {
        this._drawVisionCone(
          ctx,
          c.cone,
          c.x,
          c.y,
          c.alert ? "rgba(255, 42, 85, 0.48)" : "rgba(192, 132, 252, 0.25)",
          c.alert ? "rgba(255, 42, 85, 0.9)" : "rgba(192, 132, 252, 0.55)",
          true
        );
      }
    }

    // 5. Laser Barriers (Volumetric plasma beams + emitter pods)
    for (const ls of state.lasers) {
      this._drawLaser(ctx, ls);
    }

    // 6. Display Cases & Carved Marble Pillars (with custom art textures, cached!)
    this._drawCachedObstacles(ctx, W, H, state, obsKey);

    // 7. Guards & Security Cameras
    for (const g of state.guards) {
      this._drawGuard(ctx, g);
    }
    for (const c of state.cameras) {
      this._drawCamera(ctx, c);
    }

    // 8. Trails & Elimination Markers
    for (const a of state.agents) {
      if (this.showTrails && a.trail && a.trail.length > 1 && (a.alive || a.extracted)) {
        this._drawTrail(
          ctx,
          a.trail,
          a.has_diamond ? "rgba(245, 200, 75, 0.52)" : a.focused ? "rgba(56, 189, 248, 0.58)" : "rgba(56, 189, 248, 0.18)",
          a.focused ? 2.4 : 1.3
        );
      }
      if (!a.alive && !a.extracted && a.eliminated_by) {
        this._drawElimMarker(ctx, a.x, a.y, a.eliminated_by);
      }
    }

    // 9. Focused Agent LIDAR Rays
    if (this.showLidar && state.focused_rays && state.focused_rays.length) {
      const focused = state.agents.find((a) => a.focused && a.alive);
      if (focused) {
        this._drawLidar(ctx, focused, state.focused_rays);
      }
    }

    // 10. Alive Stealth Operatives
    for (const a of state.agents) {
      if (a.alive) {
        this._drawThief(ctx, a);
      }
    }

    // 11. Optional Human Player
    if (state.human) {
      if (this.showTrails && state.human.trail && state.human.trail.length > 1) {
        this._drawTrail(ctx, state.human.trail, "rgba(34, 211, 238, 0.65)", 2.8);
      }
      if (state.human.alive) {
        this._drawHumanThief(ctx, state.human);
      } else if (!state.human.extracted && state.human.eliminated_by) {
        this._drawElimMarker(ctx, state.human.x, state.human.y, state.human.eliminated_by);
      }
    }

    // 12. Particle FX, Pulse Rings, Floating Score Popups
    this._updateAndDrawFX(ctx, tickDelta);

    // 13. Ambient Museum Vignette & Dynamic Alarm/Celebration Edge Glow
    this._drawAmbientOverlay(ctx, W, H, tickDelta);

    // 14. Live Map Editor Ghost Preview
    if (this.editorTool !== "none" && this.hoverPos) {
      this._drawEditorPreview(ctx);
    }
  }

  _drawMuseumFloor(ctx, W, H, state) {
    // Base fallback gradient
    const bgGrad = ctx.createRadialGradient(W * 0.54, H * 0.5, 40, W * 0.5, H * 0.5, W * 0.68);
    bgGrad.addColorStop(0, "#101a2f");
    bgGrad.addColorStop(0.65, "#080e1c");
    bgGrad.addColorStop(1, "#04070f");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, W, H);

    // Draw custom luxury midnight marble texture inside walls
    if (this.assets.floor) {
      ctx.save();
      ctx.globalAlpha = 0.72;
      ctx.drawImage(this.assets.floor, 18, 18, W - 36, H - 36);
      ctx.restore();
    }

    // Soft architectural gallery spotlights (illuminating vault & central hallway)
    const spot1 = ctx.createRadialGradient(state.diamond[0], state.diamond[1], 12, state.diamond[0], state.diamond[1], 150);
    spot1.addColorStop(0, "rgba(56, 189, 248, 0.13)");
    spot1.addColorStop(0.55, "rgba(245, 200, 75, 0.05)");
    spot1.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = spot1;
    ctx.fillRect(18, 18, W - 36, H - 36);

    // Subtle blueprint coordinate ticks
    ctx.strokeStyle = "rgba(148, 163, 184, 0.055)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = 60; x < W - 18; x += 60) {
      ctx.moveTo(x, 18);
      ctx.lineTo(x, H - 18);
    }
    for (let y = 60; y < H - 18; y += 60) {
      ctx.moveTo(18, y);
      ctx.lineTo(W - 18, y);
    }
    ctx.stroke();

    // Luxury Art Deco outer stone walls with double gold molding
    const wallGrad = ctx.createLinearGradient(0, 0, W, H);
    wallGrad.addColorStop(0, "#1c2842");
    wallGrad.addColorStop(0.5, "#111a2e");
    wallGrad.addColorStop(1, "#18233a");
    ctx.fillStyle = wallGrad;
    ctx.fillRect(0, 0, W, 18);
    ctx.fillRect(0, H - 18, W, 18);
    ctx.fillRect(0, 0, 18, H);
    ctx.fillRect(W - 18, 0, 18, H);

    // Inner gold hairline + Art Deco corner brackets
    ctx.strokeStyle = "rgba(245, 200, 75, 0.52)";
    ctx.lineWidth = 1.6;
    ctx.strokeRect(18, 18, W - 36, H - 36);

    ctx.strokeStyle = "rgba(245, 200, 75, 0.2)";
    ctx.lineWidth = 1;
    ctx.strokeRect(13, 13, W - 26, H - 26);

    // Corner ornamental brass studs
    ctx.fillStyle = "#f5c84b";
    for (const [cx, cy] of [[10, 10], [W - 10, 10], [10, H - 10], [W - 10, H - 10]]) {
      ctx.beginPath();
      ctx.arc(cx, cy, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  _drawZonePad(ctx, x, y, r, fill, stroke, label) {
    const pulse = 0.5 + 0.5 * Math.sin(this.frameTick * 0.07);
    ctx.save();
    // Outer ring
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // Inner tactical icon
    ctx.beginPath();
    ctx.arc(x, y, r * 0.52, 0, Math.PI * 2);
    ctx.strokeStyle = `rgba(56, 189, 248, ${0.22 + pulse * 0.25})`;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Label pill
    this._drawBadge(ctx, x, y + r + 13, label, "rgba(7, 13, 25, 0.85)", "#7dd3fc");
    ctx.restore();
  }

  _drawExtractionPad(ctx, x, y, active) {
    const pulse = 0.5 + 0.5 * Math.sin(this.frameTick * 0.11);
    const rot = this.frameTick * (active ? 0.045 : 0.015);
    const r = 28 + (active ? pulse * 3.5 : 0);

    ctx.save();
    // Holographic glow aura
    if (active) {
      const aura = ctx.createRadialGradient(x, y, 4, x, y, 48);
      aura.addColorStop(0, "rgba(16, 185, 129, 0.35)");
      aura.addColorStop(1, "rgba(16, 185, 129, 0)");
      ctx.fillStyle = aura;
      ctx.beginPath();
      ctx.arc(x, y, 48, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = active ? `rgba(16, 185, 129, ${0.2 + pulse * 0.14})` : "rgba(16, 185, 129, 0.09)";
    ctx.fill();
    ctx.strokeStyle = active ? "#34d399" : "rgba(16, 185, 129, 0.45)";
    ctx.lineWidth = active ? 2.4 : 1.5;
    ctx.stroke();

    // Rotating segmented ring
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(rot);
    ctx.strokeStyle = active ? "#f5c84b" : "rgba(52, 211, 153, 0.4)";
    ctx.lineWidth = 2;
    for (let k = 0; k < 4; k++) {
      ctx.beginPath();
      ctx.arc(0, 0, r - 5, k * (Math.PI / 2) + 0.25, k * (Math.PI / 2) + 0.95);
      ctx.stroke();
    }
    ctx.restore();

    // Upward extraction chevrons
    ctx.strokeStyle = active ? "#a7f3d0" : "rgba(52, 211, 153, 0.65)";
    ctx.lineWidth = 2.2;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(x - 7, y + 2);
    ctx.lineTo(x, y - 6);
    ctx.lineTo(x + 7, y + 2);
    ctx.moveTo(x - 5, y + 8);
    ctx.lineTo(x, y + 1);
    ctx.lineTo(x + 5, y + 8);
    ctx.stroke();

    this._drawBadge(ctx, x, y + 40, active ? "✓ EXTRACCIÓN ACTIVA" : "EXTRACCIÓN", "rgba(6, 20, 16, 0.88)", active ? "#6ee7b7" : "#34d399");
    ctx.restore();
  }

  _drawDiamondPedestal(ctx, x, y, stolen) {
    const bob = Math.sin(this.frameTick * 0.085) * 2.5;
    const pulse = 0.5 + 0.5 * Math.sin(this.frameTick * 0.11);

    ctx.save();
    // Royal dark-crimson velvet vault carpet circle with gold trim
    const rugGrad = ctx.createRadialGradient(x, y, 10, x, y, 42);
    rugGrad.addColorStop(0, "rgba(127, 29, 29, 0.42)");
    rugGrad.addColorStop(0.75, "rgba(76, 15, 25, 0.34)");
    rugGrad.addColorStop(1, "rgba(245, 200, 75, 0.08)");
    ctx.beginPath();
    ctx.arc(x, y, 42, 0, Math.PI * 2);
    ctx.fillStyle = rugGrad;
    ctx.fill();
    ctx.strokeStyle = "rgba(245, 200, 75, 0.55)";
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Decorative velvet rope stanchions (6 gold posts around vault)
    for (let i = 0; i < 6; i++) {
      const ang = (Math.PI * 2 * i) / 6 + 0.3;
      const px = x + Math.cos(ang) * 41;
      const py = y + Math.sin(ang) * 41;
      ctx.fillStyle = "#f5c84b";
      ctx.beginPath();
      ctx.arc(px, py, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }

    // Polished obsidian-gold pedestal dais
    ctx.beginPath();
    ctx.arc(x, y, 22, 0, Math.PI * 2);
    ctx.fillStyle = "#0b1324";
    ctx.fill();
    ctx.strokeStyle = stolen ? "#f5c84b" : "#38bdf8";
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Custom high-craft Diamond artwork (screen-blended for pure luminescence!)
    if (this.assets.diamond) {
      ctx.save();
      ctx.globalCompositeOperation = "screen";
      const sz = 44 + pulse * 3;
      ctx.drawImage(this.assets.diamond, x - sz / 2, y - sz / 2 + bob, sz, sz);
      ctx.restore();
    } else {
      // Crisp vector fallback while image loads
      ctx.save();
      ctx.translate(x, y + bob);
      ctx.shadowColor = "#38bdf8";
      ctx.shadowBlur = 16;
      ctx.beginPath();
      ctx.moveTo(0, -14);
      ctx.lineTo(12, -3);
      ctx.lineTo(0, 14);
      ctx.lineTo(-12, -3);
      ctx.closePath();
      ctx.fillStyle = "#38bdf8";
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.restore();
    }

    // Animated rotating sparkle glint
    const glintAng = this.frameTick * 0.05;
    const gx = x + Math.cos(glintAng) * 14;
    const gy = y + Math.sin(glintAng) * 10 + bob;
    ctx.strokeStyle = `rgba(255, 255, 255, ${0.4 + pulse * 0.5})`;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(gx - 4, gy);
    ctx.lineTo(gx + 4, gy);
    ctx.moveTo(gx, gy - 4);
    ctx.lineTo(gx, gy + 4);
    ctx.stroke();

    this._drawBadge(ctx, x, y + 52, stolen ? "◆ ¡EN ROBO!" : "◆ DIAMANTE", "rgba(7, 13, 25, 0.88)", stolen ? "#f5c84b" : "#7dd3fc");
    ctx.restore();
  }

  _drawBadge(ctx, x, y, text, bg, color) {
    ctx.save();
    ctx.font = "700 11px 'Barlow Condensed', sans-serif";
    const tw = ctx.measureText(text).width + 10;
    ctx.fillStyle = bg;
    ctx.beginPath();
    ctx.roundRect(x - tw / 2, y - 7, tw, 14, 4);
    ctx.fill();
    ctx.strokeStyle = color + "55";
    ctx.lineWidth = 0.8;
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x, y + 0.5);
    ctx.restore();
  }

  _drawVisionCone(ctx, poly, ox, oy, fill, stroke, isCamera) {
    if (!poly || poly.length < 3) return;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(poly[0][0], poly[0][1]);
    for (let i = 1; i < poly.length; i++) {
      ctx.lineTo(poly[i][0], poly[i][1]);
    }
    ctx.closePath();

    // Multi-stop volumetric beam gradient
    const grad = ctx.createRadialGradient(ox, oy, 6, ox, oy, 185);
    grad.addColorStop(0, fill);
    grad.addColorStop(0.65, fill.replace(/0\.\d+\)/, "0.09)"));
    grad.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = grad;
    ctx.fill();

    // Subtle animated scanner wave arc inside camera cones
    if (isCamera) {
      ctx.clip();
      const waveR = ((this.frameTick * 2.4) % 180) + 12;
      ctx.strokeStyle = "rgba(216, 180, 254, 0.25)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(ox, oy, waveR, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.1;
    ctx.stroke();
    ctx.restore();
  }

  _drawLaser(ctx, ls) {
    ctx.save();

    if (ls.active) {
      // Triple-layer volumetric plasma laser beam
      ctx.shadowColor = "#ff2a55";
      ctx.shadowBlur = 18;
      ctx.strokeStyle = "rgba(255, 42, 85, 0.55)";
      ctx.lineWidth = 8;
      ctx.beginPath();
      ctx.moveTo(ls.x1, ls.y1);
      ctx.lineTo(ls.x2, ls.y2);
      ctx.stroke();

      ctx.shadowBlur = 8;
      ctx.strokeStyle = "#ff4d73";
      ctx.lineWidth = 3.4;
      ctx.beginPath();
      ctx.moveTo(ls.x1, ls.y1);
      ctx.lineTo(ls.x2, ls.y2);
      ctx.stroke();

      ctx.shadowBlur = 0;
      ctx.strokeStyle = "#fff1f4";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(ls.x1, ls.y1);
      ctx.lineTo(ls.x2, ls.y2);
      ctx.stroke();

      // Traveling plasma pulse bead along active beam
      const t = (this.frameTick * 0.06) % 1;
      const bx = ls.x1 + (ls.x2 - ls.x1) * t;
      const by = ls.y1 + (ls.y2 - ls.y1) * t;
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(bx, by, 2.5, 0, Math.PI * 2);
      ctx.fill();
    } else if (ls.warning) {
      // High-visibility flickering amber charge warning
      const blink = Math.floor(this.frameTick / 3) % 2 === 0;
      ctx.setLineDash([8, 5]);
      ctx.strokeStyle = blink ? "#fbbf24" : "rgba(245, 158, 11, 0.35)";
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      ctx.moveTo(ls.x1, ls.y1);
      ctx.lineTo(ls.x2, ls.y2);
      ctx.stroke();
      ctx.setLineDash([]);
    } else {
      // Safe open-passage dotted guide
      ctx.setLineDash([3, 8]);
      ctx.strokeStyle = "rgba(52, 211, 153, 0.28)";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(ls.x1, ls.y1);
      ctx.lineTo(ls.x2, ls.y2);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Armored wall-mounted laser emitter pods
    for (const [ex, ey] of [[ls.x1, ls.y1], [ls.x2, ls.y2]]) {
      ctx.fillStyle = "#0f172a";
      ctx.strokeStyle = ls.active ? "#ff2a55" : ls.warning ? "#f59e0b" : "#34d399";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(ex, ey, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = ls.active ? "#ff2a55" : ls.warning ? "#fbbf24" : "#34d399";
      ctx.beginPath();
      ctx.arc(ex, ey, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // Crisp timing pill at beam midpoint
    const mx = (ls.x1 + ls.x2) * 0.5;
    const my = (ls.y1 + ls.y2) * 0.5;
    const bw = 26;
    ctx.fillStyle = "rgba(5, 9, 18, 0.88)";
    ctx.beginPath();
    ctx.roundRect(mx - bw / 2 - 2, my - 5, bw + 4, 8, 3);
    ctx.fill();
    ctx.fillStyle = ls.active ? "#ff2a55" : ls.warning ? "#fbbf24" : "#10b981";
    ctx.fillRect(mx - bw / 2, my - 3, Math.max(2, bw * (1.0 - (ls.phase || 0))), 4);
    ctx.restore();
  }

  _drawObstacle(ctx, obs) {
    ctx.save();
    // Deep architectural drop shadow
    ctx.fillStyle = "rgba(0, 0, 0, 0.55)";
    ctx.beginPath();
    ctx.roundRect(obs.x + 6, obs.y + 7, obs.w, obs.h, 4);
    ctx.fill();

    // Base stone / vitrine body
    const baseGrad = ctx.createLinearGradient(obs.x, obs.y, obs.x + obs.w, obs.y + obs.h);
    baseGrad.addColorStop(0, "#1c2a44");
    baseGrad.addColorStop(1, "#0d1526");
    ctx.fillStyle = baseGrad;
    ctx.fillRect(obs.x, obs.y, obs.w, obs.h);

    // Draw custom luxury art texture preserving 1:1 square aspect ratio (no stretching!)
    const tex = obs.kind === "display" ? this.assets.display : this.assets.pillar;
    if (tex) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(obs.x + 1, obs.y + 1, obs.w - 2, obs.h - 2);
      ctx.clip();

      if (obs.h >= obs.w * 1.45) {
        // Tall vertical obstacle -> stack crisp square tiles cleanly
        const count = Math.max(2, Math.round(obs.h / obs.w));
        const tileH = obs.h / count;
        for (let k = 0; k < count; k++) {
          ctx.drawImage(tex, obs.x, obs.y + k * tileH, obs.w, tileH);
        }
      } else if (obs.w >= obs.h * 1.45) {
        // Wide horizontal obstacle -> tile horizontally
        const count = Math.max(2, Math.round(obs.w / obs.h));
        const tileW = obs.w / count;
        for (let k = 0; k < count; k++) {
          ctx.drawImage(tex, obs.x + k * tileW, obs.y, tileW, obs.h);
        }
      } else {
        // Square pillar/display
        ctx.drawImage(tex, obs.x, obs.y, obs.w, obs.h);
      }
      ctx.restore();
    }

    // Crisp rim highlight & glass sheen
    ctx.strokeStyle = obs.kind === "display" ? "rgba(125, 211, 252, 0.65)" : "rgba(245, 200, 75, 0.55)";
    ctx.lineWidth = 1.6;
    ctx.strokeRect(obs.x, obs.y, obs.w, obs.h);
    ctx.restore();
  }

  _drawGuard(ctx, g) {
    ctx.save();
    ctx.translate(g.x, g.y);

    // Contact shadow
    ctx.fillStyle = "rgba(0, 0, 0, 0.48)";
    ctx.beginPath();
    ctx.ellipse(2, 4, 13, 10, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.rotate(g.facing);

    // Broad tactical shoulders (top-down security officer)
    ctx.fillStyle = g.alert ? "#991b1b" : "#1e3a5f";
    ctx.strokeStyle = g.alert ? "#ff2a55" : "#f59e0b";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.roundRect(-8, -12, 14, 24, 6);
    ctx.fill();
    ctx.stroke();

    // Gold shoulder epaulets
    ctx.fillStyle = "#f5c84b";
    ctx.fillRect(-5, -10.5, 5, 3);
    ctx.fillRect(-5, 7.5, 5, 3);

    // Extended right hand holding tactical flashlight
    ctx.fillStyle = "#cbd5e1";
    ctx.fillRect(5, 3.5, 9, 3.5);
    ctx.fillStyle = g.alert ? "#ff2a55" : "#fef08a";
    ctx.shadowColor = g.alert ? "#ff2a55" : "#fde047";
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.arc(14.5, 5.2, 2.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;

    // Security officer peaked cap (head)
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.arc(0, 0, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#f5c84b";
    ctx.beginPath();
    ctx.arc(4.5, 0, 1.8, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();

    // Alert "!" floating icon when guard catches a thief
    if (g.alert) {
      ctx.save();
      ctx.fillStyle = "#ff2a55";
      ctx.shadowColor = "#ff2a55";
      ctx.shadowBlur = 10;
      ctx.font = "700 18px 'Barlow Condensed', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("!", g.x, g.y - 16);
      ctx.restore();
    }
  }

  _drawCamera(ctx, c) {
    ctx.save();
    ctx.translate(c.x, c.y);

    // Armored ceiling/wall turret base
    ctx.fillStyle = "#0f172a";
    ctx.strokeStyle = c.alert ? "#ff2a55" : "#c084fc";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(0, 0, 9.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.rotate(c.facing);
    // Camera optical housing
    ctx.fillStyle = "#cbd5e1";
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(0, -4.5, 13, 9, 2);
    ctx.fill();
    ctx.stroke();

    // Glass lens aperture
    ctx.fillStyle = c.alert ? "#ff2a55" : "#a855f7";
    ctx.fillRect(11, -3, 2.5, 6);

    // Blinking REC LED
    const ledOn = c.alert || Math.floor(this.frameTick / 14) % 2 === 0;
    ctx.fillStyle = ledOn ? "#ff2a55" : "#4c1d95";
    ctx.shadowColor = ledOn ? "#ff2a55" : "transparent";
    ctx.shadowBlur = ledOn ? 8 : 0;
    ctx.beginPath();
    ctx.arc(4, -2.2, 1.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  _drawTrail(ctx, trail, color, width) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(trail[0][0], trail[0][1]);
    for (let i = 1; i < trail.length; i++) {
      ctx.lineTo(trail[i][0], trail[i][1]);
    }
    ctx.stroke();
    ctx.restore();
  }

  _drawLidar(ctx, agent, rays) {
    ctx.save();
    for (const r of rays) {
      const d = r.danger || 0;
      let col = "rgba(56, 189, 248, 0.28)";
      let lw = 1;
      if (d >= 0.55) {
        col = "rgba(255, 42, 85, 0.82)";
        lw = 1.9;
      } else if (d >= 0.25) {
        col = "rgba(251, 191, 36, 0.65)";
        lw = 1.5;
      }
      ctx.strokeStyle = col;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(agent.x, agent.y);
      ctx.lineTo(r.x2, r.y2);
      ctx.stroke();

      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(r.x2, r.y2, d >= 0.4 ? 3.2 : 2.1, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  _drawThief(ctx, a) {
    ctx.save();
    ctx.translate(a.x, a.y);

    // Contact shadow
    ctx.fillStyle = "rgba(0, 0, 0, 0.45)";
    ctx.beginPath();
    ctx.ellipse(2, 3, 10, 8, 0, 0, Math.PI * 2);
    ctx.fill();

    // Tactical lock-on reticle for focused Leader AI #0
    if (a.focused) {
      const rot = this.frameTick * 0.035;
      ctx.save();
      ctx.rotate(rot);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
      ctx.lineWidth = 1.5;
      for (let k = 0; k < 4; k++) {
        ctx.beginPath();
        ctx.arc(0, 0, 17, k * (Math.PI / 2) + 0.25, k * (Math.PI / 2) + 1.0);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Golden aura when carrying diamond
    if (a.has_diamond) {
      const aura = ctx.createRadialGradient(0, 0, 4, 0, 0, 22);
      aura.addColorStop(0, "rgba(245, 200, 75, 0.32)");
      aura.addColorStop(1, "rgba(245, 200, 75, 0)");
      ctx.fillStyle = aura;
      ctx.beginPath();
      ctx.arc(0, 0, 22, 0, Math.PI * 2);
      ctx.fill();
    }

    // Stealth HOLD/WAIT emerald ring
    if (a.action === 0) {
      ctx.strokeStyle = "rgba(16, 185, 129, 0.72)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(0, 0, 13.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.rotate(a.facing);

    // Top-down stealth operative shoulders + hood
    const accent = a.has_diamond ? "#f5c84b" : a.id === 0 ? "#38bdf8" : a.explore ? "#818cf8" : "#22d3ee";
    ctx.fillStyle = a.has_diamond ? "#162e29" : "#0e172a";
    ctx.strokeStyle = accent;
    ctx.lineWidth = a.focused || a.has_diamond ? 2.1 : 1.5;
    ctx.beginPath();
    ctx.roundRect(-7, -9.5, 12, 19, 5);
    ctx.fill();
    ctx.stroke();

    // Stealth hood (head)
    ctx.fillStyle = "#172542";
    ctx.beginPath();
    ctx.arc(0, 0, 6.2, 0, Math.PI * 2);
    ctx.fill();

    // Glowing 3-lens night-vision tactical goggles
    ctx.fillStyle = a.has_diamond ? "#fde047" : accent;
    ctx.shadowColor = accent;
    ctx.shadowBlur = 7;
    ctx.beginPath();
    ctx.arc(5.5, -2.8, 1.4, 0, Math.PI * 2);
    ctx.arc(6.3, 0, 1.4, 0, Math.PI * 2);
    ctx.arc(5.5, 2.8, 1.4, 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;

    ctx.restore();

    // Floating badge for Leader AI #0 or Diamond Carrier
    if (a.has_diamond) {
      const bob = Math.sin(this.frameTick * 0.14 + a.id) * 1.5;
      ctx.save();
      ctx.fillStyle = "#38bdf8";
      ctx.shadowColor = "#38bdf8";
      ctx.shadowBlur = 9;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y - 22 + bob);
      ctx.lineTo(a.x + 5.5, a.y - 16 + bob);
      ctx.lineTo(a.x, a.y - 10 + bob);
      ctx.lineTo(a.x - 5.5, a.y - 16 + bob);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 0.8;
      ctx.stroke();
      ctx.restore();
    } else if (a.focused) {
      ctx.save();
      ctx.font = "700 10.5px 'Barlow Condensed', sans-serif";
      ctx.fillStyle = "#7dd3fc";
      ctx.textAlign = "center";
      ctx.fillText(a.action === 0 ? "LÍDER · SIGILO" : "LÍDER IA", a.x, a.y - 21);
      ctx.restore();
    }
  }

  _drawHumanThief(ctx, h) {
    ctx.save();
    ctx.translate(h.x, h.y);
    ctx.shadowColor = "#22d3ee";
    ctx.shadowBlur = 14;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.4;
    ctx.fillStyle = h.has_diamond ? "#059669" : "#0284c7";
    ctx.beginPath();
    ctx.roundRect(-8, -10.5, 14, 21, 6);
    ctx.fill();
    ctx.stroke();

    ctx.rotate(h.facing);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(5, -4, 4.5, 8);
    ctx.restore();

    this._drawBadge(ctx, h.x, h.y - 19, h.has_diamond ? "TÚ ◆" : "TÚ", "rgba(2, 132, 199, 0.92)", "#ffffff");
  }

  _drawElimMarker(ctx, x, y, cause) {
    ctx.save();
    const col = cause === "laser" ? "rgba(255, 42, 85, 0.65)" : cause === "guard" ? "rgba(245, 158, 11, 0.65)" : "rgba(192, 132, 252, 0.65)";
    ctx.fillStyle = "rgba(7, 11, 20, 0.55)";
    ctx.beginPath();
    ctx.arc(x, y, 8, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = col;
    ctx.lineWidth = 2.1;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(x - 4.5, y - 4.5);
    ctx.lineTo(x + 4.5, y + 4.5);
    ctx.moveTo(x + 4.5, y - 4.5);
    ctx.lineTo(x - 4.5, y + 4.5);
    ctx.stroke();
    ctx.restore();
  }

  _updateAndDrawFX(ctx, tickDelta = 1) {
    // Pulse rings
    for (let i = this.pulseRings.length - 1; i >= 0; i--) {
      const r = this.pulseRings[i];
      r.r += 2.3 * tickDelta;
      r.alpha *= Math.pow(0.88, tickDelta);
      if (r.r >= r.maxR || r.alpha < 0.04) {
        this.pulseRings.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.globalAlpha = r.alpha;
      ctx.strokeStyle = r.color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(r.x, r.y, r.r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // Particles
    const pDecay = Math.pow(0.92, tickDelta);
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.x += p.vx * tickDelta;
      p.y += p.vy * tickDelta;
      p.vx *= pDecay;
      p.vy *= pDecay;
      p.life -= tickDelta;
      if (p.life <= 0) {
        this.particles.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.globalAlpha = p.life / p.maxLife;
      ctx.fillStyle = p.color;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Floating event badges
    for (let i = this.floatTexts.length - 1; i >= 0; i--) {
      const ft = this.floatTexts[i];
      ft.y -= 0.72 * tickDelta;
      ft.life -= tickDelta;
      if (ft.life <= 0) {
        this.floatTexts.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.globalAlpha = Math.min(1, (ft.life / ft.maxLife) * 1.45);
      ctx.font = "700 13px 'Barlow Condensed', sans-serif";
      const tw = ctx.measureText(ft.text).width + 10;
      ctx.fillStyle = "rgba(5, 9, 18, 0.85)";
      ctx.beginPath();
      ctx.roundRect(ft.x - tw / 2, ft.y - 9, tw, 16, 4);
      ctx.fill();
      ctx.fillStyle = ft.color;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(ft.text, ft.x, ft.y - 0.5);
      ctx.restore();
    }
  }

  _drawAmbientOverlay(ctx, W, H, tickDelta = 1) {
    // Cinematic museum edge vignette (cached)
    const vKey = `${W}x${H}:${this._backingW}x${this._backingH}`;
    if (!this._vignetteGrad || this._vignetteKey !== vKey) {
      const vig = ctx.createRadialGradient(W / 2, H / 2, W * 0.34, W / 2, H / 2, W * 0.62);
      vig.addColorStop(0, "rgba(0,0,0,0)");
      vig.addColorStop(1, "rgba(2, 5, 12, 0.42)");
      this._vignetteGrad = vig;
      this._vignetteKey = vKey;
    }
    ctx.fillStyle = this._vignetteGrad;
    ctx.fillRect(0, 0, W, H);

    // Subtle crimson alarm strobe on detection
    if (this.alarmFlash > 0.02) {
      ctx.save();
      ctx.strokeStyle = `rgba(255, 42, 85, ${this.alarmFlash * 0.55})`;
      ctx.lineWidth = 10;
      ctx.strokeRect(5, 5, W - 10, H - 10);
      ctx.restore();
      this.alarmFlash *= Math.pow(0.86, tickDelta);
    }

    // Subtle emerald-gold shimmer on diamond/escape
    if (this.celebrateFlash > 0.02) {
      ctx.save();
      ctx.strokeStyle = `rgba(52, 211, 153, ${this.celebrateFlash * 0.5})`;
      ctx.lineWidth = 8;
      ctx.strokeRect(4, 4, W - 8, H - 8);
      ctx.restore();
      this.celebrateFlash *= Math.pow(0.88, tickDelta);
    }
  }

  _drawEditorPreview(ctx) {
    const { x, y } = this.hoverPos;
    ctx.save();
    if (this.editorTool === "pillar") {
      ctx.fillStyle = "rgba(56, 189, 248, 0.24)";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 4]);
      ctx.fillRect(x - 27, y - 27, 54, 54);
      ctx.strokeRect(x - 27, y - 27, 54, 54);
    } else if (this.editorTool === "camera") {
      ctx.fillStyle = "rgba(192, 132, 252, 0.35)";
      ctx.strokeStyle = "#c084fc";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(x, y, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else if (this.editorTool === "erase") {
      ctx.strokeStyle = "#ff2a55";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(x, y, 22, 0, Math.PI * 2);
      ctx.stroke();
    } else if (this.editorTool === "laser") {
      if (this.laserDragStart) {
        ctx.strokeStyle = "#ff2a55";
        ctx.lineWidth = 3.2;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(this.laserDragStart.x, this.laserDragStart.y);
        ctx.lineTo(x, y);
        ctx.stroke();
      } else {
        ctx.fillStyle = "#ff2a55";
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }
}

if (typeof window !== "undefined") {
  window.MuseumRenderer = MuseumRenderer;
}
