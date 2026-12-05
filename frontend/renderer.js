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

    // Load custom luxury museum artwork assets
    this.assets = {};
    this._loadAsset("floor", "/static/assets/museum_floor.jpg");
    this._loadAsset("display", "/static/assets/display_case.jpg");
    this._loadAsset("pillar", "/static/assets/marble_pillar.jpg");
    this._loadAsset("diamond", "/static/assets/diamond_gem.jpg");
  }

  _loadAsset(key, url) {
    const img = new Image();
    img.src = url;
    img.onload = () => {
      this.assets[key] = img;
    };
  }

  _setupHiDPI() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.canvas.width = Math.round(this.logicalW * dpr);
    this.canvas.height = Math.round(this.logicalH * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  ingestEvents(events) {
    if (!events || !events.length) return;
    for (const ev of events) {
      if (ev.type === "elim") {
        const col = ev.cause === "laser" ? "#ff2a55" : ev.cause === "guard" ? "#f59e0b" : "#c084fc";
        this._spawnBurst(ev.x, ev.y, col, 18);
        this.pulseRings.push({ x: ev.x, y: ev.y, r: 4, maxR: 40, color: col, alpha: 0.95 });
        const icon = ev.cause === "laser" ? "⚡ LÁSER" : ev.cause === "guard" ? "👁 GUARDIA" : "📹 CÁMARA";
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
        const txt = ev.human ? "🏆 ¡ESCAPASTE!" : "🏆 ¡ESCAPE +55!";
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
  }

  render(state) {
    if (!state) return;
    this.frameTick++;
    const ctx = this.ctx;
    const W = state.width || 900;
    const H = state.height || 560;

    // 1. Luxury Midnight Marble Floor Texture + Architectural Lighting
    this._drawMuseumFloor(ctx, W, H, state);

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

    // 6. Display Cases & Carved Marble Pillars (with custom art textures!)
    for (const obs of state.obstacles) {
      this._drawObstacle(ctx, obs);
    }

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
    this._updateAndDrawFX(ctx);

    // 13. Ambient Museum Vignette & Dynamic Alarm/Celebration Edge Glow
    this._drawAmbientOverlay(ctx, W, H);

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
    ctx.font = "700 9px 'JetBrains Mono', monospace";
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
      ctx.font = "700 16px 'Space Grotesk', sans-serif";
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
      ctx.font = "700 8.5px 'JetBrains Mono', monospace";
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

  _updateAndDrawFX(ctx) {
    // Pulse rings
    for (let i = this.pulseRings.length - 1; i >= 0; i--) {
      const r = this.pulseRings[i];
      r.r += 2.3;
      r.alpha *= 0.88;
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
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.x += p.vx;
      p.y += p.vy;
      p.vx *= 0.92;
      p.vy *= 0.92;
      p.life--;
      if (p.life <= 0) {
        this.particles.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.globalAlpha = p.life / p.maxLife;
      ctx.fillStyle = p.color;
      ctx.shadowColor = p.color;
      ctx.shadowBlur = 5;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Floating event badges
    for (let i = this.floatTexts.length - 1; i >= 0; i--) {
      const ft = this.floatTexts[i];
      ft.y -= 0.72;
      ft.life--;
      if (ft.life <= 0) {
        this.floatTexts.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.globalAlpha = Math.min(1, (ft.life / ft.maxLife) * 1.45);
      ctx.font = "700 11px 'JetBrains Mono', monospace";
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

  _drawAmbientOverlay(ctx, W, H) {
    // Cinematic museum edge vignette
    const vig = ctx.createRadialGradient(W / 2, H / 2, W * 0.34, W / 2, H / 2, W * 0.62);
    vig.addColorStop(0, "rgba(0,0,0,0)");
    vig.addColorStop(1, "rgba(2, 5, 12, 0.42)");
    ctx.fillStyle = vig;
    ctx.fillRect(0, 0, W, H);

    // Subtle crimson alarm strobe on detection
    if (this.alarmFlash > 0.02) {
      ctx.save();
      ctx.strokeStyle = `rgba(255, 42, 85, ${this.alarmFlash * 0.55})`;
      ctx.lineWidth = 10;
      ctx.strokeRect(5, 5, W - 10, H - 10);
      ctx.restore();
      this.alarmFlash *= 0.86;
    }

    // Subtle emerald-gold shimmer on diamond/escape
    if (this.celebrateFlash > 0.02) {
      ctx.save();
      ctx.strokeStyle = `rgba(52, 211, 153, ${this.celebrateFlash * 0.5})`;
      ctx.lineWidth = 8;
      ctx.strokeRect(4, 4, W - 8, H - 8);
      ctx.restore();
      this.celebrateFlash *= 0.88;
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

window.MuseumRenderer = MuseumRenderer;
