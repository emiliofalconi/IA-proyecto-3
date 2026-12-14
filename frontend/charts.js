/**
 * Real-time Scientific RL Visualizations:
 * 1. Dual Learning Curve (Mean Episode Reward, Moving Average, Escape Rate %)
 * 2. Live Q-Value 9-Action Stealth Compass
 * 3. Live PyTorch Double Dueling Neural Network Activation Visualizer
 *
 * All charts render at CSS size * min(devicePixelRatio, 2) and adapt to resizes.
 */

const COMPASS_LABELS = ["WAIT", "N", "NE", "E", "SE", "S", "SW", "W", "NW"];
const COMPASS_ANGLES = [
  null,
  -Math.PI / 2,
  -Math.PI / 4,
  0,
  Math.PI / 4,
  Math.PI / 2,
  (3 * Math.PI) / 4,
  Math.PI,
  (-3 * Math.PI) / 4,
];

const FONT_COND = "'Barlow Condensed', 'Barlow', system-ui, sans-serif";
const FONT_UI = "'Barlow', system-ui, sans-serif";

function syncCanvasSize(canvas) {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(1, Math.round(rect.width || canvas.clientWidth || 300));
  const cssH = Math.max(1, Math.round(rect.height || canvas.clientHeight || 140));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);

  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, W: cssW, H: cssH };
}

function drawLearningChart(canvas, history) {
  const { ctx, W, H } = syncCanvasSize(canvas);
  ctx.clearRect(0, 0, W, H);

  const padL = 36;
  const padR = 36;
  const padT = 14;
  const padB = 22;
  const plotW = Math.max(10, W - padL - padR);
  const plotH = Math.max(10, H - padT - padB);

  // Horizontal grid lines
  ctx.strokeStyle = "#1c2536";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = Math.round(padT + (plotH * i) / 4) + 0.5;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
  }

  if (!history || history.length < 2) {
    ctx.fillStyle = "#8b9bb4";
    ctx.font = `500 12px ${FONT_UI}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Esperando episodios completados...", W / 2, H / 2);
    return;
  }

  const rewards = history.map((h) => h.mean_reward);
  const escapes = history.map((h) => h.escape_rate);
  const minR = Math.min(-25, ...rewards);
  const maxR = Math.max(40, ...rewards);
  const spanR = Math.max(10, maxR - minR);

  // Moving average (window 8)
  const ma = rewards.map((_, i) => {
    const start = Math.max(0, i - 7);
    let sum = 0;
    for (let k = start; k <= i; k++) sum += rewards[k];
    return sum / (i - start + 1);
  });

  const xAt = (i) => padL + (plotW * i) / Math.max(1, history.length - 1);
  const yR = (v) => padT + plotH * (1 - (v - minR) / spanR);
  const yPct = (p) => padT + plotH * (1 - p / 100);

  // Zero reward baseline
  if (minR < 0 && maxR > 0) {
    const y0 = yR(0);
    ctx.strokeStyle = "#324058";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, y0);
    ctx.lineTo(W - padR, y0);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Escape rate % subtle area + line (emerald)
  ctx.beginPath();
  ctx.moveTo(xAt(0), padT + plotH);
  for (let i = 0; i < escapes.length; i++) ctx.lineTo(xAt(i), yPct(escapes[i]));
  ctx.lineTo(xAt(escapes.length - 1), padT + plotH);
  ctx.closePath();
  ctx.fillStyle = "rgba(16, 185, 129, 0.11)";
  ctx.fill();

  ctx.beginPath();
  for (let i = 0; i < escapes.length; i++) {
    const x = xAt(i);
    const y = yPct(escapes[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = "#10b981";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Raw mean episode reward (cyan)
  ctx.beginPath();
  for (let i = 0; i < rewards.length; i++) {
    const x = xAt(i);
    const y = yR(rewards[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = "rgba(56, 189, 248, 0.65)";
  ctx.lineWidth = 1.25;
  ctx.stroke();

  // Moving average reward (gold)
  ctx.beginPath();
  for (let i = 0; i < ma.length; i++) {
    const x = xAt(i);
    const y = yR(ma[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = "#f5c84b";
  ctx.lineWidth = 2.2;
  ctx.stroke();

  // Y-axis labels (Left = Reward, Right = Escape %)
  ctx.font = `600 11px ${FONT_COND}`;
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#8b9bb4";
  ctx.textAlign = "right";
  ctx.fillText(Math.round(maxR).toString(), padL - 6, padT + 4);
  ctx.fillText(Math.round(minR).toString(), padL - 6, padT + plotH - 2);

  ctx.fillStyle = "#10b981";
  ctx.textAlign = "left";
  ctx.fillText("100%", W - padR + 5, padT + 4);
  ctx.fillText("0%", W - padR + 5, padT + plotH - 2);

  // X-axis episode labels
  ctx.fillStyle = "#8b9bb4";
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillText(`Ronda ${history[0].episode}`, padL, H - 3);
  ctx.textAlign = "right";
  ctx.fillText(`Ronda ${history[history.length - 1].episode}`, W - padR, H - 3);
}

function drawQCompass(canvas, telemetry) {
  const { ctx, W, H } = syncCanvasSize(canvas);
  const cx = W / 2;
  const cy = H / 2;
  const maxR = Math.max(24, Math.min(W, H) * 0.38);
  ctx.clearRect(0, 0, W, H);

  // Concentric radar rings
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  for (const frac of [0.38, 0.7, 1.0]) {
    ctx.beginPath();
    ctx.arc(cx, cy, maxR * frac, 0, Math.PI * 2);
    ctx.stroke();
  }

  if (!telemetry || !telemetry.q_values || telemetry.q_values.length < 9) return;
  const q = telemetry.q_values;
  const best = telemetry.best_action;
  const minQ = Math.min(...q);
  const maxQ = Math.max(...q);
  const span = Math.max(0.25, maxQ - minQ);

  // 8 directional petals
  for (let i = 1; i <= 8; i++) {
    const norm = Math.max(0, Math.min(1, (q[i] - minQ) / span));
    const ang = COMPASS_ANGLES[i];
    const len = maxR * (0.34 + norm * 0.64);
    const isBest = i === best;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, len, ang - Math.PI / 9.5, ang + Math.PI / 9.5);
    ctx.closePath();
    ctx.fillStyle = isBest
      ? "rgba(245, 200, 75, 0.52)"
      : `rgba(56, 189, 248, ${0.14 + norm * 0.34})`;
    ctx.fill();
    ctx.strokeStyle = isBest ? "#f5c84b" : "rgba(56, 189, 248, 0.5)";
    ctx.lineWidth = isBest ? 1.8 : 1;
    ctx.stroke();

    // Direction label outside outer ring
    const labelDist = maxR + 10;
    const lx = cx + Math.cos(ang) * labelDist;
    const ly = cy + Math.sin(ang) * labelDist;
    ctx.fillStyle = isBest ? "#f5c84b" : "#8b9bb4";
    ctx.font = isBest ? `700 10.5px ${FONT_COND}` : `600 10px ${FONT_COND}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(COMPASS_LABELS[i], lx, ly);
    ctx.restore();
  }

  // Center WAIT node (action 0)
  const waitNorm = Math.max(0, Math.min(1, (q[0] - minQ) / span));
  const waitBest = best === 0;
  const waitR = Math.max(13, maxR * 0.31);
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, waitR, 0, Math.PI * 2);
  ctx.fillStyle = waitBest ? "#10b981" : `rgba(14, 19, 27, ${0.86 + waitNorm * 0.14})`;
  ctx.fill();
  ctx.strokeStyle = waitBest ? "#34d399" : "#324058";
  ctx.lineWidth = waitBest ? 2 : 1.2;
  ctx.stroke();
  ctx.fillStyle = waitBest ? "#08140f" : "#b0bdd1";
  ctx.font = `700 9.5px ${FONT_COND}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("WAIT", cx, cy);
  ctx.restore();
}

function drawNeuralNet(canvas, telemetry) {
  const { ctx, W, H } = syncCanvasSize(canvas);
  ctx.clearRect(0, 0, W, H);

  if (!telemetry || !telemetry.layers || !telemetry.q_values || telemetry.q_values.length < 9) return;

  const q = telemetry.q_values;
  const minQ = Math.min(...q);
  const maxQ = Math.max(...q);
  const span = Math.max(0.25, maxQ - minQ);
  const qNorm = q.map((v) => Math.max(0, Math.min(1, (v - minQ) / span)));

  const normArr = (arr) => {
    if (!arr || !arr.length) return [];
    const mx = Math.max(0.15, ...arr);
    return arr.map((v) => Math.min(1, Math.max(0, v / mx)));
  };

  const layers = [
    telemetry.layers.input || [],
    normArr(telemetry.layers.h1 || []),
    normArr(telemetry.layers.h2 || []),
    qNorm,
  ];

  // Relative X positions across canvas width, leaving room on the right for best action label
  const padL = Math.max(12, Math.round(W * 0.08));
  const padR = Math.max(36, Math.round(W * 0.19));
  const spanX = Math.max(32, W - padL - padR);
  const xs = [
    padL,
    padL + spanX * 0.33,
    padL + spanX * 0.67,
    padL + spanX,
  ];

  const marginY = Math.max(10, Math.round(H * 0.1));
  const pos = layers.map((vals, li) => {
    const count = vals.length;
    const step = count > 1 ? (H - marginY * 2) / (count - 1) : 0;
    return vals.map((v, ni) => ({
      x: xs[li],
      y: count > 1 ? marginY + ni * step : H / 2,
      v,
    }));
  });

  // Draw sparse active connections
  for (let li = 0; li < pos.length - 1; li++) {
    const cur = pos[li];
    const nxt = pos[li + 1];
    for (let i = 0; i < cur.length; i++) {
      for (let j = 0; j < nxt.length; j++) {
        const strength = cur[i].v * nxt[j].v;
        if (strength < 0.14) continue;
        const isBestOut = li === 2 && j === telemetry.best_action;
        ctx.strokeStyle = isBestOut
          ? `rgba(245, 200, 75, ${0.24 + strength * 0.62})`
          : li === 1
            ? `rgba(192, 132, 252, ${0.08 + strength * 0.34})`
            : `rgba(56, 189, 248, ${0.08 + strength * 0.34})`;
        ctx.lineWidth = isBestOut ? 1.4 : 0.85;
        ctx.beginPath();
        ctx.moveTo(cur[i].x, cur[i].y);
        ctx.lineTo(nxt[j].x, nxt[j].y);
        ctx.stroke();
      }
    }
  }

  // Draw nodes
  const baseR = Math.max(2.6, Math.min(3.8, H / 34));
  const bestR = baseR + 1.3;
  for (let li = 0; li < pos.length; li++) {
    for (let i = 0; i < pos[li].length; i++) {
      const n = pos[li][i];
      const isOutBest = li === 3 && i === telemetry.best_action;
      ctx.beginPath();
      ctx.arc(n.x, n.y, isOutBest ? bestR : baseR, 0, Math.PI * 2);
      ctx.fillStyle = isOutBest
        ? "#f5c84b"
        : li === 0
          ? `rgba(56, 189, 248, ${0.28 + n.v * 0.72})`
          : `rgba(192, 132, 252, ${0.24 + n.v * 0.76})`;
      ctx.fill();
      ctx.strokeStyle = isOutBest ? "#e6ecf5" : "rgba(230, 236, 245, 0.22)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  // Output layer best action label
  const bestNode = pos[3][telemetry.best_action];
  if (bestNode) {
    ctx.fillStyle = "#f5c84b";
    ctx.font = `700 10.5px ${FONT_COND}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(COMPASS_LABELS[telemetry.best_action], bestNode.x + 8, bestNode.y);
  }
}

window.RLCharts = {
  COMPASS_LABELS,
  drawLearningChart,
  drawQCompass,
  drawNeuralNet,
};
