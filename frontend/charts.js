/**
 * Real-time Scientific RL Visualizations:
 * 1. Dual Learning Curve (Mean Episode Reward, Moving Average, Escape Rate %)
 * 2. Live Q-Value 9-Action Stealth Compass
 * 3. Live PyTorch Double Dueling Neural Network Activation Visualizer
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

function drawLearningChart(canvas, history) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const padL = 38;
  const padR = 32;
  const padT = 14;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  // Grid lines
  ctx.strokeStyle = "rgba(148, 163, 184, 0.1)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = padT + (plotH * i) / 4;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
  }

  if (!history || history.length < 2) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.fillText("Esperando episodios completados...", W / 2, H / 2 + 4);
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
    ctx.strokeStyle = "rgba(255,255,255,0.16)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, y0);
    ctx.lineTo(W - padR, y0);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Escape rate % area + line (emerald)
  ctx.beginPath();
  ctx.moveTo(xAt(0), padT + plotH);
  for (let i = 0; i < escapes.length; i++) ctx.lineTo(xAt(i), yPct(escapes[i]));
  ctx.lineTo(xAt(escapes.length - 1), padT + plotH);
  ctx.closePath();
  ctx.fillStyle = "rgba(16, 185, 129, 0.12)";
  ctx.fill();

  ctx.beginPath();
  for (let i = 0; i < escapes.length; i++) {
    const x = xAt(i);
    const y = yPct(escapes[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = "rgba(16, 185, 129, 0.85)";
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
  ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
  ctx.lineWidth = 1.3;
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
  ctx.lineWidth = 2.3;
  ctx.stroke();

  // Y-axis labels (Left = Reward, Right = Escape %)
  ctx.font = "9.5px 'JetBrains Mono', monospace";
  ctx.fillStyle = "#94a3b8";
  ctx.textAlign = "right";
  ctx.fillText(Math.round(maxR).toString(), padL - 5, padT + 7);
  ctx.fillText(Math.round(minR).toString(), padL - 5, padT + plotH);

  ctx.fillStyle = "#34d399";
  ctx.textAlign = "left";
  ctx.fillText("100%", W - padR + 3, padT + 7);
  ctx.fillText("0%", W - padR + 3, padT + plotH);

  // X-axis episode labels
  ctx.fillStyle = "#64748b";
  ctx.textAlign = "left";
  ctx.fillText(`Ep ${history[0].episode}`, padL, H - 6);
  ctx.textAlign = "right";
  ctx.fillText(`Ep ${history[history.length - 1].episode}`, W - padR, H - 6);
}

function drawQCompass(canvas, telemetry) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const cx = W / 2;
  const cy = H / 2;
  ctx.clearRect(0, 0, W, H);

  // Concentric radar rings
  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  ctx.lineWidth = 1;
  for (const r of [24, 46, 66]) {
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
  }

  if (!telemetry || !telemetry.q_values) return;
  const q = telemetry.q_values;
  const best = telemetry.best_action;
  const minQ = Math.min(...q);
  const maxQ = Math.max(...q);
  const span = Math.max(0.25, maxQ - minQ);

  // 8 directional petals
  for (let i = 1; i <= 8; i++) {
    const norm = (q[i] - minQ) / span; // [0, 1]
    const ang = COMPASS_ANGLES[i];
    const len = 22 + norm * 42;
    const isBest = i === best;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, len, ang - Math.PI / 9.5, ang + Math.PI / 9.5);
    ctx.closePath();
    ctx.fillStyle = isBest
      ? "rgba(245, 200, 75, 0.58)"
      : `rgba(56, 189, 248, ${0.14 + norm * 0.36})`;
    ctx.fill();
    ctx.strokeStyle = isBest ? "#f5c84b" : "rgba(56, 189, 248, 0.5)";
    ctx.lineWidth = isBest ? 2 : 1;
    ctx.stroke();

    // Direction label
    const lx = cx + Math.cos(ang) * 70;
    const ly = cy + Math.sin(ang) * 70;
    ctx.fillStyle = isBest ? "#f5c84b" : "#94a3b8";
    ctx.font = isBest ? "700 9.5px 'JetBrains Mono', monospace" : "600 8.5px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(COMPASS_LABELS[i], lx, ly);
    ctx.restore();
  }

  // Center WAIT node (action 0)
  const waitNorm = (q[0] - minQ) / span;
  const waitBest = best === 0;
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, 17, 0, Math.PI * 2);
  ctx.fillStyle = waitBest ? "#10b981" : `rgba(15, 23, 42, ${0.85 + waitNorm * 0.15})`;
  ctx.fill();
  ctx.strokeStyle = waitBest ? "#6ee7b7" : "rgba(148, 163, 184, 0.5)";
  ctx.lineWidth = waitBest ? 2.2 : 1.2;
  ctx.stroke();
  ctx.fillStyle = waitBest ? "#041a12" : "#cbd5e1";
  ctx.font = "700 8px 'JetBrains Mono', monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("WAIT", cx, cy);
  ctx.restore();
}

function drawNeuralNet(canvas, telemetry) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  if (!telemetry || !telemetry.layers || !telemetry.q_values) return;

  const q = telemetry.q_values;
  const minQ = Math.min(...q);
  const maxQ = Math.max(...q);
  const span = Math.max(0.25, maxQ - minQ);
  const qNorm = q.map((v) => (v - minQ) / span);

  const normArr = (arr) => {
    const mx = Math.max(0.15, ...arr);
    return arr.map((v) => Math.min(1, Math.max(0, v / mx)));
  };

  const layers = [
    telemetry.layers.input || [],
    normArr(telemetry.layers.h1 || []),
    normArr(telemetry.layers.h2 || []),
    qNorm,
  ];
  const xs = [24, 82, 140, 198];

  const pos = layers.map((vals, li) => {
    const count = vals.length;
    const marginY = 16;
    const step = count > 1 ? (H - marginY * 2) / (count - 1) : 0;
    return vals.map((v, ni) => ({
      x: xs[li],
      y: marginY + ni * step,
      v,
    }));
  });

  // Draw sparse active connections for aesthetic clarity
  for (let li = 0; li < pos.length - 1; li++) {
    const cur = pos[li];
    const nxt = pos[li + 1];
    for (let i = 0; i < cur.length; i++) {
      for (let j = 0; j < nxt.length; j++) {
        const strength = cur[i].v * nxt[j].v;
        if (strength < 0.14) continue;
        ctx.strokeStyle =
          li === 2 && j === telemetry.best_action
            ? `rgba(245, 200, 75, ${0.22 + strength * 0.65})`
            : li === 1
              ? `rgba(129, 140, 248, ${0.08 + strength * 0.34})`
              : `rgba(56, 189, 248, ${0.07 + strength * 0.34})`;
        ctx.lineWidth = li === 2 && j === telemetry.best_action ? 1.4 : 0.85;
        ctx.beginPath();
        ctx.moveTo(cur[i].x, cur[i].y);
        ctx.lineTo(nxt[j].x, nxt[j].y);
        ctx.stroke();
      }
    }
  }

  // Draw nodes
  for (let li = 0; li < pos.length; li++) {
    for (let i = 0; i < pos[li].length; i++) {
      const n = pos[li][i];
      const isOutBest = li === 3 && i === telemetry.best_action;
      ctx.beginPath();
      ctx.arc(n.x, n.y, isOutBest ? 5.2 : 3.8, 0, Math.PI * 2);
      ctx.fillStyle = isOutBest
        ? "#f5c84b"
        : li === 0
          ? `rgba(56, 189, 248, ${0.25 + n.v * 0.75})`
          : `rgba(129, 140, 248, ${0.22 + n.v * 0.78})`;
      ctx.fill();
      ctx.strokeStyle = isOutBest ? "#fff" : "rgba(255,255,255,0.22)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  //Tiny labels for output layer best action
  const bestNode = pos[3][telemetry.best_action];
  if (bestNode) {
    ctx.fillStyle = "#f5c84b";
    ctx.font = "700 8.5px 'JetBrains Mono', monospace";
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
