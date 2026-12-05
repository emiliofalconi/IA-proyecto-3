/**
 * Synthesized Web Audio API stealth heist sound effects (zero external assets).
 */
class HeistAudio {
  constructor() {
    this.enabled = false;
    this.ctx = null;
    this.lastEventTime = 0;
  }

  toggle() {
    this.enabled = !this.enabled;
    if (this.enabled && !this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) this.ctx = new AudioCtx();
    }
    if (this.ctx && this.ctx.state === "suspended") {
      this.ctx.resume();
    }
    return this.enabled;
  }

  _canPlay(minGapMs = 65) {
    if (!this.enabled || !this.ctx) return false;
    const now = performance.now();
    if (now - this.lastEventTime < minGapMs) return false;
    this.lastEventTime = now;
    return true;
  }

  playElim(cause) {
    if (!this._canPlay(75)) return;
    const t = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();

    if (cause === "laser") {
      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(520, t);
      osc.frequency.exponentialRampToValueAtTime(95, t + 0.14);
    } else {
      osc.type = "triangle";
      osc.frequency.setValueAtTime(640, t);
      osc.frequency.setValueAtTime(420, t + 0.06);
    }
    gain.gain.setValueAtTime(0.08, t);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.16);

    osc.connect(gain);
    gain.connect(this.ctx.destination);
    osc.start(t);
    osc.stop(t + 0.16);
  }

  playDiamond() {
    if (!this._canPlay(60)) return;
    const t = this.ctx.currentTime;
    [880, 1174.6, 1568].forEach((freq, i) => {
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, t + i * 0.045);
      gain.gain.setValueAtTime(0.08, t + i * 0.045);
      gain.gain.exponentialRampToValueAtTime(0.001, t + i * 0.045 + 0.22);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(t + i * 0.045);
      osc.stop(t + i * 0.045 + 0.23);
    });
  }

  playEscape() {
    if (!this._canPlay(80)) return;
    const t = this.ctx.currentTime;
    [523.25, 659.25, 783.99, 1046.5].forEach((freq, i) => {
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, t + i * 0.06);
      gain.gain.setValueAtTime(0.09, t + i * 0.06);
      gain.gain.exponentialRampToValueAtTime(0.001, t + i * 0.06 + 0.28);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(t + i * 0.06);
      osc.stop(t + i * 0.06 + 0.3);
    });
  }
}

window.HeistAudio = HeistAudio;
