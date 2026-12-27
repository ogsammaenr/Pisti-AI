class SoundEngine {
  private ctx: AudioContext | null = null;
  private enabled = true;

  public setEnabled(enabled: boolean) {
    this.enabled = enabled;
  }

  public isEnabled(): boolean {
    return this.enabled;
  }

  private ensureContext(): AudioContext | null {
    if (!this.enabled || typeof window === 'undefined') return null;
    try {
      if (!this.ctx) {
        const AudioCtx =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext: typeof AudioContext })
            .webkitAudioContext;
        if (!AudioCtx) return null;
        this.ctx = new AudioCtx();
      }
      if (this.ctx.state === 'suspended') {
        void this.ctx.resume();
      }
      return this.ctx;
    } catch {
      return null;
    }
  }

  private playNoiseBurst(
    durationSec: number,
    filterFreq: number,
    q: number,
    gainPeak: number,
    delaySec = 0,
  ) {
    const ctx = this.ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime + delaySec;
    const bufferSize = Math.max(1, Math.floor(ctx.sampleRate * durationSec));
    const buffer = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < bufferSize; i++) {
      const env = Math.pow(1 - i / bufferSize, 1.8);
      data[i] = (Math.random() * 2 - 1) * env;
    }

    const source = ctx.createBufferSource();
    source.buffer = buffer;

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(filterFreq, now);
    filter.Q.setValueAtTime(q, now);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(gainPeak, now + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + durationSec);

    source.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    source.start(now);
    source.stop(now + durationSec + 0.01);
  }

  private playTone(
    freq: number,
    durationSec: number,
    type: OscillatorType,
    gainPeak: number,
    delaySec = 0,
  ) {
    const ctx = this.ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime + delaySec;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(gainPeak, now + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + durationSec);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + durationSec + 0.02);
  }

  /** Crisp paper flick when playing a card onto the felt */
  public playCardSnap() {
    this.playNoiseBurst(0.085, 1650, 1.1, 0.24);
    this.playTone(175, 0.055, 'triangle', 0.09);
  }

  /** Soft cascading riffle when dealing 4 cards */
  public playDeal() {
    for (let i = 0; i < 4; i++) {
      this.playNoiseBurst(0.06, 2100 + i * 160, 1.5, 0.14, i * 0.065);
    }
  }

  /** Warm sliding sweep when capturing a table pile */
  public playCapture() {
    this.playNoiseBurst(0.14, 1100, 0.9, 0.2);
    this.playTone(392, 0.14, 'sine', 0.08, 0.03);
    this.playTone(523.25, 0.18, 'sine', 0.09, 0.09);
  }

  /** Celebratory golden arpeggio for Pişti / Vale Pişti */
  public playPisti(isJackPisti: boolean) {
    this.playNoiseBurst(0.1, 1800, 1.0, 0.26);
    const notes = isJackPisti
      ? [523.25, 659.25, 783.99, 1046.5, 1318.5]
      : [523.25, 659.25, 783.99, 1046.5];
    notes.forEach((n, idx) => {
      this.playTone(n, 0.34, 'triangle', 0.13, idx * 0.065);
      this.playTone(n * 2, 0.22, 'sine', 0.04, idx * 0.065);
    });
  }

  /** Subtle glassy chime when requesting a Hint */
  public playHint() {
    this.playTone(698.46, 0.18, 'sine', 0.07);
    this.playTone(880, 0.24, 'sine', 0.08, 0.07);
  }

  /** Victory or Defeat chord at match end */
  public playMatchEnd(won: boolean) {
    if (won) {
      [523.25, 659.25, 783.99, 1046.5].forEach((n, i) => {
        this.playTone(n, 0.55, 'triangle', 0.11, i * 0.09);
      });
    } else {
      [392, 349.23, 311.13].forEach((n, i) => {
        this.playTone(n, 0.42, 'sine', 0.08, i * 0.12);
      });
    }
  }
}

export const soundEngine = new SoundEngine();
