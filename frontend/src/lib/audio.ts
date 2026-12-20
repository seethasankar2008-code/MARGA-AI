/**
 * Web Speech API alert helper with strict mute control & per-code cooldown.
 */

let lastSpokenAt = new Map<string, number>();

export function speakWarning(code: string, text: string, muted: boolean, cooldownMs = 8000): boolean {
  if (muted) return false;
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return false;

  const now = Date.now();
  const prev = lastSpokenAt.get(code) ?? 0;
  if (now - prev < cooldownMs) return false;
  lastSpokenAt.set(code, now);

  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.rate = 1.04;
    utter.pitch = 1.0;
    utter.volume = 0.95;
    window.speechSynthesis.speak(utter);
    return true;
  } catch {
    return false;
  }
}

export function stopSpeech(): void {
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // ignore
    }
  }
}

export function playAlertBeep(severity: 'warning' | 'critical', muted: boolean): void {
  if (muted || typeof window === 'undefined') return;
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = severity === 'critical' ? 'sawtooth' : 'triangle';
    osc.frequency.value = severity === 'critical' ? 880 : 620;
    gain.gain.value = 0.08;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    const dur = severity === 'critical' ? 0.22 : 0.14;
    osc.stop(ctx.currentTime + dur);
    window.setTimeout(() => {
      void ctx.close().catch(() => {});
    }, 350);
  } catch {
    // ignore autoplay restriction errors
  }
}
