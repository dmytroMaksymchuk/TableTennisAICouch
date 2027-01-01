// Single source of playback time for the results page. Drives the video element when one is
// attached and playable, otherwise runs its own clock (mock mode, or the video failed to load),
// so the 2D overlay, 3D view, charts and timeline always stay in sync.
import { useSyncExternalStore } from "react";

type Listener = () => void;

type RVFCVideo = HTMLVideoElement & {
  requestVideoFrameCallback?: (cb: (now: number, meta: { mediaTime: number }) => void) => number;
  cancelVideoFrameCallback?: (h: number) => void;
};

export class Clock {
  time = 0;
  playing = false;
  rate = 1;
  duration: number;
  loop: [number, number] | null = null;
  private video: RVFCVideo | null = null;
  private listeners = new Set<Listener>();
  private raf = 0;
  private vfc = 0;
  private last = 0;
  private version = 0;

  constructor(duration: number) {
    this.duration = duration;
  }

  subscribe = (l: Listener) => {
    this.listeners.add(l);
    return () => { this.listeners.delete(l); };
  };
  getVersion = () => this.version;

  private emit() {
    this.version++;
    for (const l of this.listeners) l();
  }

  attachVideo(v: HTMLVideoElement | null) {
    if (this.video === v) return;
    this.stopLoops();
    this.video = v as RVFCVideo | null;
    if (v) {
      v.playbackRate = this.rate;
      v.onplay = () => { this.playing = true; this.startLoops(); this.emit(); };
      v.onpause = () => { this.playing = false; this.syncFromVideo(); this.emit(); };
      v.onseeked = () => { if (!this.playing) { this.syncFromVideo(); this.emit(); } };
      v.onended = () => { this.playing = false; this.emit(); };
      // Backup for the stroke loop when frame callbacks stall (background tab, hidden pane):
      // timeupdate still fires a few times a second. Only wraps; never moves time otherwise.
      v.ontimeupdate = () => {
        if (this.playing && this.loop && (v.currentTime >= this.loop[1] || v.currentTime < this.loop[0] - 0.05)) this.seek(this.loop[0]);
      };
      if (this.playing) void v.play().catch(() => {});
    }
    if (this.playing) this.startLoops();
  }

  get usingVideo() {
    return !!this.video;
  }

  private syncFromVideo() {
    if (this.video) this.time = this.video.currentTime;
  }

  private startLoops() {
    cancelAnimationFrame(this.raf);
    const v = this.video;
    if (v && v.requestVideoFrameCallback) {
      const cb = (_now: number, meta: { mediaTime: number }) => {
        this.time = meta.mediaTime;
        this.checkLoop();
        this.emit();
        if (this.playing && this.video === v) this.vfc = v.requestVideoFrameCallback!(cb);
      };
      this.vfc = v.requestVideoFrameCallback(cb);
      return;
    }
    this.last = performance.now();
    const step = (now: number) => {
      if (!this.playing) return;
      if (this.video) {
        this.time = this.video.currentTime;
      } else {
        this.time += ((now - this.last) / 1000) * this.rate;
        if (this.time >= this.duration) {
          if (this.loop) this.time = this.loop[0];
          else { this.time = this.duration; this.playing = false; }
        }
      }
      this.last = now;
      this.checkLoop();
      this.emit();
      this.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  }

  private stopLoops() {
    cancelAnimationFrame(this.raf);
    if (this.video && this.vfc && this.video.cancelVideoFrameCallback) this.video.cancelVideoFrameCallback(this.vfc);
    this.vfc = 0;
  }

  private checkLoop() {
    if (!this.loop) return;
    const [a, b] = this.loop;
    if (this.time >= b || this.time < a - 0.05) this.seek(a, false);
  }

  play() {
    if (this.time >= this.duration - 1e-3) this.seek(this.loop ? this.loop[0] : 0, false);
    this.playing = true;
    if (this.video) void this.video.play().catch(() => { this.playing = false; this.emit(); });
    this.startLoops();
    this.emit();
  }

  pause() {
    this.playing = false;
    this.stopLoops();
    if (this.video) { this.video.pause(); this.syncFromVideo(); }
    this.emit();
  }

  toggle() {
    if (this.playing) this.pause(); else this.play();
  }

  seek(t: number, emit = true) {
    this.time = Math.min(this.duration, Math.max(0, t));
    if (this.video) this.video.currentTime = this.time;
    if (emit) this.emit();
  }

  setRate(r: number) {
    this.rate = r;
    if (this.video) this.video.playbackRate = r;
    this.emit();
  }

  setLoop(l: [number, number] | null) {
    this.loop = l;
    this.emit();
  }

  dispose() {
    this.stopLoops();
    this.listeners.clear();
    if (this.video) { this.video.onplay = this.video.onpause = this.video.onseeked = this.video.onended = this.video.ontimeupdate = null; }
  }
}

/** Re-render on every clock tick. Use in small components only. */
export function useClock(clock: Clock) {
  useSyncExternalStore(clock.subscribe, clock.getVersion);
  return clock;
}
