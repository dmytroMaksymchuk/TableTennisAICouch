// Frame thumbnails for the stroke film strip and phase snapshots. Each thumbnail is cropped around
// the player (from the 2D keypoints of that frame). When the video is available a hidden <video>
// grabs the real frame (one seek at a time, cached); otherwise, and until it arrives, the 2D
// skeleton is drawn so the thumbnail is never empty (mock mode, video failed).
import { useEffect, useRef, useState } from "react";
import type { Result } from "../types";

const TW = 150, TH = 200; // thumbnail pixels (3:4)

/** Crop box in source pixels around the player at frame f, 3:4, with margin. */
export function cropBox(result: Result, f: number): [number, number, number, number] {
  const { width: W, height: H } = result.video;
  const pose = result.pose2d[Math.min(result.pose2d.length - 1, Math.max(0, f))] ?? [];
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of pose) {
    if (!p || p[2] < 0.2) continue;
    x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]);
    y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]);
  }
  if (!Number.isFinite(x0)) return [0, 0, W, H];
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  let h = Math.max(y1 - y0, (x1 - x0) * (TH / TW)) * 1.3; // room for the racket
  h = Math.min(h, H);
  const w = Math.min(W, h * (TW / TH));
  h = w * (TH / TW);
  const x = Math.min(W - w, Math.max(0, cx - w / 2));
  const y = Math.min(H - h, Math.max(0, cy - h / 2));
  return [x, y, w, h];
}

type Req = { key: string; time: number; crop: [number, number, number, number]; resolve: (url: string | null) => void; priority: boolean };

class FrameGrabber {
  private video: HTMLVideoElement;
  private queue: Req[] = [];
  private busy = false;
  private broken = false;
  private cache = new Map<string, Promise<string | null>>();
  private canvas = document.createElement("canvas");

  constructor(src: string) {
    const v = document.createElement("video");
    v.muted = true;
    v.playsInline = true;
    v.preload = "auto";
    v.crossOrigin = "anonymous";
    v.src = src;
    v.onerror = () => { this.broken = true; this.flush(); };
    this.video = v;
    this.canvas.width = TW;
    this.canvas.height = TH;
  }

  get(key: string, time: number, crop: [number, number, number, number], priority = false): Promise<string | null> {
    const hit = this.cache.get(key);
    if (hit) return hit;
    const p = new Promise<string | null>((resolve) => {
      const r: Req = { key, time, crop, resolve, priority };
      if (priority) this.queue.unshift(r);
      else {
        // keep the normal queue in time order: forward seeks can reuse decoded frames
        const i = this.queue.findIndex((q) => !q.priority && q.time > time);
        if (i < 0) this.queue.push(r); else this.queue.splice(i, 0, r);
      }
    });
    this.cache.set(key, p);
    void this.pump();
    return p;
  }

  private flush() {
    for (const r of this.queue.splice(0)) r.resolve(null);
  }

  private async pump() {
    if (this.busy) return;
    this.busy = true;
    try {
      while (this.queue.length) {
        if (this.broken) { this.flush(); break; }
        const r = this.queue.shift()!;
        r.resolve(await this.grab(r));
      }
    } finally {
      this.busy = false;
    }
  }

  private grab(r: Req): Promise<string | null> {
    const v = this.video;
    return new Promise((resolve) => {
      let done = false;
      const finish = (ok: boolean) => {
        if (done) return;
        done = true;
        v.removeEventListener("seeked", onSeek);
        clearTimeout(timer);
        if (!ok) return resolve(null);
        try {
          const ctx = this.canvas.getContext("2d")!;
          const [x, y, w, h] = r.crop;
          ctx.drawImage(v, x, y, w, h, 0, 0, TW, TH);
          resolve(this.canvas.toDataURL("image/jpeg", 0.78));
        } catch {
          resolve(null);
        }
      };
      const onSeek = () => finish(true);
      const timer = window.setTimeout(() => finish(false), 8000);
      v.addEventListener("seeked", onSeek);
      v.currentTime = r.time;
    });
  }
}

const grabbers = new Map<string, FrameGrabber>();
function grabberFor(src: string | null): FrameGrabber | null {
  if (!src || typeof document === "undefined") return null;
  let g = grabbers.get(src);
  if (!g) { g = new FrameGrabber(src); grabbers.set(src, g); }
  return g;
}

function drawSkeleton(cv: HTMLCanvasElement, result: Result, f: number, crop: [number, number, number, number], over: boolean) {
  const ctx = cv.getContext("2d")!;
  const [x, y, w] = crop;
  const s = TW / w;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  if (!over) {
    const g = ctx.createLinearGradient(0, 0, 0, TH);
    g.addColorStop(0, "#102030"); g.addColorStop(1, "#0a141b");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, TW, TH);
  }
  const pose = result.pose2d[f];
  if (!pose) return;
  ctx.setTransform(s, 0, 0, s, -x * s, -crop[1] * s);
  ctx.lineCap = "round";
  ctx.lineWidth = (over ? 2 : 3.2) / s;
  const joints = result.skeleton.joints;
  for (const [i, j] of result.skeleton.bones) {
    const a = pose[i], b = pose[j];
    if (!a || !b || Math.min(a[2], b[2]) < 0.2) continue;
    const side = joints[i][0] === joints[j][0] ? joints[i][0] : "c";
    ctx.strokeStyle = side === "r" ? "rgba(249,115,22,0.9)" : side === "l" ? "rgba(56,189,248,0.9)" : "rgba(226,232,240,0.85)";
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
  }
  void y;
}

/** A cropped frame of the player at frame f. */
export function FrameThumb({ result, src, frame, className, priority, alt }: { result: Result; src: string | null; frame: number; className?: string; priority?: boolean; alt: string }) {
  const cv = useRef<HTMLCanvasElement>(null);
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    const crop = cropBox(result, frame);
    if (cv.current) drawSkeleton(cv.current, result, frame, crop, false);
    setUrl(null);
    // server-side thumbnail (cropped + cached by the backend); fall back to grabbing frames in the browser
    const m = src?.match(/^(\/api\/jobs\/[^/]+)\/video$/);
    if (m) {
      let alive = true;
      const u = `${m[1]}/thumbs/${Math.round(frame)}.jpg`;
      const img = new Image();
      img.onload = () => { if (alive) setUrl(u); };
      img.onerror = () => {
        const g = grabberFor(src);
        if (!g || !alive) return;
        const { fps } = result.video;
        const t = (result.frames.t[frame] ?? frame / fps) + 0.5 / fps;
        void g.get(`${frame}`, t, crop, priority).then((v) => { if (alive) setUrl(v); });
      };
      img.src = u;
      return () => { alive = false; };
    }
    const g = grabberFor(src);
    if (!g) return;
    let alive = true;
    const { fps } = result.video;
    const t = (result.frames.t[frame] ?? frame / fps) + 0.5 / fps; // middle of the frame → exact frame
    void g.get(`${frame}`, t, crop, priority).then((u) => { if (alive) setUrl(u); });
    return () => { alive = false; };
  }, [result, src, frame, priority]);
  return (
    <div className={`thumb ${className ?? ""}`} role="img" aria-label={alt}>
      <canvas ref={cv} width={TW} height={TH} style={{ opacity: url ? 0 : 1 }} />
      {url && <img src={url} alt="" draggable={false} />}
    </div>
  );
}
