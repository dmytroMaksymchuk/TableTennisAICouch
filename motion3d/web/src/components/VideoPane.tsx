import { useEffect, useRef, useState } from "react";
import type { Result } from "../types";
import type { Clock } from "../util/clock";
import { timeToFrame } from "../util/logic";

const SIDE_COLOR = (n: string) => (n.startsWith("l_") ? "56,189,248" : n.startsWith("r_") ? "249,115,22" : "226,232,240");

export function VideoPane({ result, clock, src }: { result: Result; clock: Clock; src: string | null }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState<string | null>(src ? null : "no-video");
  const [showSkel, setShowSkel] = useState(true);
  const showRef = useRef(showSkel);
  showRef.current = showSkel;

  const { width: W, height: H, fps, n_frames } = result.video;

  useEffect(() => {
    if (!failed && videoRef.current) clock.attachVideo(videoRef.current);
    else clock.attachVideo(null);
    return () => clock.attachVideo(null);
  }, [clock, failed]);

  useEffect(() => {
    const cv = canvasRef.current!;
    const box = boxRef.current!;
    const ctx = cv.getContext("2d")!;
    const joints = result.skeleton.joints;
    const bones = result.skeleton.bones;
    let lastKey = "";
    const draw = (force = false) => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const cw = box.clientWidth, ch = box.clientHeight;
      const f = timeToFrame(clock.time, fps, Math.min(n_frames, result.pose2d.length), result.frames.t);
      const key = `${f}|${cw}|${ch}|${showRef.current}`;
      if (!force && key === lastKey) return;
      lastKey = key;
      if (cv.width !== Math.round(cw * dpr) || cv.height !== Math.round(ch * dpr)) {
        cv.width = Math.round(cw * dpr);
        cv.height = Math.round(ch * dpr);
      }
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, cv.width, cv.height);
      if (!showRef.current) return;
      // object-fit: contain mapping from source pixels to the box
      const s = Math.min(cw / W, ch / H);
      const ox = (cw - W * s) / 2, oy = (ch - H * s) / 2;
      ctx.setTransform(dpr * s, 0, 0, dpr * s, dpr * ox, dpr * oy);
      const pose = result.pose2d[f];
      if (!pose) return;
      const valid = result.frames.valid[f] !== false;
      const lw = Math.max(2, 3 / s);
      ctx.lineCap = "round";
      for (const [i, j] of bones) {
        const a = pose[i], b = pose[j];
        if (!a || !b) continue;
        const sc = Math.min(a[2], b[2]);
        if (sc < 0.2) continue;
        const side = joints[i].slice(0, 2) === joints[j].slice(0, 2) ? SIDE_COLOR(joints[i]) : SIDE_COLOR("c");
        ctx.strokeStyle = `rgba(${side},${valid ? 0.35 + 0.6 * sc : 0.25})`;
        ctx.lineWidth = lw;
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.stroke();
      }
      pose.forEach((p, i) => {
        if (p[2] < 0.2) return;
        ctx.fillStyle = `rgba(${SIDE_COLOR(joints[i])},${valid ? 0.5 + 0.5 * p[2] : 0.3})`;
        ctx.beginPath();
        ctx.arc(p[0], p[1], lw * 1.3, 0, Math.PI * 2);
        ctx.fill();
      });
    };
    draw(true);
    const unsub = clock.subscribe(() => draw());
    const ro = new ResizeObserver(() => draw(true));
    ro.observe(box);
    return () => { unsub(); ro.disconnect(); };
  }, [result, clock, W, H, fps, n_frames, showSkel]);

  return (
    <div className="videopane">
      <div ref={boxRef} className="videobox" style={{ aspectRatio: `${W} / ${H}` }}>
        {src && !failed && (
          <video
            ref={videoRef}
            src={src}
            playsInline
            muted
            preload="auto"
            onError={() => setFailed("error")}
            onClick={() => clock.toggle()}
          />
        )}
        {failed && (
          <div className="novideo" onClick={() => clock.toggle()}>
            <span>{failed === "no-video" ? "Synthetic data: no video, skeleton only" : "Video could not be loaded — showing the skeleton only"}</span>
          </div>
        )}
        <canvas ref={canvasRef} className="overlay" />
      </div>
      <label className="check small overlay-toggle">
        <input type="checkbox" checked={showSkel} onChange={(e) => setShowSkel(e.target.checked)} /> 2D skeleton
      </label>
    </div>
  );
}
