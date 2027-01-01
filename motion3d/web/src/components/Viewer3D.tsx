import { useEffect, useRef, useState } from "react";
import type { Result } from "../types";
import type { Clock } from "../util/clock";
import { extrapolateTime, poseAt, timeToFramePos } from "../util/interp";
import { playingHandIndex, trailRange } from "../util/logic";
import { SkeletonRig, Stage, Trail, type ViewPreset } from "./stage3d";

export const COLOR_RIGHT = 0xf97316;
export const COLOR_LEFT = 0x38bdf8;

export function ViewButtons({ onView }: { onView: (v: ViewPreset) => void }) {
  return (
    <div className="viewbtns">
      {(["side", "front", "top", "persp"] as ViewPreset[]).map((v) => (
        <button key={v} className="btn tiny" onClick={() => onView(v)}>{v === "persp" ? "3/4" : v}</button>
      ))}
    </div>
  );
}

export function Viewer3D({ result, clock }: { result: Result; clock: Clock }) {
  const host = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Stage | null>(null);
  const [invalid, setInvalid] = useState(false);

  useEffect(() => {
    const el = host.current!;
    let stage: Stage;
    try {
      stage = new Stage(el);
    } catch {
      el.textContent = "3D view needs WebGL, which is not available in this browser.";
      return;
    }
    stageRef.current = stage;
    const rig = new SkeletonRig(result.skeleton.joints, result.skeleton.bones, { color: COLOR_RIGHT, leftColor: COLOR_LEFT });
    stage.scene.add(rig.group);
    const trail = new Trail(Math.ceil(result.video.fps * 0.6) + 2);
    stage.scene.add(trail.line);
    const hand = playingHandIndex(result.skeleton.joints, result.subject.handedness);
    const lh = result.skeleton.joints.indexOf("l_hip"), rh = result.skeleton.joints.indexOf("r_hip");
    const { fps, n_frames } = result.video;
    const times = result.frames.t;
    const nF = Math.min(n_frames, result.pose3d.length);
    const buf = result.pose3d[0]?.map((p) => p.slice()) ?? [];
    let lastPos = -1;
    let lastTrailF = -1;
    // clock ticks come once per presented video frame; between them (slow motion, 120 Hz screens) the
    // pose is interpolated at the extrapolated media time so the skeleton moves smoothly
    let tickTime = clock.time;
    let tickWall = performance.now();
    let raf = 0;
    const draw = (t: number) => {
      const pos = timeToFramePos(t, fps, nF, times);
      if (Math.abs(pos - lastPos) < 1e-4) return;
      lastPos = pos;
      const f = Math.min(nF - 1, Math.round(pos));
      const p = poseAt(result.pose3d, result.frames.valid, pos, buf);
      rig.update(p);
      if (p && lh >= 0 && rh >= 0) stage.follow((p[lh][0] + p[rh][0]) / 2, (p[lh][2] + p[rh][2]) / 2);
      if (hand >= 0 && f !== lastTrailF) {
        lastTrailF = f;
        const [a, b] = trailRange(f, fps, result.strokes, 0.5);
        const pts: number[][] = [];
        for (let k = a; k <= b; k++) if (result.frames.valid[k] !== false) pts.push(result.pose3d[k][hand]);
        trail.set(pts);
      }
      setInvalid(result.frames.valid[f] === false);
      stage.render();
    };
    const loop = () => {
      raf = 0;
      if (!clock.playing) return;
      draw(extrapolateTime(tickTime, tickWall, performance.now(), clock.rate, true, 1 / fps));
      raf = requestAnimationFrame(loop);
    };
    const onTick = () => {
      tickTime = clock.time;
      tickWall = performance.now();
      draw(tickTime);
      if (clock.playing && !raf) raf = requestAnimationFrame(loop);
    };
    draw(clock.time);
    const unsub = clock.subscribe(onTick);
    return () => { unsub(); cancelAnimationFrame(raf); stage.dispose(); stageRef.current = null; };
  }, [result, clock]);

  return (
    <div className="viewer3d">
      <div ref={host} className="viewer3d-canvas" />
      <ViewButtons onView={(v) => stageRef.current?.setView(v)} />
      <div className="viewer-legend small">
        <span><i style={{ background: "#f97316" }} /> right</span>
        <span><i style={{ background: "#38bdf8" }} /> left</span>
        <span><i style={{ background: "#f59e0b" }} /> hand trail</span>
      </div>
      {invalid && <div className="viewer-flag">not tracked in this frame — showing last good pose</div>}
    </div>
  );
}
