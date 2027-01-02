// One stroke in 3D, driven by a Clock. Camera is fixed per stroke; only the body moves.
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import type { Result, Stroke } from "../types";
import type { Clock } from "../util/clock";
import { extrapolateTime, poseAt, timeToFramePos } from "../util/interp";
import { frameToTime, playingHandIndex, poseAtRel, trailRange } from "../util/logic";
import type { Ghost } from "../util/ghost";
import { partsFor } from "../util/tips";
import { Bar, BodyRig, COL_GHOST, COL_TINT, FootDiscs, Stage, Trail, makeBall, makeBlade, makeTable, tableCentre, type Box, type ViewPreset } from "./stage3d";

export function strokeBox(result: Result, stroke: Stroke | null): Box {
  const a = stroke ? stroke.frames.start : 0;
  const b = stroke ? stroke.frames.end : result.pose3d.length - 1;
  const frames: number[][][] = [];
  for (let f = a; f <= b; f++) if (result.pose3d[f] && result.frames.valid[f] !== false) frames.push(result.pose3d[f]);
  if (!frames.length) return { min: [-0.6, 0, -0.6], max: [0.6, 1.8, 0.6] };
  // percentiles rather than extremes, so one bad frame does not zoom the camera out
  const vals: number[][] = [[], [], []];
  for (const p of frames) for (const q of p) for (let k = 0; k < 3; k++) vals[k].push(q[k]);
  vals.forEach((v) => v.sort((x, y) => x - y));
  const at = (k: number, q: number) => vals[k][Math.round((vals[k].length - 1) * q)];
  return { min: [at(0, 0.01), at(1, 0.005), at(2, 0.01)], max: [at(0, 0.99), at(1, 0.995) + 0.18, at(2, 0.99)] };
}

export type SceneProps = {
  result: Result;
  clock: Clock;
  stroke: Stroke | null;
  view?: ViewPreset;
  area?: string | null;
  ghost?: Ghost | null;
  trails?: boolean;
  label?: string;
};

type Api = { stage: Stage; redraw: () => void };

export function Scene3D({ result, clock, stroke, view = "persp", area = null, ghost = null, trails = true, label }: SceneProps) {
  const host = useRef<HTMLDivElement>(null);
  const apiRef = useRef<Api | null>(null);
  const [lost, setLost] = useState(false);
  const live = useRef({ stroke, area, trails, ghost });
  live.current = { stroke, area, trails, ghost };

  useEffect(() => {
    const el = host.current!;
    let stage: Stage;
    try { stage = new Stage(el); } catch { el.textContent = "No WebGL"; return; }
    const joints = result.skeleton.joints;
    const hand = result.subject.handedness;
    const height = result.subject.height_m;
    const idx = (n: string) => joints.indexOf(n);
    stage.handSign = hand === "left" ? -1 : 1;
    const table = result.scene?.table;
    const box0 = strokeBox(result, live.current.stroke);
    const cx = (box0.min[0] + box0.max[0]) / 2, cz = (box0.min[2] + box0.max[2]) / 2;
    if (table) {
      const group = makeTable(table);
      stage.scene.add(group);
      const b = new THREE.Box3().setFromObject(group);
      stage.tableBox = { min: b.min.toArray(), max: b.max.toArray() };
      stage.hasTable = true;
      // the player faces along the table towards its far half
      const c = tableCentre(table);
      const along = new THREE.Vector3(table.x_axis[0], 0, table.x_axis[2]).normalize();
      stage.forward.copy(along).multiplyScalar(Math.sign(along.x * (c.x - cx) + along.z * (c.z - cz)) || 1);
    }
    stage.rings(cx, cz);

    const body = new BodyRig(joints, { height, hand });
    const ghostRig = new BodyRig(joints, { height, hand, ghost: true });
    ghostRig.group.visible = false;
    const feet = new FootDiscs();
    const handTrail = new Trail(Math.ceil(result.video.fps * 0.45) + 2);
    const ghostTrail = new Trail(200, COL_GHOST, 0.007);
    const hipBar = new Bar(0x2dd4bf), shoulderBar = new Bar(COL_TINT);
    const contactDot = new THREE.Mesh(new THREE.SphereGeometry(0.035, 16, 12), new THREE.MeshBasicMaterial({ color: COL_TINT, depthTest: false, transparent: true, opacity: 0.9 }));
    contactDot.renderOrder = 6;
    const blades = result.racket?.blade;
    const blade = blades ? makeBlade() : null;
    const ballPath = result.ball3d;
    const ball = ballPath?.length ? makeBall() : null;
    const ballTrail = ball ? new Trail(60, 0xffd54a, 0.012) : null;
    stage.scene.add(body.group, ghostRig.group, feet.group, handTrail.mesh, ghostTrail.mesh, hipBar.mesh, shoulderBar.mesh, contactDot);
    for (const o of [blade, ball, ballTrail?.mesh]) if (o) stage.scene.add(o);

    const hi = playingHandIndex(joints, hand);
    const { fps, n_frames } = result.video;
    const times = result.frames.t;
    const nF = Math.min(n_frames, result.pose3d.length);
    const valid = result.frames.valid;
    const buf = result.pose3d[0]?.map((p) => p.slice()) ?? [];
    const footJoints = ["l", "r"].map((s) => [idx(`${s}_heel`), idx(`${s}_bigtoe`)]);
    const planted = (f: number) => footJoints.map(([h, t]) => {
      const p = result.pose3d[f];
      const g = Math.max(1, Math.round(fps * 0.05));
      const q = result.pose3d[Math.max(0, f - g)], r = result.pose3d[Math.min(nF - 1, f + g)];
      if (h < 0 || t < 0 || !p) return null;
      const speed = Math.hypot(r[t][0] - q[t][0], r[t][1] - q[t][1], r[t][2] - q[t][2]) / ((2 * g) / fps);
      if (Math.min(p[h][1], p[t][1]) > 0.11 || speed > 0.45) return null;
      return [(p[h][0] + p[t][0]) / 2, (p[h][2] + p[t][2]) / 2] as [number, number];
    });

    let tickTime = clock.time, tickWall = performance.now(), raf = 0;
    let lastT = NaN;
    const draw = (t: number) => {
      const pos = timeToFramePos(t, fps, nF, times);
      const f = Math.min(nF - 1, Math.round(pos));
      lastT = t;
      const { stroke: s, area: a, trails: tr, ghost: g } = live.current;
      const p = poseAt(result.pose3d, valid, pos, buf);
      body.update(p);
      body.highlight(partsFor(a, hand));
      feet.set(planted(f));
      setLost(valid[f] === false);

      const pts: number[][] = [];
      if (tr && hi >= 0) {
        const [from, to] = trailRange(f, fps, result.strokes, 0.4);
        for (let k = from; k <= to; k++) if (valid[k] !== false && result.pose3d[k]) pts.push(result.pose3d[k][hi]);
      }
      handTrail.set(pts, stage.camera);

      const contactFrame = s ? s.ball_contact_frame ?? s.frames.contact : null;
      const tc = contactFrame != null ? frameToTime(Math.round(contactFrame), fps, times) : null;
      const rel = tc == null ? null : t - tc;
      const showGhost = !!g && rel != null && rel >= g.t_rel[0] - 0.15 && rel <= g.t_rel[g.t_rel.length - 1] + 0.15;
      if (showGhost) ghostRig.update(poseAtRel(g!.t_rel, g!.pose3d, rel!));
      else ghostRig.group.visible = false;
      ghostTrail.set(showGhost && tr && hi >= 0 ? g!.pose3d.map((q) => q[hi]) : [], stage.camera);

      const rot = a === "rotation";
      hipBar.set(rot ? p?.[idx("l_hip")] : undefined, p?.[idx("r_hip")]);
      shoulderBar.set(rot ? p?.[idx("l_shoulder")] : undefined, p?.[idx("r_shoulder")]);
      const cf = contactFrame != null ? Math.round(contactFrame) : -1;
      contactDot.visible = a === "contact" && cf >= 0 && hi >= 0 && !!result.pose3d[cf];
      if (contactDot.visible) contactDot.position.fromArray(result.pose3d[cf][hi]);

      if (blade) {
        const b = blades![f];
        blade.visible = !!b;
        if (b) {
          blade.position.fromArray(b.center);
          blade.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3().fromArray(b.normal).normalize());
        }
      }
      if (ball) {
        const recent = ballPath!.filter((q) => q.t <= t && q.t > t - 0.25);
        const last = recent[recent.length - 1];
        ball.visible = !!last && t - last.t < 0.06;
        if (ball.visible) ball.position.fromArray(last.p);
        ballTrail!.set(recent.map((q) => q.p), stage.camera);
      }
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
    apiRef.current = { stage, redraw: () => draw(Number.isFinite(lastT) ? lastT : clock.time) };
    stage.frame(box0, false);
    draw(clock.time);
    const unsub = clock.subscribe(onTick);
    onTick();
    return () => { unsub(); cancelAnimationFrame(raf); stage.dispose(); apiRef.current = null; };
  }, [result, clock]);

  useEffect(() => { apiRef.current?.stage.frame(strokeBox(result, stroke)); }, [result, stroke]);
  useEffect(() => { apiRef.current?.stage.setView(view); }, [view]);
  useEffect(() => { apiRef.current?.redraw(); }, [stroke, area, ghost, trails]);

  return (
    <div className="scene3d">
      <div ref={host} className="scene3d-canvas" aria-label={label ?? "3D view of the stroke"} role="img" />
      {lost && <div className="scene3d-lost" title="Not tracked in this frame: showing the last good pose">tracking lost</div>}
    </div>
  );
}
