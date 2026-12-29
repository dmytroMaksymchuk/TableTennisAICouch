// Synthetic data that matches SCHEMA.md, for developing the UI without the backend.
// A right-handed player doing a few forehand / backhand swings, 60 fps, 10 s.
import type {
  CompareRow, Comparison, MeanMotion, Metric, Pose, Quality, Reference, Result, Stroke, StrokeType,
  Summary, Tip, Verdict,
} from "../types";
import { JOINTS_25 } from "../types";
import { mean, sd } from "../util/logic";

// ---------- small math ----------
type V = [number, number, number];
const add = (a: V, b: V): V => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: V, b: V): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a: V, s: number): V => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a: V) => Math.sqrt(dot(a, a));
const norm = (a: V): V => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a: V, b: V): V => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const lerp = (a: number, b: number, w: number) => a + (b - a) * w;
const lerpV = (a: V, b: V, w: number): V => [lerp(a[0], b[0], w), lerp(a[1], b[1], w), lerp(a[2], b[2], w)];
const smooth = (x: number) => { const c = Math.min(1, Math.max(0, x)); return c * c * (3 - 2 * c); };
const DEG = Math.PI / 180;
const angleDeg = (a: V, b: V) => Math.acos(Math.max(-1, Math.min(1, dot(norm(a), norm(b))))) / DEG;

/** Rotation about +y by yaw (deg) after a forward lean about +x (deg). */
function rot(yawDeg: number, leanDeg: number) {
  const cy = Math.cos(yawDeg * DEG), sy = Math.sin(yawDeg * DEG);
  const cl = Math.cos(leanDeg * DEG), sl = Math.sin(leanDeg * DEG);
  return (v: V): V => {
    const y1 = v[1] * cl - v[2] * sl;
    const z1 = v[1] * sl + v[2] * cl;
    return [v[0] * cy + z1 * sy, y1, -v[0] * sy + z1 * cy];
  };
}

export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- skeleton ----------
export const JOINTS: string[] = [...JOINTS_25];
const J = Object.fromEntries(JOINTS.map((n, i) => [n, i])) as Record<string, number>;
const B = (a: string, b: string): [number, number] => [J[a], J[b]];
export const BONES: [number, number][] = [
  B("nose", "l_ear"), B("nose", "r_ear"), B("l_shoulder", "r_shoulder"),
  B("l_shoulder", "l_elbow"), B("l_elbow", "l_wrist"), B("r_shoulder", "r_elbow"), B("r_elbow", "r_wrist"),
  B("l_shoulder", "l_hip"), B("r_shoulder", "r_hip"), B("l_hip", "r_hip"),
  B("l_hip", "l_knee"), B("l_knee", "l_ankle"), B("r_hip", "r_knee"), B("r_knee", "r_ankle"),
  B("l_ankle", "l_heel"), B("l_ankle", "l_bigtoe"), B("l_heel", "l_bigtoe"),
  B("r_ankle", "r_heel"), B("r_ankle", "r_bigtoe"), B("r_heel", "r_bigtoe"),
  B("l_wrist", "l_hand_index"), B("l_wrist", "l_hand_pinky"), B("l_hand_index", "l_hand_mid"), B("l_hand_mid", "l_hand_pinky"),
  B("r_wrist", "r_hand_index"), B("r_wrist", "r_hand_pinky"), B("r_hand_index", "r_hand_mid"), B("r_hand_mid", "r_hand_pinky"),
];

// ---------- motion model ----------
type Key = {
  yaw: number; pelvis: number; bend: number; shiftX: number;
  Ur: V; Vr: V; Ul: V; Vl: V;
};

const READY: Key = {
  yaw: 0, pelvis: 0, bend: 0.5, shiftX: 0,
  Ur: [-0.35, -0.85, 0.4], Vr: [-0.1, 0.1, 1], Ul: [0.35, -0.85, 0.35], Vl: [0.1, 0.2, 1],
};

function keysFor(type: StrokeType, a: number): { back: Key; contact: Key; follow: Key } {
  if (type === "backhand") {
    return {
      back: { yaw: 15 * a, pelvis: 5 * a, bend: 0.7, shiftX: 0.03, Ur: [0.1, -0.6, 0.8], Vr: [0.95, -0.1, 0.2], Ul: [0.35, -0.8, 0.3], Vl: [0.1, 0.1, 1] },
      contact: { yaw: -2 * a, pelvis: -2 * a, bend: 0.55, shiftX: 0, Ur: [-0.1, -0.35, 0.9], Vr: [0.3, 0.05, 0.95], Ul: [0.38, -0.8, 0.25], Vl: [0.15, 0.1, 1] },
      follow: { yaw: -20 * a, pelvis: -8 * a, bend: 0.4, shiftX: -0.03, Ur: [-0.5, 0.1 * a, 0.85], Vr: [-0.3, 0.4 * a, 0.85], Ul: [0.4, -0.8, 0.2], Vl: [0.2, 0.1, 1] },
    };
  }
  const s = type === "unknown" ? 0.5 : 1;
  return {
    back: {
      yaw: -45 * a * s, pelvis: -25 * a * s, bend: 0.5 + 0.4 * s, shiftX: -0.06 * s,
      Ur: [-0.55, -0.7, -0.45 * s], Vr: [-0.4, -0.7, -0.2 * s], Ul: [0.2, -0.4, 0.9], Vl: [-0.3, 0.3, 0.9],
    },
    contact: {
      yaw: -5 * a * s, pelvis: 6 * a * s, bend: 0.5, shiftX: 0,
      Ur: [-0.45, -0.35, 0.8], Vr: [0.2, 0.15, 1], Ul: [0.35, -0.6, 0.4], Vl: [0, 0.15, 0.9],
    },
    follow: {
      yaw: 35 * a * s, pelvis: 15 * a * s, bend: 0.3, shiftX: 0.06 * s,
      Ur: [0, 0.2 * a, 0.98], Vr: [0.6 * s, 0.6, 0.5], Ul: [0.5, -0.7, -0.2], Vl: [0.2, 0, 0.9],
    },
  };
}

function blend(a: Key, b: Key, w: number): Key {
  return {
    yaw: lerp(a.yaw, b.yaw, w), pelvis: lerp(a.pelvis, b.pelvis, w), bend: lerp(a.bend, b.bend, w),
    shiftX: lerp(a.shiftX, b.shiftX, w),
    Ur: norm(lerpV(a.Ur, b.Ur, w)), Vr: norm(lerpV(a.Vr, b.Vr, w)),
    Ul: norm(lerpV(a.Ul, b.Ul, w)), Vl: norm(lerpV(a.Vl, b.Vl, w)),
  };
}

export type SynthStroke = { type: StrokeType; t0: number; back: number; swing: number; recover: number; amp: number };

function keyAt(t: number, strokes: SynthStroke[]): Key {
  for (const s of strokes) {
    const t1 = s.t0 + s.back, t2 = t1 + s.swing, t3 = t2 + s.recover;
    if (t < s.t0 || t >= t3) continue;
    const { back, contact, follow } = keysFor(s.type, s.amp);
    if (t < t1) return blend(READY, back, smooth((t - s.t0) / s.back));
    if (t < t2) {
      const w = smooth((t - t1) / s.swing);
      return w < 0.5 ? blend(back, contact, w * 2) : blend(contact, follow, (w - 0.5) * 2);
    }
    return blend(follow, READY, smooth((t - t2) / s.recover));
  }
  const k = { ...READY };
  k.yaw = 2 * Math.sin(t * 2.1);
  k.pelvis = 1 * Math.sin(t * 2.1);
  k.bend = 0.5 + 0.05 * Math.sin(t * 3.3);
  return k;
}

function poseFromKey(k: Key, h: number): V[] {
  const s = h / 1.75;
  const P: V = [k.shiftX, (0.9 - 0.08 * k.bend) * s, 0];
  const Rt = rot(k.yaw, 14);
  const Rp = rot(k.pelvis, 0);
  const out: V[] = new Array(JOINTS.length);
  const at = (o: V, R: (v: V) => V, v: V): V => add(o, R(mul(v, s)));
  out[J.l_hip] = at(P, Rp, [0.1, 0, 0]);
  out[J.r_hip] = at(P, Rp, [-0.1, 0, 0]);
  out[J.l_shoulder] = at(P, Rt, [0.19, 0.5, 0]);
  out[J.r_shoulder] = at(P, Rt, [-0.19, 0.5, 0]);
  out[J.nose] = at(P, Rt, [0, 0.66, 0.1]);
  out[J.l_ear] = at(P, Rt, [0.075, 0.65, 0]);
  out[J.r_ear] = at(P, Rt, [-0.075, 0.65, 0]);
  const arm = (side: "l" | "r", U: V, Vf: V) => {
    const S = out[J[`${side}_shoulder`]];
    const E = add(S, mul(Rt(U), 0.29 * s));
    const vh = Rt(Vf);
    const W = add(E, mul(vh, 0.26 * s));
    let lat = cross(vh, [0, 1, 0]);
    if (len(lat) < 1e-3) lat = [1, 0, 0];
    lat = norm(lat);
    const M = add(W, mul(vh, 0.085 * s));
    out[J[`${side}_elbow`]] = E;
    out[J[`${side}_wrist`]] = W;
    out[J[`${side}_hand_mid`]] = M;
    out[J[`${side}_hand_index`]] = add(sub(M, mul(vh, 0.01 * s)), mul(lat, 0.03 * s));
    out[J[`${side}_hand_pinky`]] = sub(sub(M, mul(vh, 0.012 * s)), mul(lat, 0.03 * s));
  };
  arm("r", k.Ur, k.Vr);
  arm("l", k.Ul, k.Vl);
  const L = 0.43 * s;
  const fwd: V = Rp([0, 0, 1]);
  const leg = (side: "l" | "r", A: V) => {
    const H = out[J[`${side}_hip`]];
    const d = len(sub(H, A));
    const mid = lerpV(H, A, 0.5);
    const axis = norm(sub(H, A));
    const f = norm(sub(fwd, mul(axis, dot(fwd, axis))));
    const off = Math.sqrt(Math.max(0, L * L - (d / 2) ** 2));
    out[J[`${side}_knee`]] = add(mid, mul(f, off));
    out[J[`${side}_ankle`]] = A;
    out[J[`${side}_heel`]] = add(A, [0, -0.05, -0.06 * s]);
    out[J[`${side}_bigtoe`]] = add(A, [side === "l" ? 0.03 : -0.03, -0.06, 0.16 * s]);
  };
  leg("l", [0.25 * s, 0.08, 0.02]);
  leg("r", [-0.25 * s, 0.08, -0.12]);
  return out;
}

const r3 = (x: number) => Math.round(x * 1000) / 1000;

// ---------- result ----------
const FPS = 60;
const DURATION = 10;

export function defaultStrokes(seed = 7): SynthStroke[] {
  const rnd = mulberry32(seed);
  const types: StrokeType[] = ["forehand", "forehand", "backhand", "forehand", "backhand", "forehand", "forehand", "unknown"];
  return types.map((type, i) => ({
    type,
    t0: 0.5 + i * 1.15 + (rnd() - 0.5) * 0.06,
    back: 0.36 + (rnd() - 0.5) * 0.08,
    swing: (type === "backhand" ? 0.28 : 0.4) + (rnd() - 0.5) * 0.05,
    recover: 0.35,
    amp: 0.85 + rnd() * 0.3,
  }));
}

const METRIC_DEFS: Record<string, { label: string; unit: string; unc: number; help: string }> = {
  peak_hand_speed: { label: "Peak hand speed", unit: "m/s", unc: 0.7, help: "Highest speed of the playing hand's middle knuckle during the stroke." },
  hand_speed_contact: { label: "Hand speed at contact", unit: "m/s", unc: 0.8, help: "Speed of the playing hand at the estimated ball-contact frame." },
  peak_hand_accel: { label: "Peak hand acceleration", unit: "m/s²", unc: 25, help: "Largest acceleration of the playing hand in the forward swing." },
  trunk_rotation: { label: "Trunk rotation range", unit: "°", unc: 9, help: "How far the shoulder line turned about the vertical axis from backswing to follow-through." },
  peak_trunk_angvel: { label: "Peak trunk angular velocity", unit: "°/s", unc: 90, help: "Fastest turning speed of the shoulder line about the vertical axis." },
  max_x_factor: { label: "Max shoulder-hip separation", unit: "°", unc: 8, help: "Largest angle between the shoulder line and the hip line (\"X-factor\"), a measure of torso coil." },
  elbow_contact: { label: "Elbow angle at contact", unit: "°", unc: 10, help: "Angle of the playing elbow at contact; 180° is a straight arm." },
  min_knee: { label: "Lowest knee angle", unit: "°", unc: 9, help: "Most bent knee angle (either leg) during the stroke; lower means a deeper stance." },
  backswing_s: { label: "Backswing duration", unit: "s", unc: 0.03, help: "Time from the start of the stroke to the end of the backswing." },
  forward_s: { label: "Forward swing duration", unit: "s", unc: 0.02, help: "Time from the end of the backswing to contact." },
  seq_lag_s: { label: "Hip-to-shoulder lag", unit: "s", unc: 0.03, help: "Time between peak pelvis and peak trunk turning speed; positive means the hips lead (good sequencing)." },
};

export function makeResult(jobId = "mock-demo", opts: { height?: number; seed?: number; strokes?: SynthStroke[] } = {}): Result {
  const h = opts.height ?? 1.75;
  const rnd = mulberry32(opts.seed ?? 11);
  const gauss = () => { let u = 0; for (let i = 0; i < 6; i++) u += rnd(); return (u - 3) / Math.sqrt(0.5); };
  const synth = opts.strokes ?? defaultStrokes(opts.seed ?? 7);
  const n = FPS * DURATION;
  const t = Array.from({ length: n }, (_, i) => r3(i / FPS));
  const keys = t.map((ti) => keyAt(ti, synth));
  const clean = keys.map((k) => poseFromKey(k, h));
  const invalid = new Set<number>();
  for (let f = 330; f < 337; f++) invalid.add(f); // a short tracking dropout
  const valid = t.map((_, f) => !invalid.has(f));
  const pose3d: Pose[] = [];
  let last: Pose = [];
  for (let f = 0; f < n; f++) {
    if (valid[f]) last = clean[f].map((p) => [r3(p[0] + gauss() * 0.002), r3(p[1] + gauss() * 0.002), r3(p[2] + gauss() * 0.003)]);
    pose3d.push(last);
  }

  // 2D: pinhole camera on the subject's left (+x), looking towards -x, slight downward pitch.
  const W = 1280, H = 720, focal = 1000, cam: V = [3.2, 1.05, 0.1], pitch = 4;
  const cp = Math.cos(pitch * DEG), sp = Math.sin(pitch * DEG);
  const project = (p: number[]): [number, number] => {
    const d = sub(p as V, cam);
    // camera axes: right = -z, up = +y, forward = -x; then pitch down
    let xc = -d[2], yc = d[1], zc = -d[0];
    const y2 = yc * cp + zc * sp; const z2 = -yc * sp + zc * cp;
    yc = y2; zc = z2;
    return [W / 2 + (focal * xc) / zc, H / 2 - (focal * yc) / zc];
  };
  const pose2d: Pose[] = pose3d.map((pose, f) => pose.map((p, j) => {
    const [u, v] = project(p);
    const far = JOINTS[j].startsWith("r_");
    const base = valid[f] ? (far ? 0.7 : 0.92) : 0.15;
    return [Math.round(u * 10) / 10, Math.round(v * 10) / 10, Math.round(Math.min(1, Math.max(0, base + gauss() * 0.04)) * 100) / 100];
  }));

  // ---------- series (from the clean motion) ----------
  const dt = 1 / FPS;
  const vel = (j: number) => clean.map((_, f) => {
    const a = clean[Math.max(0, f - 1)][j], b = clean[Math.min(n - 1, f + 1)][j];
    return mul(sub(b, a), 1 / (((Math.min(n - 1, f + 1) - Math.max(0, f - 1)) || 1) * dt));
  });
  const speedOf = (vs: V[]) => vs.map(len);
  const handV = vel(J.r_hand_mid);
  const handAcc = handV.map((_, f) => {
    const a = handV[Math.max(0, f - 1)], b = handV[Math.min(n - 1, f + 1)];
    return len(sub(b, a)) / (2 * dt);
  });
  const diff = (xs: number[]) => xs.map((_, f) => (xs[Math.min(n - 1, f + 1)] - xs[Math.max(0, f - 1)]) / (2 * dt));
  const trunkYaw = keys.map((k) => k.yaw), pelvisYaw = keys.map((k) => k.pelvis);
  const jointAngle = (a: string, b: string, c: string) => clean.map((p) => angleDeg(sub(p[J[a]], p[J[b]]), sub(p[J[c]], p[J[b]])));
  const elbow = jointAngle("r_shoulder", "r_elbow", "r_wrist");
  const abd = clean.map((p) => {
    const trunkDown = sub(lerpV(p[J.l_hip], p[J.r_hip], 0.5), lerpV(p[J.l_shoulder], p[J.r_shoulder], 0.5));
    return angleDeg(sub(p[J.r_elbow], p[J.r_shoulder]), trunkDown);
  });
  const kneeL = jointAngle("l_hip", "l_knee", "l_ankle");
  const kneeR = jointAngle("r_hip", "r_knee", "r_ankle");
  const com = clean.map((p) => {
    const ids = [J.l_hip, J.r_hip, J.l_hip, J.r_hip, J.l_shoulder, J.r_shoulder, J.l_knee, J.r_knee];
    return mul(ids.reduce<V>((acc, i) => add(acc, p[i]), [0, 0, 0]), 1 / ids.length);
  });
  const comV = com.map((_, f) => mul(sub(com[Math.min(n - 1, f + 1)], com[Math.max(0, f - 1)]), 1 / (2 * dt)));
  const noisy = (xs: number[], amp: number, d = 2) =>
    xs.map((x, f) => (valid[f] ? Math.round((x + gauss() * amp) * 10 ** d) / 10 ** d : null));
  const series: Result["series"] = {
    hand_speed: noisy(speedOf(handV), 0.05),
    hand_accel: noisy(handAcc, 1.5, 1),
    wrist_speed: noisy(speedOf(vel(J.r_wrist)), 0.05),
    elbow_speed: noisy(speedOf(vel(J.r_elbow)), 0.04),
    pelvis_angvel: noisy(diff(pelvisYaw), 4, 1),
    trunk_angvel: noisy(diff(trunkYaw), 5, 1),
    x_factor: noisy(trunkYaw.map((y, f) => y - pelvisYaw[f]), 0.5, 1),
    elbow_angle: noisy(elbow, 0.8, 1),
    shoulder_abduction: noisy(abd, 0.8, 1),
    knee_angle_l: noisy(kneeL, 0.6, 1),
    knee_angle_r: noisy(kneeR, 0.6, 1),
    com_x: noisy(com.map((c) => c[0]), 0.002, 3),
    com_y: noisy(com.map((c) => c[1]), 0.002, 3),
    com_z: noisy(com.map((c) => c[2]), 0.002, 3),
    com_speed: noisy(comV.map(len), 0.01),
  };
  const series_meta: Result["series_meta"] = {
    hand_speed: { label: "Hand speed", unit: "m/s", group: "speed" },
    wrist_speed: { label: "Wrist speed", unit: "m/s", group: "speed" },
    elbow_speed: { label: "Elbow speed", unit: "m/s", group: "speed" },
    com_speed: { label: "Centre of mass speed", unit: "m/s", group: "speed" },
    hand_accel: { label: "Hand acceleration", unit: "m/s²", group: "accel" },
    pelvis_angvel: { label: "Pelvis turn speed", unit: "deg/s", group: "angvel" },
    trunk_angvel: { label: "Trunk turn speed", unit: "deg/s", group: "angvel" },
    x_factor: { label: "Shoulder-hip separation", unit: "deg", group: "angle" },
    elbow_angle: { label: "Elbow angle", unit: "deg", group: "angle" },
    shoulder_abduction: { label: "Shoulder abduction", unit: "deg", group: "angle" },
    knee_angle_l: { label: "Left knee angle", unit: "deg", group: "angle" },
    knee_angle_r: { label: "Right knee angle", unit: "deg", group: "angle" },
    com_x: { label: "CoM x (left)", unit: "m", group: "position" },
    com_y: { label: "CoM y (up)", unit: "m", group: "position" },
    com_z: { label: "CoM z (forward)", unit: "m", group: "position" },
  };

  // ---------- strokes ----------
  const hs = speedOf(handV);
  const tv = diff(trunkYaw).map(Math.abs), pv = diff(pelvisYaw).map(Math.abs);
  const strokes: Stroke[] = synth.map((s, i) => {
    const start = Math.round(s.t0 * FPS);
    const backswing_end = Math.round((s.t0 + s.back) * FPS);
    const swingEnd = Math.round((s.t0 + s.back + s.swing) * FPS);
    let contact = backswing_end;
    for (let f = backswing_end; f <= swingEnd; f++) if (hs[f] > hs[contact]) contact = f;
    const end = Math.min(n - 1, swingEnd + 6);
    const win = (xs: number[]) => xs.slice(start, end + 1);
    const argmax = (xs: number[]) => xs.reduce((bi, x, k) => (x > xs[bi] ? k : bi), 0);
    const raw: Record<string, number> = {
      peak_hand_speed: Math.max(...win(hs)),
      hand_speed_contact: hs[contact],
      peak_hand_accel: Math.max(...handAcc.slice(backswing_end, contact + 1)),
      trunk_rotation: Math.max(...win(trunkYaw)) - Math.min(...win(trunkYaw)),
      peak_trunk_angvel: Math.max(...win(tv)),
      max_x_factor: Math.max(...win(trunkYaw).map((y, k) => Math.abs(y - pelvisYaw[start + k]))),
      elbow_contact: elbow[contact],
      min_knee: Math.min(...win(kneeL), ...win(kneeR)),
      backswing_s: (backswing_end - start) / FPS,
      forward_s: (contact - backswing_end) / FPS,
      seq_lag_s: (argmax(win(tv)) - argmax(win(pv))) / FPS + (s.type === "backhand" ? 0.0 : 0.02),
    };
    const metrics: Record<string, Metric> = {};
    for (const [key, v] of Object.entries(raw)) {
      const d = METRIC_DEFS[key];
      metrics[key] = { label: d.label, unit: d.unit, value: Math.round(v * 1000) / 1000, uncertainty: key === "seq_lag_s" && i === 2 ? null : d.unc, help: d.help };
    }
    return {
      id: i + 1, type: s.type,
      type_confidence: s.type === "unknown" ? 0.41 : 0.8 + rnd() * 0.18,
      frames: { start, backswing_end, contact, end },
      metrics,
    };
  });

  const summary = summarize(strokes);
  const quality: Quality = {
    mean_keypoint_score: 0.83,
    valid_fraction: valid.filter(Boolean).length / n,
    reprojection_px: 6.4,
    bone_length_cv: 0.071,
    warnings: [
      "No camera focal length was given; a typical phone field of view was assumed, so absolute speeds may be off by about ±10%.",
      "The playing arm faces away from the camera, so it was partly hidden in about 15% of frames; arm angles there are less certain.",
      "Depth (towards / away from the camera) is the least reliable direction with a single camera; trunk rotation numbers carry the largest uncertainty.",
      "Tracking was lost for 7 frames around 5.5 s; values there are not shown.",
    ],
  };

  return {
    version: 1,
    job_id: jobId,
    video: { fps: FPS, width: W, height: H, n_frames: n, duration_s: DURATION },
    subject: { height_m: h, handedness: "right", handedness_source: "auto" },
    camera: { focal_px: focal, focal_source: "default", pitch_deg: pitch },
    skeleton: {
      joints: JOINTS, bones: BONES,
      bone_lengths_m: { l_upper_arm: r3(0.29 * h / 1.75), r_upper_arm: r3(0.29 * h / 1.75), l_forearm: r3(0.26 * h / 1.75), r_forearm: r3(0.26 * h / 1.75), l_thigh: r3(0.43 * h / 1.75), r_thigh: r3(0.43 * h / 1.75), l_shank: r3(0.43 * h / 1.75), r_shank: r3(0.43 * h / 1.75) },
    },
    frames: { t, valid },
    pose3d, pose2d, series, series_meta, strokes, summary, quality,
  };
}

export function summarize(strokes: Stroke[]): Summary {
  const by_type: Summary["by_type"] = {};
  const types = [...new Set(strokes.map((s) => s.type))];
  for (const type of types) {
    const ss = strokes.filter((s) => s.type === type);
    const metrics: Summary["by_type"][string]["metrics"] = {};
    for (const key of Object.keys(ss[0].metrics)) {
      const xs = ss.map((s) => s.metrics[key].value).filter((v): v is number => v != null);
      const m = mean(xs), d = sd(xs);
      metrics[key] = { mean: m, sd: d, cv: m !== 0 ? Math.abs(d / m) : 0, unit: ss[0].metrics[key].unit, label: ss[0].metrics[key].label };
    }
    by_type[type] = { n: ss.length, metrics };
  }
  return { n_strokes: strokes.length, by_type };
}

// ---------- references & comparison ----------
export const MOCK_REFERENCES: Reference[] = [
  { id: "lit:elite", label: "Published: elite players (lab mocap)", kind: "literature", source: "MOCK placeholder values (stand-in for published lab studies)", n_strokes: { forehand: 0, backhand: 0 }, has_motion: false },
  { id: "lit:amateur", label: "Published: club / intermediate players", kind: "literature", source: "MOCK placeholder values (stand-in for published lab studies)", n_strokes: { forehand: 0, backhand: 0 }, has_motion: false },
  { id: "clip:coach-demo", label: "Coach demo clip", kind: "clip", source: "Clip: coach demo, 2026-11-02 (mock)", n_strokes: { forehand: 12, backhand: 8 }, has_motion: true },
];

type RefNum = { mean: number; sd: number | null; range?: [number, number] };
const REF_TABLE: Record<string, Record<string, Record<string, RefNum>>> = {
  "lit:elite": {
    forehand: {
      peak_hand_speed: { mean: 11.5, sd: 1.4 }, trunk_rotation: { mean: 95, sd: 12 }, max_x_factor: { mean: 32, sd: 7 },
      elbow_contact: { mean: 120, sd: 12 }, peak_trunk_angvel: { mean: 720, sd: 110 }, min_knee: { mean: 135, sd: 9 },
      forward_s: { mean: 0.13, sd: 0.02 }, seq_lag_s: { mean: 0.03, sd: null, range: [0.01, 0.06] },
    },
    backhand: {
      peak_hand_speed: { mean: 8.4, sd: 1.1 }, trunk_rotation: { mean: 40, sd: 9 }, elbow_contact: { mean: 125, sd: 14 },
      forward_s: { mean: 0.11, sd: 0.02 },
    },
  },
  "lit:amateur": {
    forehand: {
      peak_hand_speed: { mean: 8.6, sd: 1.6 }, trunk_rotation: { mean: 70, sd: 15 }, max_x_factor: { mean: 22, sd: 8 },
      elbow_contact: { mean: 128, sd: 15 }, peak_trunk_angvel: { mean: 480, sd: 120 }, min_knee: { mean: 148, sd: 10 },
      forward_s: { mean: 0.15, sd: 0.03 },
    },
    backhand: { peak_hand_speed: { mean: 6.5, sd: 1.3 }, trunk_rotation: { mean: 30, sd: 10 }, elbow_contact: { mean: 130, sd: 15 } },
  },
  "clip:coach-demo": {
    forehand: {
      peak_hand_speed: { mean: 10.4, sd: 0.6 }, hand_speed_contact: { mean: 10.1, sd: 0.7 }, trunk_rotation: { mean: 92, sd: 6 },
      max_x_factor: { mean: 30, sd: 4 }, elbow_contact: { mean: 118, sd: 6 }, peak_trunk_angvel: { mean: 690, sd: 60 },
      min_knee: { mean: 138, sd: 5 }, backswing_s: { mean: 0.34, sd: 0.03 }, forward_s: { mean: 0.13, sd: 0.01 },
    },
    backhand: {
      peak_hand_speed: { mean: 7.9, sd: 0.5 }, trunk_rotation: { mean: 42, sd: 5 }, elbow_contact: { mean: 112, sd: 7 },
      forward_s: { mean: 0.11, sd: 0.01 },
    },
  },
};

export function verdictOf(you: number, unc: number | null, ref: RefNum): { verdict: Verdict; z: number | null } {
  const z = ref.sd ? (you - ref.mean) / ref.sd : null;
  if (unc != null && Math.abs(you - ref.mean) < unc) return { verdict: "unclear", z };
  if (z != null) return { verdict: z < -1 ? "below" : z > 1 ? "above" : "within", z };
  if (ref.range) return { verdict: you < ref.range[0] ? "below" : you > ref.range[1] ? "above" : "within", z };
  return { verdict: "unclear", z };
}

function meanMotion(result: Result, type: string): MeanMotion | null {
  const ss = result.strokes.filter((s) => s.type === type);
  if (!ss.length) return null;
  const fps = result.video.fps;
  const pre = Math.round(0.6 * fps), post = Math.round(0.4 * fps);
  const t_rel: number[] = [];
  const pose3d: Pose[] = [];
  const li = result.skeleton.joints.indexOf("l_hip"), ri = result.skeleton.joints.indexOf("r_hip");
  for (let k = -pre; k <= post; k++) {
    t_rel.push(r3(k / fps));
    const acc = result.skeleton.joints.map(() => [0, 0, 0]);
    for (const s of ss) {
      const c = result.pose3d[s.frames.contact];
      const ox = (c[li][0] + c[ri][0]) / 2, oz = (c[li][2] + c[ri][2]) / 2;
      const f = Math.max(0, Math.min(result.pose3d.length - 1, s.frames.contact + k));
      result.pose3d[f].forEach((p, j) => { acc[j][0] += p[0] - ox; acc[j][1] += p[1]; acc[j][2] += p[2] - oz; });
    }
    pose3d.push(acc.map((p) => p.map((x) => r3(x / ss.length))));
  }
  return { t_rel, pose3d };
}

const TIP_RULES: Record<string, { below?: Omit<Tip, "id" | "stroke_type" | "priority" | "evidence" | "confidence" | "stroke_ids">; above?: Omit<Tip, "id" | "stroke_type" | "priority" | "evidence" | "confidence" | "stroke_ids"> }> = {
  trunk_rotation: {
    below: {
      title: "Turn your shoulders more in the backswing",
      message: "Let your shoulders turn further away from the table before you swing forward, then unwind them through the ball.",
      reason: "In a good stroke most of the racket speed is built by the trunk turning; the arm only adds the last part. A short shoulder turn forces the arm to do the work, which is slower and less consistent.",
      drill: "Shadow-swing 3×20 forehands with a towel under your playing armpit; keep it there by turning your body, not by lifting the arm.",
    },
  },
  max_x_factor: {
    below: {
      title: "Let the hips lead the shoulders",
      message: "Start the forward swing by turning the hips while the shoulders are still coiled back.",
      reason: "Separating hip and shoulder rotation stretches the trunk muscles, which then snap back and add speed (stretch-shortening). Little separation means the trunk turns as one block.",
      drill: "Step-in forehand drill: push off the back foot and feel the hips open before the arm moves.",
    },
  },
  peak_hand_speed: {
    below: {
      title: "Accelerate more through contact",
      message: "Aim to be at full speed at the moment of contact rather than before it; relax the arm in the backswing.",
      reason: "Ball speed and spin depend mostly on racket speed at contact. Tension in the backswing slows the acceleration of the forearm.",
    },
  },
  elbow_contact: {
    above: {
      title: "Keep a little more bend in the elbow at contact",
      message: "Contact the ball a bit closer to your body with the elbow bent around 110–125°.",
      reason: "A nearly straight arm makes a long lever that is slow to rotate and harder to control; a bent elbow lets the forearm whip through.",
    },
    below: {
      title: "Give the arm a bit more room",
      message: "Meet the ball slightly further in front so the elbow is not cramped at contact.",
      reason: "A very bent elbow at contact usually means the ball is too close; the forearm cannot accelerate fully.",
    },
  },
  min_knee: {
    above: {
      title: "Bend your knees more in the ready position",
      message: "Sit a little lower so you can push from the legs into the stroke.",
      reason: "The stroke's energy starts at the floor. With straight legs you cannot push and rotate from the ground, so the trunk and arm have to compensate.",
      drill: "Footwork: 2 min side-to-side shuffle in a low stance between strokes.",
    },
  },
  forward_s: {
    above: {
      title: "Make the forward swing shorter and faster",
      message: "Keep the same backswing but accelerate into the ball in a shorter time.",
      reason: "A slow forward swing usually means low peak speed and late contact.",
    },
  },
};

export function makeComparison(result: Result, refId: string): Comparison {
  const ref = MOCK_REFERENCES.find((r) => r.id === refId) ?? MOCK_REFERENCES[0];
  const table = REF_TABLE[ref.id] ?? {};
  const rowFor = (type: string, key: string, you: number, unc: number | null, label: string, unit: string): CompareRow | null => {
    const rn = table[type]?.[key];
    if (!rn) return null;
    const { verdict, z } = verdictOf(you, unc, rn);
    return {
      metric: key, label, unit, you: Math.round(you * 1000) / 1000, you_unc: unc,
      ref_mean: rn.mean, ref_sd: rn.sd, ref_range: rn.range ?? null,
      z: z == null ? null : Math.round(z * 100) / 100, verdict, source: ref.source,
    };
  };
  const by_type: Comparison["by_type"] = {};
  for (const [type, info] of Object.entries(result.summary.by_type)) {
    const rows: CompareRow[] = [];
    for (const [key, m] of Object.entries(info.metrics)) {
      const unc = result.strokes.find((s) => s.type === type)?.metrics[key]?.uncertainty ?? null;
      const r = rowFor(type, key, m.mean, unc == null ? null : unc / Math.sqrt(info.n), m.label, m.unit);
      if (r) rows.push(r);
    }
    if (rows.length) by_type[type] = rows;
  }
  const strokes = result.strokes.map((s) => ({
    id: s.id,
    rows: Object.entries(s.metrics).map(([k, m]) => rowFor(s.type, k, m.value ?? NaN, m.uncertainty, m.label, m.unit)).filter((r): r is CompareRow => !!r),
  }));
  const tips: Tip[] = [];
  for (const [type, rows] of Object.entries(by_type)) {
    for (const row of rows) {
      if (row.verdict !== "below" && row.verdict !== "above") continue;
      const rule = TIP_RULES[row.metric]?.[row.verdict];
      if (!rule) continue;
      const az = Math.abs(row.z ?? 1.5);
      const ids = strokes.filter((s) => result.strokes.find((x) => x.id === s.id)?.type === type)
        .filter((s) => s.rows.some((r) => r.metric === row.metric && r.verdict === row.verdict)).map((s) => s.id);
      const refStr = row.ref_sd != null ? `${row.ref_mean} ± ${row.ref_sd}` : row.ref_range ? `${row.ref_range[0]}–${row.ref_range[1]}` : `${row.ref_mean}`;
      tips.push({
        ...rule,
        id: `${type.slice(0, 2)}_${row.verdict}_${row.metric}`,
        stroke_type: type,
        priority: az > 2 ? "high" : az > 1.4 ? "medium" : "low",
        confidence: row.you_unc != null && Math.abs(row.you - row.ref_mean) > 2 * row.you_unc ? "high" : az > 1.5 ? "medium" : "low",
        evidence: `Your ${row.label.toLowerCase()}: ${row.you.toFixed(row.unit === "s" ? 2 : 1)}${row.you_unc != null ? ` ± ${row.you_unc.toFixed(row.unit === "s" ? 2 : 1)}` : ""} ${row.unit} (ref ${refStr} ${row.unit}, ${ref.label})`,
        stroke_ids: ids.length ? ids : result.strokes.filter((s) => s.type === type).map((s) => s.id),
      });
    }
  }
  const order = { high: 0, medium: 1, low: 2 } as const;
  tips.sort((a, b) => order[a.priority] - order[b.priority]);
  tips.push({
    id: "all_recording_angle", stroke_type: "all", priority: "low", confidence: "medium",
    title: "Film from 45° for more reliable rotation numbers",
    message: "Next time put the phone at about 45° between side-on and behind you.",
    reason: "With one camera, motion towards or away from the lens is estimated least accurately. A 45° view splits trunk rotation between both image axes.",
    evidence: "Camera was side-on; trunk rotation uncertainty ±9°.",
    stroke_ids: [],
  });

  const cmp: Comparison = { ref, strokes, by_type, tips };
  if (ref.has_motion) {
    const refResult = makeResult("ref", { seed: 99, strokes: defaultStrokes(5).map((s) => ({ ...s, amp: 1.2, swing: s.swing * 0.88 })) });
    cmp.ghost = {};
    cmp.you_mean = {};
    for (const type of ["forehand", "backhand"]) {
      const g = meanMotion(refResult, type);
      const y = meanMotion(result, type);
      if (g) cmp.ghost[type] = { joints: refResult.skeleton.joints, ...g };
      if (y) cmp.you_mean[type] = y;
    }
  }
  return cmp;
}
