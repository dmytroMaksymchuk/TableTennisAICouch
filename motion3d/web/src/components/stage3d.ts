// three.js scene: a render-on-demand stage (fixed camera, floor shadow), a capsule mannequin, and the
// optional table, ball and racket. The camera never follows the player frame by frame: pelvis noise
// would shake the whole scene.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { TableScene } from "../types";
import type { Part } from "../util/tips";

export type ViewPreset = "side" | "front" | "top" | "persp";
export type Box = { min: number[]; max: number[] };

export const BG = 0x0e1116;
export const COL_BODY = 0xd9dee4;
export const COL_PLAY = 0xf6f8fa;
export const COL_TINT = 0xffb020;
export const COL_GHOST = 0x5ec8ff;

const UP = new THREE.Vector3(0, 1, 0);
const v3 = (p: number[]) => new THREE.Vector3(p[0], p[1], p[2]);

export class Stage {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  /** horizontal direction the player faces the table (world +z until a table is known) */
  forward = new THREE.Vector3(0, 0, 1);
  hasTable = false;
  handSign = 1; // 1 right-handed, -1 left-handed
  /** the table's extent, included in the top view */
  tableBox: Box | null = null;
  onFrame: (() => void) | null = null;
  private ro: ResizeObserver;
  private pending = false;
  private disposed = false;
  private light: THREE.DirectionalLight;
  private box: Box = { min: [-0.6, 0, -0.6], max: [0.6, 1.8, 0.6] };
  private view: ViewPreset = "persp";
  private tween = 0;

  constructor(private host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    host.appendChild(this.renderer.domElement);
    this.scene.background = new THREE.Color(BG);
    this.scene.fog = new THREE.Fog(BG, 7, 14);
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.05, 60);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = false;
    this.controls.enablePan = false;
    this.controls.addEventListener("change", () => this.render());

    this.scene.add(new THREE.HemisphereLight(0xdfe8f5, 0x202830, 1.5));
    this.light = new THREE.DirectionalLight(0xffffff, 2.0);
    this.light.castShadow = true;
    this.light.shadow.mapSize.set(1024, 1024);
    this.light.shadow.radius = 6;
    this.light.shadow.bias = -0.0005;
    const c = this.light.shadow.camera;
    c.left = c.bottom = -2.4; c.right = c.top = 2.4; c.near = 0.5; c.far = 9;
    this.scene.add(this.light, this.light.target);
    const rim = new THREE.DirectionalLight(0x88bbff, 0.8);
    rim.position.set(-2, 2, -3);
    this.scene.add(rim);

    const floor = new THREE.Mesh(new THREE.CircleGeometry(12, 64), new THREE.MeshStandardMaterial({ color: 0x1b222c, roughness: 1 }));
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    this.scene.add(floor);

    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(host);
    this.resize();
  }

  /** Floor rings under the player, 0.5 m apart, to read distances. */
  rings(x: number, z: number) {
    const g = new THREE.Group();
    const mat = new THREE.MeshBasicMaterial({ color: 0x3a4657, transparent: true, opacity: 0.55 });
    for (let r = 0.5; r <= 2; r += 0.5) {
      const m = new THREE.Mesh(new THREE.RingGeometry(r - 0.004, r + 0.004, 72), mat);
      m.rotation.x = -Math.PI / 2;
      m.position.set(x, 0.002, z);
      g.add(m);
    }
    this.scene.add(g);
  }

  /** Frame the player's movement range (one stroke). The camera then stays still until the next call. */
  frame(box: Box, animate = true) {
    this.box = box;
    this.place(this.view, animate);
  }

  setView(v: ViewPreset) {
    this.view = v;
    this.place(v, true);
  }

  private place(v: ViewPreset, animate: boolean) {
    const min = v3(this.box.min), max = v3(this.box.max);
    min.y = Math.min(min.y, 0);
    if (v === "top" && this.tableBox) { min.min(v3(this.tableBox.min)); max.max(v3(this.tableBox.max)); }
    const target = min.clone().add(max).multiplyScalar(0.5);
    const size = max.clone().sub(min);
    const vf = THREE.MathUtils.degToRad(this.camera.fov);
    const hf = 2 * Math.atan(Math.tan(vf / 2) * this.camera.aspect);
    const dist = Math.max((size.y / 2) / Math.tan(vf / 2), (Math.max(size.x, size.z) * 0.55) / Math.tan(hf / 2)) * 1.14 + Math.max(size.x, size.z) * 0.3;
    const f = this.forward;
    const right = new THREE.Vector3(-f.z, 0, f.x);
    const side = right.multiplyScalar(this.handSign); // towards the playing side
    let dir: THREE.Vector3;
    if (v === "side") dir = side.clone().add(new THREE.Vector3(0, 0.08, 0));
    else if (v === "front") dir = f.clone().add(new THREE.Vector3(0, 0.08, 0));
    else if (v === "top") dir = new THREE.Vector3(-f.x * 0.01, 1, -f.z * 0.01);
    else dir = f.clone().multiplyScalar(this.hasTable ? -0.75 : 0.75).addScaledVector(side, 0.75).add(new THREE.Vector3(0, 0.38, 0));
    // seen from above, height does not matter: fit the floor plan instead
    const range = v === "top" ? (Math.hypot(size.x, size.z) / 2 / Math.tan(Math.min(vf, hf) / 2)) * 1.05 + max.y : dist;
    const pos = target.clone().addScaledVector(dir.normalize(), range);

    // fog starts behind the subject, however far the camera has to be
    const fog = this.scene.fog as THREE.Fog;
    fog.near = range + 3;
    fog.far = range + 10;
    this.light.position.set(target.x + 1.2, 4.2, target.z + 1.6);
    this.light.target.position.set(target.x, 0, target.z);
    cancelAnimationFrame(this.tween);
    const p0 = this.camera.position.clone(), t0 = this.controls.target.clone();
    const apply = (k: number) => {
      this.camera.position.lerpVectors(p0, pos, k);
      this.controls.target.lerpVectors(t0, target, k);
      this.controls.update();
      this.render();
    };
    if (!animate) { apply(1); return; }
    const start = performance.now();
    const step = (now: number) => {
      const k = Math.min(1, Math.max(0, (now - start) / 380));
      apply(k * k * (3 - 2 * k));
      if (k < 1) this.tween = requestAnimationFrame(step);
    };
    this.tween = requestAnimationFrame(step);
  }

  resize() {
    const w = this.host.clientWidth || 300;
    const h = this.host.clientHeight || 300;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (this.controls) this.place(this.view, false);
  }

  render() {
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => {
      this.pending = false;
      if (this.disposed) return;
      this.onFrame?.();
      this.renderer.render(this.scene, this.camera);
    });
  }

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.tween);
    this.ro.disconnect();
    this.controls.dispose();
    this.scene.traverse((o) => {
      const m = o as THREE.Mesh;
      m.geometry?.dispose?.();
      const mat = m.material as THREE.Material | THREE.Material[] | undefined;
      if (Array.isArray(mat)) mat.forEach((x) => x.dispose()); else mat?.dispose?.();
    });
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
  }
}

type Limb = { part: Part; a: string; b: string; ra: number; rb: number; mesh: THREE.Mesh; sa: THREE.Mesh; sb: THREE.Mesh };

const RINGS = [
  // [height along hips->shoulders, half width (fraction of hip..shoulder width), half depth m]
  [-0.08, 0.72, 0.075], [0.06, 1.0, 0.1], [0.34, 0.82, 0.085], [0.7, 1.0, 0.115], [0.94, 1.02, 0.095], [1.06, 0.55, 0.05],
];
const SEG = 20;

/** Smooth mannequin built from tapered capsules and a lofted torso. */
export class BodyRig {
  group = new THREE.Group();
  private limbs: Limb[] = [];
  private mats = new Map<Part, THREE.MeshStandardMaterial>();
  private torso: THREE.Mesh;
  private head: THREE.Mesh;
  private neck: Limb;
  private hands: { part: Part; mesh: THREE.Mesh; joint: string }[] = [];
  private k: number;
  private idx: Record<string, number> = {};

  constructor(joints: string[], opts: { height?: number; hand?: "right" | "left"; ghost?: boolean; color?: number } = {}) {
    joints.forEach((n, i) => { this.idx[n] = i; });
    const k = (this.k = (opts.height ?? 1.75) / 1.75);
    const ghost = !!opts.ghost;
    const play = opts.hand === "left" ? "l" : "r";
    const mat = (part: Part) => {
      let m = this.mats.get(part);
      if (!m) {
        const color = opts.color ?? (ghost ? COL_GHOST : part.endsWith(`_${play}`) && /^(upper|fore|hand)/.test(part) ? COL_PLAY : COL_BODY);
        m = new THREE.MeshStandardMaterial({ color, roughness: 0.62, metalness: 0.02, transparent: ghost, opacity: ghost ? 0.2 : 1, depthWrite: !ghost, emissive: ghost ? color : 0x000000, emissiveIntensity: ghost ? 0.25 : 0 });
        m.userData.base = color;
        this.mats.set(part, m);
      }
      return m;
    };
    const ball = new THREE.SphereGeometry(1, 18, 12);
    const add = (m: THREE.Mesh) => { m.castShadow = !ghost; this.group.add(m); return m; };
    const limb = (part: Part, a: string, b: string, ra: number, rb: number): Limb => {
      const g = new THREE.CylinderGeometry(rb * k, ra * k, 1, 16, 1, true);
      g.translate(0, 0.5, 0);
      const l = { part, a, b, ra: ra * k, rb: rb * k, mesh: add(new THREE.Mesh(g, mat(part))), sa: add(new THREE.Mesh(ball, mat(part))), sb: add(new THREE.Mesh(ball, mat(part))) };
      l.sa.scale.setScalar(ra * k);
      l.sb.scale.setScalar(rb * k);
      return l;
    };
    for (const s of ["l", "r"] as const) {
      this.limbs.push(
        limb(`thigh_${s}`, `${s}_hip`, `${s}_knee`, 0.078, 0.052),
        limb(`shin_${s}`, `${s}_knee`, `${s}_ankle`, 0.052, 0.034),
        limb(`upper_${s}`, `${s}_shoulder`, `${s}_elbow`, 0.052, 0.036),
        limb(`fore_${s}`, `${s}_elbow`, `${s}_wrist`, 0.037, 0.024),
        limb(`foot_${s}`, `${s}_heel`, `${s}_bigtoe`, 0.045, 0.032),
      );
      const hand = add(new THREE.Mesh(ball, mat(`hand_${s}`)));
      hand.scale.set(0.035 * k, 0.05 * k, 0.026 * k);
      this.hands.push({ part: `hand_${s}`, mesh: hand, joint: `${s}_hand_mid` });
    }
    this.neck = limb("head", "nose", "nose", 0.045, 0.04);
    this.head = add(new THREE.Mesh(ball, mat("head")));
    this.head.scale.set(0.09 * k, 0.115 * k, 0.1 * k);

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array((RINGS.length * SEG + 2) * 3), 3));
    const ix: number[] = [];
    const bottom = RINGS.length * SEG, top = bottom + 1;
    for (let r = 0; r < RINGS.length - 1; r++) {
      for (let s = 0; s < SEG; s++) {
        const a = r * SEG + s, b = r * SEG + ((s + 1) % SEG);
        ix.push(a, a + SEG, b, b, a + SEG, b + SEG);
      }
    }
    for (let s = 0; s < SEG; s++) {
      const n = (s + 1) % SEG;
      ix.push(bottom, s, n);
      ix.push(top, (RINGS.length - 1) * SEG + n, (RINGS.length - 1) * SEG + s);
    }
    geo.setIndex(ix);
    this.torso = add(new THREE.Mesh(geo, mat("torso")));
    this.torso.frustumCulled = false;
  }

  highlight(parts: Part[]) {
    const on = new Set(parts);
    for (const [part, m] of this.mats) {
      const hit = on.has(part);
      m.color.setHex(hit ? COL_TINT : (m.userData.base as number));
      if (!m.transparent) { m.emissive.setHex(hit ? COL_TINT : 0x000000); m.emissiveIntensity = hit ? 0.22 : 0; }
    }
  }

  private place(l: Limb, a: THREE.Vector3, b: THREE.Vector3) {
    const d = b.clone().sub(a);
    const len = d.length();
    l.mesh.position.copy(a);
    l.mesh.scale.set(1, Math.max(1e-4, len), 1);
    if (len > 1e-4) l.mesh.quaternion.setFromUnitVectors(UP, d.divideScalar(len));
    l.sa.position.copy(a);
    l.sb.position.copy(b);
  }

  update(pose: number[][] | undefined) {
    if (!pose || !pose.length) { this.group.visible = false; return; }
    this.group.visible = true;
    const j = (n: string) => (this.idx[n] != null && pose[this.idx[n]] ? v3(pose[this.idx[n]]) : null);
    for (const l of this.limbs) {
      const a = j(l.a), b = j(l.b);
      const vis = !!a && !!b;
      l.mesh.visible = l.sa.visible = l.sb.visible = vis;
      if (a && b) this.place(l, a, b);
    }
    for (const h of this.hands) {
      const p = j(h.joint), w = j(h.joint.replace("hand_mid", "wrist"));
      h.mesh.visible = !!(p && w);
      if (!p || !w) continue;
      h.mesh.position.copy(w).lerp(p, 0.75);
      h.mesh.quaternion.setFromUnitVectors(UP, p.clone().sub(w).normalize());
    }
    const lh = j("l_hip"), rh = j("r_hip"), ls = j("l_shoulder"), rs = j("r_shoulder");
    if (!lh || !rh || !ls || !rs) { this.torso.visible = false; return; }
    this.torso.visible = true;
    const k = this.k;
    const hc = lh.clone().add(rh).multiplyScalar(0.5);
    const sc = ls.clone().add(rs).multiplyScalar(0.5);
    const spine = sc.clone().sub(hc);
    const up = spine.clone().normalize();
    const latH = lh.clone().sub(rh), latS = ls.clone().sub(rs);
    const wH = latH.length() / 2 + 0.06 * k, wS = latS.length() / 2;
    latH.normalize(); latS.normalize();
    const pos = this.torso.geometry.getAttribute("position") as THREE.BufferAttribute;
    const lat = new THREE.Vector3(), fwd = new THREE.Vector3(), c = new THREE.Vector3(), p = new THREE.Vector3();
    RINGS.forEach(([t, w, depth], r) => {
      const m = Math.min(1, Math.max(0, t));
      lat.copy(latH).lerp(latS, m).addScaledVector(up, -lat.dot(up)).normalize();
      fwd.crossVectors(lat, up).normalize();
      c.copy(hc).addScaledVector(spine, t);
      const half = (wH + (wS - wH) * m) * w;
      for (let s = 0; s < SEG; s++) {
        const a = (s / SEG) * Math.PI * 2;
        p.copy(c).addScaledVector(lat, Math.cos(a) * half).addScaledVector(fwd, Math.sin(a) * depth * k);
        pos.setXYZ(r * SEG + s, p.x, p.y, p.z);
      }
      if (r === 0) pos.setXYZ(RINGS.length * SEG, c.x, c.y, c.z);
      if (r === RINGS.length - 1) pos.setXYZ(RINGS.length * SEG + 1, c.x, c.y, c.z);
    });
    pos.needsUpdate = true;
    this.torso.geometry.computeVertexNormals();

    const nose = j("nose"), le = j("l_ear"), re = j("r_ear");
    const headC = le && re ? le.add(re).multiplyScalar(0.5) : nose;
    this.head.visible = !!headC;
    this.neck.mesh.visible = this.neck.sa.visible = this.neck.sb.visible = !!headC;
    if (headC) {
      if (nose) headC.lerp(nose, 0.2);
      this.head.position.copy(headC);
      this.place(this.neck, sc.clone(), headC);
    }
  }
}

/** Disc under a foot that is on the floor and still. Display only: it does not lock the foot. */
export class FootDiscs {
  group = new THREE.Group();
  private discs: THREE.Mesh[] = [];
  constructor() {
    const mat = new THREE.MeshBasicMaterial({ color: 0x2dd4bf, transparent: true, opacity: 0.55, depthWrite: false });
    for (let i = 0; i < 2; i++) {
      const m = new THREE.Mesh(new THREE.RingGeometry(0.085, 0.13, 40), mat);
      m.rotation.x = -Math.PI / 2;
      this.discs.push(m);
      this.group.add(m);
    }
  }
  /** [x, z] of the planted foot, or null when it is lifted or moving */
  set(feet: ([number, number] | null)[]) {
    this.discs.forEach((d, i) => {
      const f = feet[i];
      d.visible = !!f;
      if (f) d.position.set(f[0], 0.006, f[1]);
    });
  }
}

/** Fading ribbon along a path (oldest first). */
export class Trail {
  mesh: THREE.Mesh;
  private geom = new THREE.BufferGeometry();
  private col: THREE.Color;
  constructor(private max = 120, color = 0x2dd4bf, private width = 0.014) {
    this.col = new THREE.Color(color);
    this.geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(max * 6), 3));
    this.geom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(max * 8), 4));
    const ix: number[] = [];
    for (let i = 0; i < max - 1; i++) ix.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 2, 2 * i + 1, 2 * i + 3);
    this.geom.setIndex(ix);
    this.geom.setDrawRange(0, 0);
    this.mesh = new THREE.Mesh(this.geom, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide }));
    this.mesh.frustumCulled = false;
  }
  set(points: number[][], camera: THREE.Camera) {
    const pts = points.slice(-this.max);
    const pos = this.geom.getAttribute("position") as THREE.BufferAttribute;
    const col = this.geom.getAttribute("color") as THREE.BufferAttribute;
    const n = pts.length;
    for (let i = 0; i < n; i++) {
      const p = v3(pts[i]);
      const tan = v3(pts[Math.min(n - 1, i + 1)]).sub(v3(pts[Math.max(0, i - 1)]));
      const off = tan.cross(camera.position.clone().sub(p)).normalize();
      const age = n > 1 ? i / (n - 1) : 1;
      off.multiplyScalar(this.width * (0.25 + 0.75 * age));
      pos.setXYZ(2 * i, p.x + off.x, p.y + off.y, p.z + off.z);
      pos.setXYZ(2 * i + 1, p.x - off.x, p.y - off.y, p.z - off.z);
      for (const k of [0, 1]) col.setXYZW(2 * i + k, this.col.r, this.col.g, this.col.b, age * age * 0.9);
    }
    pos.needsUpdate = col.needsUpdate = true;
    this.geom.setDrawRange(0, Math.max(0, n - 1) * 6);
  }
}

/** Thin bar through two points (hip and shoulder lines). */
export class Bar {
  mesh: THREE.Mesh;
  constructor(color: number) {
    const g = new THREE.CylinderGeometry(0.009, 0.009, 1, 8);
    this.mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true, opacity: 0.95 }));
    this.mesh.renderOrder = 5;
  }
  set(a: number[] | undefined, b: number[] | undefined, extend = 1.7) {
    this.mesh.visible = !!(a && b);
    if (!a || !b) return;
    const pa = v3(a), d = v3(b).sub(pa);
    const len = d.length();
    this.mesh.position.copy(pa).addScaledVector(d, 0.5);
    this.mesh.scale.set(1, len * extend, 1);
    this.mesh.quaternion.setFromUnitVectors(UP, d.normalize());
  }
}

/** Centre of the playing surface from the near-left corner and the two table axes. */
export function tableCentre(t: TableScene): THREE.Vector3 {
  const [L, W] = t.size ?? [2.74, 1.525];
  return v3(t.origin).addScaledVector(v3(t.x_axis), L / 2).addScaledVector(v3(t.z_axis), W / 2);
}

/** Table with top, lines, net and legs, standing on the floor (y = 0). */
export function makeTable(t: TableScene): THREE.Group {
  const g = new THREE.Group();
  const [L, W, h] = t.size ?? [2.74, 1.525, 0.76];
  const net = t.net_height ?? 0.1525;
  const x = v3(t.x_axis).setY(0).normalize();
  const z = new THREE.Vector3().crossVectors(x, UP).normalize(); // right-handed; the table is symmetric
  g.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, UP, z));
  g.position.copy(tableCentre(t)).setY(h);
  const box = (w: number, ht: number, d: number, color: number, px = 0, py = 0, pz = 0, opacity = 1) => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, ht, d), new THREE.MeshStandardMaterial({ color, roughness: 0.8, transparent: opacity < 1, opacity }));
    mesh.position.set(px, py, pz);
    mesh.castShadow = mesh.receiveShadow = opacity === 1;
    g.add(mesh);
  };
  const line = 0.02;
  box(L, 0.03, W, 0x1d5c8f, 0, -0.015, 0);
  for (const s of [-1, 1]) {
    box(L, 0.002, line, 0xeef3f8, 0, 0.002, (s * (W - line)) / 2);
    box(line, 0.002, W, 0xeef3f8, (s * (L - line)) / 2, 0.002, 0);
  }
  box(L, 0.002, 0.004, 0xbcd0e0, 0, 0.002, 0);
  box(0.008, net, W + 0.3, 0xcfd8e3, 0, net / 2, 0, 0.35);
  box(0.012, 0.012, W + 0.3, 0xffffff, 0, net, 0);
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) box(0.05, h - 0.03, 0.05, 0x2a333f, sx * (L / 2 - 0.22), -(h + 0.03) / 2, sz * (W / 2 - 0.14));
  return g;
}

export function makeBall(): THREE.Mesh {
  const m = new THREE.Mesh(new THREE.SphereGeometry(0.022, 16, 12), new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0x9aa3ad }));
  m.castShadow = true;
  return m;
}

export function makeBlade(): THREE.Group {
  const g = new THREE.Group();
  const face = new THREE.Mesh(new THREE.CylinderGeometry(0.078, 0.078, 0.014, 32), new THREE.MeshStandardMaterial({ color: 0xd8404a, roughness: 0.6 }));
  face.rotation.x = Math.PI / 2;
  face.castShadow = true;
  g.add(face);
  return g;
}
