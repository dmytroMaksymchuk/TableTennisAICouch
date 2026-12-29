// three.js helpers: a render-on-demand stage with orbit camera, and a skeleton rig.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export type ViewPreset = "side" | "front" | "top" | "persp";

export class Stage {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  private ro: ResizeObserver;
  private pending = false;
  target = new THREE.Vector3(0, 0.95, 0);

  constructor(private host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    host.appendChild(this.renderer.domElement);
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.05, 100);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = false;
    this.controls.target.copy(this.target);
    this.controls.addEventListener("change", () => this.render());

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 2.2));
    const dl = new THREE.DirectionalLight(0xffffff, 1.4);
    dl.position.set(2, 4, 3);
    this.scene.add(dl);

    const grid = new THREE.GridHelper(6, 24, 0x5b7083, 0x2a3a48);
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.7;
    this.scene.add(grid);
    // facing direction (+z, towards the table)
    const arrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0.002, 0.3), 0.6, 0x14b8a6, 0.12, 0.07);
    this.scene.add(arrow);
    this.setView("persp");
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(host);
    this.resize();
  }

  setView(v: ViewPreset) {
    const t = this.target;
    const d = 3.6;
    const pos = {
      side: new THREE.Vector3(t.x + d, t.y, t.z + 0.001), // from the subject's left (+x)
      front: new THREE.Vector3(t.x, t.y, t.z + d), // from the table looking back at the player
      top: new THREE.Vector3(t.x, t.y + d + 1, t.z + 0.001),
      persp: new THREE.Vector3(t.x + 2.4, t.y + 1.0, t.z + 2.6),
    }[v];
    this.camera.position.copy(pos);
    this.controls.target.copy(t);
    this.camera.up.set(0, 1, 0);
    this.controls.update();
    this.render();
  }

  /** Keep the orbit target on the subject: move target and camera together in the floor plane. */
  follow(x: number, z: number) {
    const dx = x - this.target.x, dz = z - this.target.z;
    if (Math.abs(dx) < 1e-4 && Math.abs(dz) < 1e-4) return;
    this.target.x = x; this.target.z = z;
    this.camera.position.x += dx; this.camera.position.z += dz;
    this.controls.target.copy(this.target);
    this.controls.update();
  }

  resize() {
    const w = this.host.clientWidth || 300;
    const h = this.host.clientHeight || 300;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.render();
  }

  render() {
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => {
      this.pending = false;
      this.renderer.render(this.scene, this.camera);
    });
  }

  dispose() {
    this.ro.disconnect();
    this.controls.dispose();
    this.scene.traverse((o) => {
      const m = o as THREE.Mesh;
      m.geometry?.dispose?.();
      const mat = m.material as THREE.Material | THREE.Material[] | undefined;
      if (Array.isArray(mat)) mat.forEach((x) => x.dispose()); else mat?.dispose?.();
    });
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}

const UP = new THREE.Vector3(0, 1, 0);

export class SkeletonRig {
  group = new THREE.Group();
  private joints: THREE.Mesh[] = [];
  private bones: THREE.Mesh[] = [];
  private a = new THREE.Vector3();
  private b = new THREE.Vector3();

  constructor(
    jointNames: string[],
    private boneIdx: [number, number][],
    opts: { color: number; opacity?: number; leftColor?: number; radius?: number },
  ) {
    const opacity = opts.opacity ?? 1;
    const r = opts.radius ?? 0.022;
    const mk = (c: number) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.5, transparent: opacity < 1, opacity, depthWrite: opacity >= 1 });
    const matR = mk(opts.color);
    const matL = mk(opts.leftColor ?? opts.color);
    const matC = mk(0xe2e8f0);
    const sph = new THREE.SphereGeometry(r, 14, 10);
    const small = new THREE.SphereGeometry(r * 0.55, 10, 8);
    jointNames.forEach((n) => {
      const isHand = n.includes("hand") || n.includes("toe") || n.includes("heel") || n.includes("ear");
      const mat = n.startsWith("l_") ? matL : n.startsWith("r_") ? matR : matC;
      const m = new THREE.Mesh(isHand ? small : sph, mat);
      this.joints.push(m);
      this.group.add(m);
    });
    const cyl = new THREE.CylinderGeometry(r * 0.55, r * 0.55, 1, 10, 1);
    cyl.translate(0, 0.5, 0);
    boneIdx.forEach(([i, j]) => {
      const ni = jointNames[i], nj = jointNames[j];
      const mat = ni.startsWith("l_") && nj.startsWith("l_") ? matL : ni.startsWith("r_") && nj.startsWith("r_") ? matR : matC;
      const m = new THREE.Mesh(cyl, mat);
      this.bones.push(m);
      this.group.add(m);
    });
  }

  update(pose: number[][] | undefined) {
    if (!pose || !pose.length) { this.group.visible = false; return; }
    this.group.visible = true;
    pose.forEach((p, i) => this.joints[i]?.position.set(p[0], p[1], p[2]));
    this.boneIdx.forEach(([i, j], k) => {
      const pi = pose[i], pj = pose[j];
      const m = this.bones[k];
      if (!pi || !pj) { m.visible = false; return; }
      this.a.set(pi[0], pi[1], pi[2]);
      this.b.set(pj[0], pj[1], pj[2]).sub(this.a);
      const l = this.b.length();
      m.visible = l > 1e-4;
      m.position.copy(this.a);
      m.scale.set(1, l, 1);
      m.quaternion.setFromUnitVectors(UP, this.b.normalize());
    });
  }
}

export class Trail {
  line: THREE.Line;
  private geom = new THREE.BufferGeometry();
  private max: number;
  constructor(max = 400, color = 0xf59e0b) {
    this.max = max;
    this.geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(max * 3), 3));
    this.geom.setDrawRange(0, 0);
    this.line = new THREE.Line(this.geom, new THREE.LineBasicMaterial({ color, linewidth: 2 }));
    this.line.frustumCulled = false;
  }
  set(points: number[][]) {
    const pos = this.geom.getAttribute("position") as THREE.BufferAttribute;
    const n = Math.min(this.max, points.length);
    for (let i = 0; i < n; i++) pos.setXYZ(i, points[i][0], points[i][1], points[i][2]);
    pos.needsUpdate = true;
    this.geom.setDrawRange(0, n);
  }
}
