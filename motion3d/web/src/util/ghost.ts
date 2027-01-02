// Place a reference ("ghost") mean stroke on top of the player's own stroke: same hand, same size,
// pelvis and hip line matched at ball contact. Pure, covered by vitest.
import type { MeanMotion } from "../types";
import { poseAtRel } from "./logic";

export type Ghost = { joints: string[]; t_rel: number[]; pose3d: number[][][] };

/** A reference's mean stroke as it came from the server, before it is placed on the player. */
export type RefMotion = MeanMotion & { joints: string[] };

const LEG_TORSO: [string, string][] = [["l_hip", "l_knee"], ["l_knee", "l_ankle"], ["r_hip", "r_knee"], ["r_knee", "r_ankle"], ["l_shoulder", "l_hip"], ["r_shoulder", "r_hip"]];

function bodySize(joints: string[], pose: number[][]): number {
  let s = 0;
  for (const [a, b] of LEG_TORSO) {
    const p = pose[joints.indexOf(a)], q = pose[joints.indexOf(b)];
    if (p && q) s += Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  }
  return s;
}

const swapSide = (n: string) => (n.startsWith("l_") ? `r_${n.slice(2)}` : n.startsWith("r_") ? `l_${n.slice(2)}` : n);

/** Returns the ghost mapped into the player's joint order and world position. `userContact` is the
 * player's pose at ball contact; `mirror` flips a right-handed reference for a left-handed player. */
export function alignGhost(userJoints: string[], userContact: number[][], joints: string[], motion: MeanMotion, mirror = false): Ghost {
  const order = userJoints.map((n) => joints.indexOf(mirror ? swapSide(n) : n));
  const mx = mirror ? -1 : 1;
  const poses = motion.pose3d.map((p) => order.map((i) => (i >= 0 ? [mx * p[i][0], p[i][1], p[i][2]] : [0, 0, 0])));
  const ref = poseAtRel(motion.t_rel, poses, 0);
  const lh = userJoints.indexOf("l_hip"), rh = userJoints.indexOf("r_hip");
  if (!ref.length || lh < 0 || rh < 0) return { joints: userJoints, t_rel: motion.t_rel, pose3d: poses };
  const yaw = (p: number[][]) => Math.atan2(p[lh][2] - p[rh][2], p[lh][0] - p[rh][0]);
  const mid = (p: number[][]) => [(p[lh][0] + p[rh][0]) / 2, (p[lh][2] + p[rh][2]) / 2];
  const a = yaw(userContact) - yaw(ref);
  const c = Math.cos(a), s = Math.sin(a);
  const size = bodySize(userJoints, ref);
  const k = size > 0 ? bodySize(userJoints, userContact) / size : 1;
  const [ux, uz] = mid(userContact);
  const [gx, gz] = mid(ref);
  return {
    joints: userJoints,
    t_rel: motion.t_rel,
    pose3d: poses.map((p) => p.map((q) => {
      const x = q[0] - gx, z = q[2] - gz;
      return [ux + k * (c * x - s * z), k * q[1], uz + k * (s * x + c * z)];
    })),
  };
}
