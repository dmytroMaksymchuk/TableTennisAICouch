"""Skeleton definition: which COCO-WholeBody keypoints we keep, bones, and body-segment priors."""

from __future__ import annotations

# (name, index in COCO-WholeBody 133)
_JOINTS: list[tuple[str, int]] = [
    ("nose", 0),
    ("l_ear", 3),
    ("r_ear", 4),
    ("l_shoulder", 5),
    ("r_shoulder", 6),
    ("l_elbow", 7),
    ("r_elbow", 8),
    ("l_wrist", 9),
    ("r_wrist", 10),
    ("l_hip", 11),
    ("r_hip", 12),
    ("l_knee", 13),
    ("r_knee", 14),
    ("l_ankle", 15),
    ("r_ankle", 16),
    ("l_bigtoe", 17),
    ("l_heel", 19),
    ("r_bigtoe", 20),
    ("r_heel", 22),
    ("l_hand_index", 96),
    ("l_hand_mid", 100),
    ("l_hand_pinky", 108),
    ("r_hand_index", 117),
    ("r_hand_mid", 121),
    ("r_hand_pinky", 129),
]

JOINTS: list[str] = [n for n, _ in _JOINTS]
WB_INDEX: list[int] = [i for _, i in _JOINTS]
J = len(JOINTS)
IDX: dict[str, int] = {n: i for i, n in enumerate(JOINTS)}

# Bones with constant length: (name, a, b). Names without side prefix pair left/right for symmetry.
BONES: list[tuple[str, str, str]] = [
    ("ear_width", "l_ear", "r_ear"),
    ("l_nose_ear", "nose", "l_ear"),
    ("r_nose_ear", "nose", "r_ear"),
    ("shoulder_width", "l_shoulder", "r_shoulder"),
    ("hip_width", "l_hip", "r_hip"),
    ("l_torso", "l_shoulder", "l_hip"),
    ("r_torso", "r_shoulder", "r_hip"),
    ("l_upper_arm", "l_shoulder", "l_elbow"),
    ("r_upper_arm", "r_shoulder", "r_elbow"),
    ("l_forearm", "l_elbow", "l_wrist"),
    ("r_forearm", "r_elbow", "r_wrist"),
    ("l_thigh", "l_hip", "l_knee"),
    ("r_thigh", "r_hip", "r_knee"),
    ("l_shank", "l_knee", "l_ankle"),
    ("r_shank", "r_knee", "r_ankle"),
    ("l_heel", "l_ankle", "l_heel"),
    ("r_heel", "r_ankle", "r_heel"),
    ("l_foot", "l_ankle", "l_bigtoe"),
    ("r_foot", "r_ankle", "r_bigtoe"),
    ("l_sole", "l_heel", "l_bigtoe"),
    ("r_sole", "r_heel", "r_bigtoe"),
    ("l_hand_index", "l_wrist", "l_hand_index"),
    ("r_hand_index", "r_wrist", "r_hand_index"),
    ("l_hand_mid", "l_wrist", "l_hand_mid"),
    ("r_hand_mid", "r_wrist", "r_hand_mid"),
    ("l_hand_pinky", "l_wrist", "l_hand_pinky"),
    ("r_hand_pinky", "r_wrist", "r_hand_pinky"),
    ("l_knuckles", "l_hand_index", "l_hand_pinky"),
    ("r_knuckles", "r_hand_index", "r_hand_pinky"),
]
BONE_PAIRS: list[tuple[int, int]] = [(IDX[a], IDX[b]) for _, a, b in BONES]

# Extra lines only for drawing (not length constrained)
DRAW_BONES: list[tuple[int, int]] = BONE_PAIRS + [(IDX["l_shoulder"], IDX["nose"]), (IDX["r_shoulder"], IDX["nose"])]


def symmetric_pairs() -> list[tuple[int, int]]:
    """Indices into BONES of left/right partner bones."""
    names = [b[0] for b in BONES]
    out = []
    for i, n in enumerate(names):
        if n.startswith("l_"):
            r = "r_" + n[2:]
            if r in names:
                out.append((i, names.index(r)))
    return out


# Segment lengths as a fraction of standing height, for keypoint-to-keypoint distances.
# Long-bone values follow Drillis & Contini / Winter (Biomechanics and Motor Control of Human
# Movement, 4th ed., 2009, Fig. 4.1). Keypoint models do not mark anatomical landmarks exactly,
# so these are only used to initialise the fit and to set the overall scale (see `STATURE_CHAIN`).
HEIGHT_FRACTION: dict[str, float] = {
    "shoulder_width": 0.200,
    "hip_width": 0.115,
    "torso": 0.298,  # RTMW keypoints: mid-hip to mid-shoulder is longer than Winter's 0.288 (eval/scale)
    "upper_arm": 0.186,
    "forearm": 0.146,
    "thigh": 0.233,  # keypoint hip sits below the joint centre: 0.245 in Winter
    "shank": 0.219,  # keypoint ankle sits above the malleolus: 0.246 in Winter
    "heel": 0.035,
    "foot": 0.115,
    "sole": 0.140,
    "hand_index": 0.050,
    "hand_mid": 0.055,
    "hand_pinky": 0.045,
    "knuckles": 0.040,
    "ear_width": 0.085,
    "nose_ear": 0.065,
}

# shank + thigh + torso as a fraction of height, measured between RTMW keypoints on upright frames of a
# subject of known height (eval/scale/README.md); the Winter anthropometric value is 0.779
STATURE_CHAIN = ("shank", "thigh", "torso")
STATURE_CHAIN_FRACTION = 0.750


def prior_length(bone_name: str, height_m: float) -> float:
    key = bone_name[2:] if bone_name[:2] in ("l_", "r_") else bone_name
    return HEIGHT_FRACTION[key] * height_m


# Body segment mass fractions (Winter 2009 / Dempster) for a rough centre of mass, with
# the segment COM as a fraction along proximal -> distal.
SEGMENTS_COM: list[tuple[str, str, str, float, float]] = [
    # name, proximal, distal, mass fraction, com fraction from proximal
    ("head_neck", "mid_shoulder", "head", 0.081, 1.0),
    ("trunk", "mid_hip", "mid_shoulder", 0.497, 0.50),
    ("l_upper_arm", "l_shoulder", "l_elbow", 0.028, 0.436),
    ("r_upper_arm", "r_shoulder", "r_elbow", 0.028, 0.436),
    ("l_forearm", "l_elbow", "l_wrist", 0.016, 0.430),
    ("r_forearm", "r_elbow", "r_wrist", 0.016, 0.430),
    ("l_hand", "l_wrist", "l_hand_mid", 0.006, 0.506),
    ("r_hand", "r_wrist", "r_hand_mid", 0.006, 0.506),
    ("l_thigh", "l_hip", "l_knee", 0.100, 0.433),
    ("r_thigh", "r_hip", "r_knee", 0.100, 0.433),
    ("l_shank", "l_knee", "l_ankle", 0.0465, 0.433),
    ("r_shank", "r_knee", "r_ankle", 0.0465, 0.433),
    ("l_foot", "l_heel", "l_bigtoe", 0.0145, 0.50),
    ("r_foot", "r_heel", "r_bigtoe", 0.0145, 0.50),
]
