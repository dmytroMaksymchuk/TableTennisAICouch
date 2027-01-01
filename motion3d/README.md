# motion3d: 3D motion analysis from one phone video

Film yourself with one phone, upload the video, and get:

- a 3D skeleton of your body for every frame (25 joints incl. hand knuckles, heels and toes), in metres, on a floor-aligned frame;
- speeds and accelerations (playing hand, wrist, elbow, centre of mass), joint angles, hip and shoulder rotation speeds;
- every swing found automatically, split into backswing / forward swing / contact / follow-through, labelled forehand or backhand;
- per-stroke metrics with a ± from the accuracy study, and how consistent you are across strokes;
- a comparison against published lab studies (numbers with citations) or against any other video you turn into a reference (e.g. a better player, or yourself last month), including a side-by-side 3D "ghost" of the mean stroke;
- coaching: the top 2-3 things to work on (what we saw with ± errors and which strokes, why it matters, a drill, what good looks like), what is already good, best/weakest stroke; gaps smaller than our measurement error are shown but not coached on (`coaching.py`, targets with citations inside).

Table tennis is the first sport. The motion engine (pose → 3D → kinematics → swing detection) is general; the
table-tennis parts are the forehand/backhand labelling, the literature mapping and `rules/table_tennis.yaml`.

## Run it

```powershell
cd motion3d
uv sync                                   # Python 3.12, torch cu124, onnxruntime-gpu
cd web; npm install; npm run build; cd ..
uv run motion3d-server                    # http://127.0.0.1:8765 (also reachable from a phone on the same Wi-Fi)
```

Command line, no web app:

```powershell
uv run motion3d-analyse ..\videos\IMG_6730.MOV --out data\cli\6730 --height 1.80
```

First run downloads model weights (~0.4 GB): RTMW3D-x and YOLOX (rtmlib) and MotionBERT (Hugging Face, `walterzhu/MotionBERT`).
A 45 s 60 fps 1080p clip takes about 3 minutes on an RTX 3070 laptop: video conversion ~25 s (skipped when the upload is
already constant-frame-rate H.264), pose ~1.8 min, 3D fit ~25 s, racket ~40 s; re-analysing with a cached pose takes ~1 min.
Per-stage seconds are saved in `result.json` (`timings`) and `<job>/timings.json`.

## Recording tips

- Phone on a tripod or something steady (a moving camera breaks the 3D floor frame), landscape.
- 60 fps at least; 120 or 240 fps slow motion is better for fast swings (peaks read low at low frame rates).
- Whole body in frame including the feet, the whole time. Side-on or 45° to the direction you play.
- Enter your height: all distances and speeds are scaled from it (5 cm wrong ≈ 3 % wrong speeds).
- One player close to the camera; others small or out of frame.

## How it works

| Stage | What | File |
|---|---|---|
| Normalise | ffmpeg → H.264, constant frame rate, ≤1080p; browser and pose read the same frames | `video.py` |
| 2D + depth | RTMW3D-x whole-body (133 keypoints + per-joint relative depth), YOLOX person detection, one tracked subject | `pose.py` |
| Temporal 3D | MotionBERT (243-frame transformer) lifts the 17 main joints; hands/feet/ears get RTMW3D depth offsets | `lifter.py` |
| Skeleton fit | Pinhole camera; per-frame 3D joints + one length per bone for the whole video; reprojection + depth + bone + symmetry + height + smoothness losses (Adam on GPU); floor plane from planted feet → world frame | `fit.py` |
| Kinematics | 12 Hz zero-lag Butterworth, central differences, joint angles, hip/shoulder heading, centre of mass (Winter segment masses) | `kinematics.py` |
| Strokes | Peaks of playing-hand speed moving forward; phases from speed minima; FH/BH from hand side and direction at contact | `strokes.py` |
| Compare + tips | Literature / clip references, verdicts that respect measurement uncertainty, YAML rules → tips | `references.py`, `compare.py`, `rules/` |
| Server | FastAPI, one worker thread, jobs under `data/jobs/<id>/` | `api.py` |

Contract between engine and web app: [SCHEMA.md](SCHEMA.md). Accuracy: [ACCURACY.md](ACCURACY.md).
Published reference values and their caveats: [references/LITERATURE.md](references/LITERATURE.md).

## Honest limits

- "Contact" is the moment of peak hand speed; the ball is not tracked here.
- We measure the hand (knuckles), not the racket. Published racket speeds (13–20 m/s) are not comparable to our
  hand speeds, so hand speed is only compared against video references, never against literature.
- Depth (towards/away from the camera) is the least certain direction; see ACCURACY.md for numbers.
- Literature references are lab studies of small groups (often 6–20 players), sometimes with different
  definitions (stated next to each number in the app).

## Licences of third-party parts

RTMW3D / RTMPose / YOLOX via rtmlib (Apache-2.0, OpenMMLab weights). MotionBERT model code vendored in
`src/motion3d/third_party/motionbert` (Apache-2.0, see its LICENSE); weights from the authors' Hugging Face repo.
