# E: hidden far arm with NLF-S (round 6, targets in eval/ROUND6.md)

## What was built
- `src/motion3d/nlf.py`: runs NLF-S (`models/nlf/nlf_s_multi_0.2.2.torchscript`, the official TorchScript release.
  Its weights are licensed for non-commercial use only. The folder is git-ignored; `M3D_NLF_MODEL` overrides the path.)
  - Queries the 24 SMPL joints only, inside the subject box from pose.npz (the NLF detector is not used), with our camera intrinsics.
  - Runs on every 3rd frame of a half-resolution ffmpeg decode. The decode runs in a thread, batches are 24 frames.
  - The cache is `nlf.npz` in the job folder. The pipeline hook is `nlf.for_fit()`: off unless `M3D_NLF=1`, and it never fails the analysis.
  - Needs `torchvision==0.21.0+cu124` and `pillow`, which I installed into the venv. They are **not in pyproject/uv.lock yet**.
  - TorchScript profiling is turned off (`torch.jit.optimized_execution(False)`). With it on, every new batch shape cost about 35 s of re-optimisation.
- `fit.py`, new `fit(nlf_data=...)`: **pseudo-2D for unsure arm joints**.
  - Applies to the elbows and wrists. Where the detector score is below 0.5, the 2D keypoint is blended towards NLF's projected joint.
  - The blended score is up to NLF confidence (`0.05² / (0.05² + unc²)`). It fades out as the detector score reaches 0.5, so confident 2D is never touched.
  - The filled 2D feeds MotionBERT and the reprojection term.
  - The Fit3D kp2d/score, the foot contacts and the reported reprojection all keep the detector's values.
  - Options: `nlf_joints="limbs"` also fills knees and ankles. `w_nlf>0` adds an NLF bone-direction loss.
- `eval/arm/mask_test.py`: the E1 masked-joint test.
  - Masks the visible arm's elbow, wrist and all hand keypoints (score set to 0) in blocks of 10-30 frames, about 20 % of the frames, seed 0.
  - The error is for elbow, wrist and hand index/mid/pinky in the masked frames. It is measured pelvis-relative against the unmasked fit of today's method.
  - Results are in `results.jsonl`.
- `eval/arm/nlf_probe.py`: runs NLF on a job and compares its 2D projection with RTMW. `eval/arm/refit_capped.py`: refit.py with the ball process pool capped at 2 workers.

## Results
| target | demo6730 | Fan cropped (…232722-82f30c) | pass? |
|---|---|---|---|
| E1 masked-joint 3D error, today → NLF | 80.2 → 52.3 mm (**-34.8 %**) | 76.6 → 51.5 mm (**-32.8 %**) | pass (≥ 20 %) |
| E1 per joint today/NLF (mm) | elbow 63.8/35.2, wrist 79.9/44.6, hand ≈ 86/60 | elbow 59.6/24.7, wrist 74.3/45.1, hand ≈ 83/63 | |
| E2 reprojection, same-code baseline → NLF | 6.36 → 6.37 px | 7.59 → 7.58 px | pass (≤ +0.5) |
| E2 occluded-joint jitter (jit_all_occ) | 17.5 → 17.5 mm | 26.0 → 24.8 mm | pass against the same-code baseline (see note) |
| E2 median peak hand speed | 10.67 → 10.67 m/s, 26 strokes | 13.53 → 13.53 m/s, 25 strokes | pass (within 3 %) |
| E3 added runtime on demo6730 | 12.9 / 14.0 / 14.8 s over 3 cold runs (model load ~4 s + 856 frames); cached: 0.02 s | | pass, with little margin |

Notes:
- **E2 jitter baseline.** With today's code and no NLF, the baselines are 17.5 mm (demo) and 26.0 mm (Fan), measured by the same refit.py. The ROUND6 figures (16.9 / 17.5 mm) are older and no longer reproduce. Against those old absolute figures, both videos fail even without NLF. NLF adds no jitter on either video.
- **The unmasked fit barely moves.** The arm joints shift by 0.3 mm (demo) and 0.5 mm (Fan) on average. The arm is visible almost all the time there; only 2 % of demo arm frames are occluded.
- **Timing was measured with the GPU otherwise idle.** When other jobs share the GPU the same step took 15-23 s.

## Tried and rejected
- **Bone-direction loss** (`w_nlf=1`, all limbs): the E1 error got worse, 80.2 → 101.6 mm. NLF's 3D bone directions disagree with our MotionBERT-based depth: 16.6° median error for the upper arm versus 9.4° for today's interpolation. Its 2D is good, though: 7-8 px off RTMW on confident frames, versus 13-16 px for today's method in the masked frames. So only the 2D is used.
- **Also filling knees and ankles (`limbs`)**: E1 was the same, but demo feet occluded jitter went 17.2 → 22.2 mm (all occluded joints 17.5 → 20.1). Dropped; arms only is the default.

## Caveat of the test
The masking hides only the 2D keypoints; NLF still sees the arm in the image. This matches a detector losing the joint on a visible arm (blur, low score). When the arm is really behind the body, NLF guesses from the body too, and it will be less accurate than these numbers show.

## Default
NLF stays **off** by default (`nlf.DEFAULT_ON = False`; turn it on with `M3D_NLF=1`, or flip the constant). Reasons:
- The model is a non-commercial download that is not in the repo.
- The ~13-15 s it adds competes with the C1 60 s pipeline target.
- On the two unmasked test videos the gain is small (Fan occluded jitter -1.2 mm).

Turn it on for footage where the far arm is often hidden.

Reproduce:
```
python eval/arm/nlf_probe.py data/jobs/<job>          # -> work/exp/arm/<job>/nlf.npz
python eval/arm/mask_test.py data/jobs/<job> work/exp/arm/<job>/nlf.npz '{}' nlf_arms
python eval/arm/refit_capped.py <name> '{"nlf_data": "work/exp/arm/<job>/nlf.npz"}' data/jobs/<job>
```
