# 3D pose under occlusion, foot stability and scale: research (2027-01-02)

Our setup: a static phone on a tripod, side-on, 60–120 fps, one player, and a table we have already calibrated.
Our pipeline: RTMW3D (2D) → MotionBERT lifter → our torch skeleton fit → kinematics. 
The problems: jitter when joints are occluded, feet that slide or jitter, and absolute scale about 14% off.

Confidence tags: **[v]** I checked this on the repo, API or arXiv page today. **[m]** This comes from memory or the papers and should be checked before relying on it.

## Key observation
Our two biggest advantages are that the camera is static and the table has known geometry: 2.74 × 1.525 m, with the top 0.76 m above the floor. The generic world-grounded HMR models spend most of their compute estimating what we already know: camera motion, the gravity direction and the ground plane. So the cheapest large gain comes from putting these priors into our own fit. An external model is worth adding only as a **prior for occluded joints** and as a **foot-contact signal**.

## Ranked recommendation

### 1. GVHMR in static-camera mode, used as a teacher/prior (best overall)
- Repo: https://github.com/zju3dv/GVHMR. Checkpoint `gvhmr_siga24_release.ckpt`. The `-s` flag skips visual odometry for a static camera **[v]**.
- Why it fits: it is a temporal transformer that works in gravity-view coordinates. It predicts **stationary probabilities for hands and feet**, then runs an IK post-process against foot sliding **[v]**. That is exactly our foot problem. Because the model is temporal, it infills occluded limbs from learned motion and does not jitter there.
- Licence: code and weights are non-commercial, **except** for commercial projects whose main purpose is health, fitness or **sports training**. Those need a free registration before work begins **[v]**. So we should register. SMPL/SMPL-X body files are still needed, and their licence is non-commercial, with a commercial licence available through Meshcapade **[m]**.
- Speed: the full pipeline took about 0.205 s/frame on a 4090, with ViTPose 67 ms, YOLO 41 ms, ViT features 59 ms and DPVO 37 ms; the GVHMR net itself takes about 1 ms **[v]** (Human3R paper, arXiv 2510.06219). With `-s` there is no DPVO, and we can reuse our own boxes. I estimate 2–4 fps on a 3070 Laptop, which is acceptable for offline analysis. Weights are about 3–5 GB in total, mostly ViTPose-H and the HMR2 ViT-H **[m]**. Fp16 should fit in 8 GB.
- Windows: no official support **[m]**. The usual pain points are pytorch3d, DPVO (skipped with `-s`) and the detectron-style dependencies. Plan one day to install it.
- How to use it: run it on the video, map the SMPL joints to our skeleton, and add it as a **low-weight prior term**. Weight it highly only where RTMW3D confidence is low. Use its static-foot probabilities as the contact signal.
- Expected gain: large on occluded far-side limbs and legs hidden by the table, and on foot sliding. The effort is medium, 2–3 days. The risks are SMPL licensing and its handling of fast arm motion at 120 fps (it was trained on about 30 fps data, so subsample its input).
- Alternative: **WHAM**, https://github.com/yohanshin/WHAM. The code is MIT **[v]**, it has an explicit foot-contact head plus a trajectory refiner **[v]**, and `--estimate_local_only` skips SLAM **[v]**. It still needs SMPL **[v]**. It is slightly older and less accurate than GVHMR, but has a friendlier code licence.

### 2. NLF-S (Neural Localizer Fields), as a per-frame occlusion-robust 3D source
- Repo: https://github.com/isarandi/nlf. Code is MIT, but **the weights are for non-commercial research use only** **[v]**.
- Weights: `nlf_s_multi_0.2.2.torchscript` is 298 MB and `nlf_l_multi_0.3.2.torchscript` is 493 MB **[v]**. They are self-contained TorchScript files, so they are easy to run on Windows with the torch we already have.
- Why it fits: it is a state-of-the-art single-image method, trained on a very large mix of datasets. It predicts metric 3D for SMPL joints and arbitrary points, with uncertainty. For occluded joints this is much better than lifting from an occluded 2D keypoint. Its metric depth also helps with the 14% scale error.
- The catch: it works frame by frame, so it jitters. Feed it into our fit (which is already temporal) as another data term, weighted by its uncertainty.
- Expected gain: medium to large on occluded joints and scale. The effort is low, about 1 day. The risk is the non-commercial licence.

### 3. SAM 3D Body (Meta, MHR body model), the commercially friendliest strong model
- Repo: https://github.com/facebookresearch/sam-3d-body. It uses the SAM License, a royalty-free grant with no non-commercial clause **[v]**, but have a lawyer check it. The MHR body model avoids the SMPL licence; MHR itself is Apache-2.0 **[m]**.
- Backbones: ViT-H has about 631M parameters and DINOv3-H+ about 840M **[v]**. The original model takes seconds per image **[v]**. Fast SAM 3D Body (arXiv 2603.15603) reports up to a 10.9× speed-up **[v]**, but I did not find a code URL. SAM-Body4D (arXiv 2512.08406) adds a training-free video mode with Kalman smoothing in MHR space **[v]**.
- Why it fits: it is the most robust to occlusion in single images, and it can take our 2D keypoints or masks as prompts.
- Risks: it is heavy for 8 GB (fp16 ViT-H is borderline), slow at 0.3–1 fps on our GPU **[m]**, and single-image only.
- Worth watching: **FAB** (arXiv 2611.25801), a ViT-L student distilled from SAM 3D Body. It runs in real time on a 4070 Ti SUPER and predicts **foot, hand and knee contacts** **[v]**. I found no code URL yet.

### Considered and ranked lower
- **TRAM** (yufu-wang/tram) and **PromptHMR-Vid** (yufu-wang/PromptHMR, which has a `--static_camera` flag and needs SMPL-X **[v]**): both are strong on moving cameras, which gives us no benefit.
- **RoHM** (diffusion infill for occlusion), **HuMoR** and **PhysPT**: they are slow and tied to SMPL(-X), and research-grade. We can reproduce their benefit more cheaply with the fit changes below.
- **DuoMo** (2603.03265) and **HTD-Refine** (2605.26879, zju3dv): newer generative and dynamics-based refiners that look promising, but I found no code.
- **CameraHMR**, **TokenHMR**, **Multi-HMR**, **4DHumans/HMR2**: single-image and SMPL-based, superseded by the options above.

## Do-it-ourselves fallback (commercial-safe, about 2–3 days, no new weights)
1. **Metric scale and floor from the table.** From our table calibration: ground plane = table plane minus 0.76 m, gravity = the table normal, metric scale from the table size. Add a floor loss `relu(floor - z_foot)` and clamp the camera height. This should remove most of the 14% scale error.
2. **Confidence gating in the fit.** Per joint and frame, set the weight to `w = sigmoid((conf - 0.4)/0.08)`. Also set w = 0 when the 2D point falls inside the image mask of the table or net, or inside the torso box while the joint is on the far side. Where w is small, raise that joint's smoothness weight (we penalise acceleration and, preferably, jerk) and its lifter weight. Feed the same gated confidence into MotionBERT, which takes a confidence channel, rather than a hallucinated 2D point. Bridge gaps up to about 150 ms with a cubic spline over the fitted trajectory, not the 2D one.
3. **Fixed bone lengths per clip.** Estimate bone lengths once from high-confidence frames (median), then treat them as hard constraints or give them a very high weight.
4. **Foot contact and locking.**
   - Contact = the heel or toe is within 3 cm of the floor **and** its speed is below 0.15 m/s for at least 3 frames, with hysteresis (exit above 0.3 m/s).
   - Smooth the contact label with a median filter over 5 frames.
   - During a contact segment, add `λ·‖p_t − p̄_segment‖²` plus `z = floor` to the fit. This is a soft lock; use λ ≈ 100 × the data weight.
   - Then run a two-bone analytic IK on the hip–knee–ankle chain to reach the locked point exactly, and blend over 3–5 frames at the segment edges.
   - Table tennis has constant small steps and pivots. Lock the **toe** and let the heel rotate, because players pivot on the ball of the foot.
5. **One-Euro or Kalman filtering only as a final display pass**, never before the fit.

Expected result: most of the visible foot jitter and occlusion jitter goes away. The far arm stays uncertain, and GVHMR or NLF is the upgrade path for that.
