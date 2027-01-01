# Scale bias: why the fit places the player too far away

Known subject height is 1.75 m. The reference depth comes from the planted feet on the table-calibrated floor.
It is set by the camera height from the table and the up vector from the room's vertical lines (eval/table).
That floor geometry measures the player's standing height as 1.73 m (IMG_6730) and 1.67 m (IMG_6731). So the
reference itself is within about 1–5 % of the true height.

`run.py` refits both clips at 1.75 m with the default focal length. `depth_ratio` is floor depth divided by fitted
depth for planted feet: 1.0 is right, and below 1 means the fit places the player too far.

| variant | 6730 ratio | 6731 ratio | reproj px | shoulder dy / ankle dy (fit − keypoint, px) |
|---|---|---|---|---|
| base (w_depth 3, Winter fractions) | 0.824 | 0.826 | 6.5 / 6.2 | +16…+29 / −9…−27 |
| no depth term | 0.854 | 0.864 | 1.35 / 1.40 | +3…+11 / −1 |
| keypoint fractions (thigh .233, shank .219, torso .298; chain .750) | 0.856 | 0.855 | 6.6 / 6.4 | unchanged |
| keypoint fractions + no depth | 0.886 | 0.896 | 1.28 / 1.32 | +3…+11 / −1 |

Findings:
- The height you enter matters little: 1.80 → 1.75 m changes the distance by only 3 %.
- **The depth term fights the 2D.** With the MotionBERT depth at weight 3, the projected skeleton is shorter
  than the keypoints: shoulders sit about 20–29 px low and ankles about 10–27 px high. The optimiser
  compensates by pushing the body back. Without the depth term the reprojection error drops from 6.5 to 1.35 px.
- **Anthropometric fractions do not match RTMW keypoints.** The keypoint torso (mid-hip to mid-shoulder) is
  about 0.30 H, against 0.288 in the Winter tables. The keypoint thigh and shank are about 0.23 and 0.22 H,
  against about 0.245 each. Using keypoint-measured fractions gains a further 3–4 %.
- Both fixes together leave the fit about 10 % too far. Part of that (1–5 %) is the reference's own error.
  The remainder is probably bone foreshortening in depth and the wide keypoint hip width (0.27 m against a
  0.20 m prior).

Next step: soften the depth term (together with the smoothing work), then adopt keypoint-convention segment
fractions. Measure again with this script.

## Update: after the jitter fix (child-joint depth smoothing), `out_log_v2.txt`

| variant | 6730 ratio | 6731 ratio | reproj px |
|---|---|---|---|
| base (smoothed) | 0.828 | 0.830 | 5.5 / 5.3 |
| keypoint fractions (adopted as default) | 0.854 | 0.857 | 5.6 / 5.4 |
| keypoint fractions + w_depth 1 | 0.856 | 0.857 | 4.8 / 4.8 |

Adopted: the keypoint-convention fractions in `skeleton.py`, which move the fit 3 % closer. The remaining
~14 % is still open. The fitted torso is tilted about 15° and the shanks about 23° towards the camera, following the
MotionBERT depth. The projected shoulders stay about 29 px below the keypoints at any non-zero depth weight. Dropping
the depth term fixes the distance but brings back jitter and raises peak hand speed by about 5 %. Until this is
solved, distances and speeds may read about 10–15 % high on clips like these. A tape-measured floor mark, or a second
camera angle, would settle it.
