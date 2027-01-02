# Audio events (eval/audio)

Module: `src/motion3d/audio.py` (numpy + scipy; ffmpeg decodes). Tests: `tests/test_audio.py` (10 pass).
It is not wired into `pipeline.py` yet.

## Which clips have audio

| clip | audio? |
|---|---|
| `data/jobs/*/video.mp4` (all normalised copies), `source.mp4` of 82f30c / 04d3e7 | **no**. The normaliser drops audio |
| `videos/IMG_67xx.MOV` (originals of demo6730 = IMG_6730, eval/work/6731 = IMG_6731) | yes, AAC 48 kHz stereo |
| `data/pros/yt/WsbezFVXePs.mp4` (Fan multiball) | yes, but it does not match the picture (see below) |
| OpenTTGames test_2/3/7 (04d3e7 = 120 fps match) | **no audio**, so rally splitting could not be tested there |

Frame → time: the originals are about 60.00 fps with a few long frames. Their average rate is 59.78 fps, the rate in
`result.json`. `common.f2t` uses the real packet timestamps (`out/<clip>_pts.npy`). A linear
`frame / fps_avg` mapping is within 2 ms of them.

## Method

1. **Onsets.** Band-pass 2–8 kHz, then a 1 ms RMS envelope on a 0.5 ms hop. The level is measured in dB above a
   running ±1 s median, which absorbs hall noise, voices and far tables. Peaks ≥ 8 dB, at least 60 ms apart. Sub-ms
   refinement: the first crossing of 30 % of the peak on the Hilbert envelope (±4 ms).
2. **Features** are computed on the signal high-passed at 500 Hz: spectral centroid (3 ms), -12 dB decay time,
   <2 kHz energy ratio, and peak amplitude. `loud_db` = peak relative to the clip's loud-click level (median of the top 10 %).
3. **Kind** (measured, see below): `hit` if loud_db ≥ −10 dB and decay ≤ 8 ms. Otherwise `bounce` if centroid
   ≥ 2.5 kHz, else `other`. A decay above 8 ms is always `other`.
4. **contact_times.** For each stroke window (peak ± 150 ms), score each onset as
   amplitude × kind weight × Gaussian prior at peak − 20 ms (σ 25 ms). The best onset is returned only if its
   confidence is ≥ 0.25.
5. **av_offset.** Grid search (1 ms steps, ±250 ms) for the offset that matches the most events within 12 ms, then
   refine with the median residual. Confidence = matched fraction × separation from the second-best offset ×
   residual tightness.
6. **rallies.** Group the near-field `hit` clicks with gaps < 1.8 s. Clicks < 0.35 s apart count as one exchange.
   Keep groups with ≥ 3 exchanges and pad them 0.5 s. Optional pose gate: keep a click only if the playing-hand speed
   peaks above 35 % of its 95th percentile within ±0.5 s.

## Results

Reproduce (from `eval/audio`, PATH must contain `C:\ffmpeg\bin`): `..\..\.venv\Scripts\python.exe contacts.py`,
`offset.py`, `classify_eval.py`, `rallies_eval.py`, `rally_scan.py`, `fan.py`.

### Contact timing vs the hand labels (`eval/ball/labels.json`, 16 strokes)

| | 6730 (11 labels) | 6731 (5 labels) |
|---|---|---|
| labels with an audio contact | **11 / 11** | **5 / 5** |
| raw audio onset − label | +8.7 ± 5.4 ms | +5.3 ± 3.9 ms |
| audio contact − label, offset from `av_offset` vs ball-fit contacts (no labels used) | **MAE 4.6 ms**, bias +0.1, SD 5.4, max 10.2 | **MAE 3.3 ms**, bias +0.9, SD 3.9, max 7.3 |
| same, offset from `av_offset` vs peak − 25 ms | MAE 6.7, bias +6.7 | MAE 4.8, bias −3.9 |
| baseline: peak hand speed − 25 ms | MAE 6.4 ms, SD 7.7, max 18.3 | MAE 4.7 ms, SD 5.4, max 10.0 |

- The raw offset (+5 to +9 ms, audio late) fits sound travelling 2–3 m to the phone (about 2.9 ms per metre) plus
  phone A/V latency. It is constant within a clip, and `av_offset` recovers it to within 1.5 ms when it has
  independent visual contacts (ball fits, conf ≥ 0.5, confidence 0.44–0.59).
- The residual SD (4–5 ms) is as small as the labels can show. The visual labels are frame-judged, and the
  visual check in `eval/ball` had an SD of about 7 ms. So audio is at least as precise as a careful human reading the
  frames, and it gives one sub-ms number per stroke rather than a constant.
- The baseline's worst case is 18 ms, against 10 ms for audio. The gain is in the outliers, not the mean.

### Contact vs peak hand speed (all strokes)

| clip | strokes | audio contact found | audio − peak (video clock, after offset) |
|---|---|---|---|
| 6730 | 25 | 23 | mean −28 ms (raw −19.4 ± 9.1 ms, offset +8.6) |
| 6731 | 52 | 46 | mean −22 ms (raw −17.9 ± 9.9 ms, offset +4.4) |

In 6730 both strokes with no audio contact have no ball: s0 (frame 190) is a warm-up swing and frame 757 is a
hand movement with no ball (the visual check in `eval/ball`). Both rejections are correct. The 6 misses in 6731
include s13 (a miss, the ball passes the racket) and s35 (the ball drops off the racket). The other four were not
checked by eye. The stroke-to-stroke spread of contact − peak (SD 9–10 ms) is real variation. The constant
"peak − 25 ms" ignores it.

### Hit vs bounce: what is separable

Weak labels: hit = the loudest onset in [peak − 60, peak + 10] ms. Bounce candidates = onsets 40–200 ms after or
80–500 ms before a hit.

| feature | AUC hit vs bounce, 6730 | 6731 |
|---|---|---|
| loudness (strength / loud_db) | **0.94** | **0.97** |
| centroid (hits are lower) | 0.80 | 0.66 |
| <2 kHz ratio | 0.77 | 0.65 |
| decay (hits are shorter) | 0.74 | 0.71 |

- **Loudness separates well.** The filmed player's racket hit is the impact nearest the microphone, about 13 dB above
  the bounces. So `hit` really means "near-field impact". An opponent hitting far from the camera reads as `bounce` or
  `other`.
- **Spectrum alone is weak.** Hits are duller (centroid ~1.8–2.5 kHz against ~3–4 kHz), but that gives only AUC
  0.65–0.8. It is not used for the hit decision. A soft or off-centre hit is quieter and lands in `other`;
  `contact_times` still finds it through the timing prior. For 6730, frame 538.8 (10 dB) and 1356 (14 dB) were both
  found this way.
- Classifier on the weak labels: hits → `hit` 67/69. Bounce candidates → `bounce` 129/206, `hit` 30/206. Some of
  those 30 are probably the player's own-side bounces or an opponent hit close to the camera; the weak labels cannot
  tell.

### Rallies

Reference = the pose strokes minus the no-ball swing (6730 frame 757), grouped with gaps < 2.5 s and padded 0.5 s.
Dead time was checked visually on 1–2 fps contact sheets.

| clip | audio only | audio + hand-speed gate |
|---|---|---|
| 6730 (ref [7.3–11.9] [13.9–37.9]) | 2 rallies, IoU 0.88. The first starts 3.4 s early (clicks while walking in) | 2 rallies, **IoU 0.97**, boundaries within 0.42 s |
| 6731 (ref [3.6–62.8] [65.4–71.2]) | 3 rallies, IoU 0.94. One false rally at 72.7–76.9 s (checked: the ball bouncing on the racket, then walking off) | 2 rallies, **IoU 1.00**, boundaries within 0.07 s |

Without pose, `rally_scan.py` on the 9 raw clips gives 71–90 % of time in play. On IMG_6724 (checked visually: play
from about 33 s to 100 s) audio alone finds the play well but adds false rallies while the player walks to the camera
and while the off-screen partner bounces balls (0.7–3.5 s and 18.7–26.3 s; start at 27.3 s instead of ~33 s). Time
IoU is about 0.7 by eye. **Use the pose gate in the pipeline.** Audio alone is a good proposal, not a decision.

### Fan Zhendong clip (82f30c / WsbezFVXePs.mp4): audio not usable

Strokes come every 2.3 s, but the loud clicks come every ~1.1 s and show no alignment with the strokes
(`av_offset` confidence 0.07, 8 of 24 matched). The video is probably slowed down, or its audio track is from a
different take. Only 10 of 24 strokes get a contact, with no consistent lag. The low confidence correctly marks the
file as unusable. **Gate on `av_offset(...)["confidence"] ≥ 0.3`** before trusting audio contacts on clips
downloaded from the internet.

## What does not work / open

- No audio in any normalised job video. The pipeline must read audio from the upload (`source.*` / original) before
  normalising, or the normaliser must keep the audio track.
- Hit vs bounce by spectrum alone is not reliable (AUC ≤ 0.8). A bounce is recognised by loudness and, better, by
  alignment with the visual ball track (a kink in the ball's arc).
- Multi-table halls: far clicks are rejected by the relative-loudness rule, but a neighbouring table close to the
  phone would look near-field. Gate with pose (done) or with the ball position.
- Only 16 labelled contacts. The evaluation of rally boundaries relies on pose strokes plus contact sheets; no
  hand-labelled rally list exists.
- `av_offset` needs visual events that do not depend on audio (ball-fit contacts or visual bounces). Using
  peak − 25 ms as the reference folds the peak-lag assumption into the offset: MAE 6.7 / 4.8 ms, no better than the
  baseline. Without independent visual events, use offset = camera distance / 343 m/s (about 6–9 ms here).

## Files

| file | what |
|---|---|
| `common.py` | clip paths, frame pts → seconds, labels, stroke peaks |
| `contacts.py` | audio contact vs labels and vs peak → `out/contacts_<clip>.json` |
| `offset.py` | `av_offset` with ball-fit or peak references, then contact error vs labels |
| `features.py`, `classify_eval.py` | feature distributions, AUCs, classifier check |
| `rallies_eval.py` | rally IoU and boundary error against the stroke reference, with and without the pose gate |
| `rally_scan.py` | audio-only rally lists for the raw phone clips → `out/rallies_<name>.json` |
| `fan.py` | the Fan clip check |
| `explore.py` | prints onsets near labels and peaks |
