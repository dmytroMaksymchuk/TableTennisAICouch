# motion3d UI redesign: "Show it on the body"

## Diagnosis (work/shots/v3, pro)
- A wall of text before any motion; video and 3D sit below the fold; advice appears twice.
- Thin stick figure, no shadow, mass or table: depth is unreadable.
- Colour means left/right, so it cannot mean good/bad.
- `stage.follow()` moves camera and target with the pelvis each frame, so pelvis noise shakes the whole scene and adds to the apparent jitter.

## Research takeaways
TrackMan colours a value by user-set ideal ranges. SwingVision trims dead time and uses placement maps. OnForm offers side-by-side and overlay; golf apps sync overlays at impact. Sportsbox builds a 3D avatar from one video with switchable views.
Sources: apps.apple.com/app/id1192720039, /id989461317, /id1490334045, /id1578921026.
Takeaway: **one verdict, one picture, one cue.**

## Screens (2 + drawer)

### 1. Report (`#/jobs/:id`)
```
< videos   Forehand drill                    o Fair   [Data]
+------------------------------+----------------------------+
| YOUR FOCUS                   | [looping 3D, best angle]   |
| TURN SHOULDERS FIRST         |  you solid, pro ghost      |
| hips > SHOULDERS > arm       |  trunk glowing amber       |
| 22/23  ●●●●●●●●○●            |  [Watch]                   |
+------------------------------+----------------------------+
 NEXT                          GOOD
 [legs] Weight forward  21%    ✓ elbow ✓ finish ✓ free arm
 ──●───|▓▓▓|──
 SPEED 12.7 m/s  ──●──|pro|    23 strokes ▂▅▆▇▇▆▇
```
Max ~40 words visible. Why, drill, sources and ± sit behind an `i` sheet.

### 2. Replay (`#/jobs/:id/replay?s=7&tip=rotation`)
```
+----------------------------------------------+------------+
|                                              | video PiP  |
|            3D STAGE (70vh)                   +------------+
|   table · ball · racket · you · ghost        | ⟳ ───●─|▓| |
|                  [Side][Front][Top][Free]    | ∠ ──|▓●|── |
| [Ghost: Fan ▾] [Trails] [Split]              | ⚖ ─●─|▓|── |
+----------------------------------------------+------------+
 ready ───── back ───── ●CONTACT ───── finish     0.25x  ▶
 ‹  ● ● ◐ ● ○ ● ◉ ● ● ● ●  ›        (stroke rail)
```
Right rail: 3 gauges for the active tip at the current stroke.
Mobile: stage 60vh, gauges as horizontal chips, video toggles as PiP.

**Data drawer:** existing Charts, StrokeTable, reference table, quality, make-reference. Replaces the Coach and All data tabs.

## Showing tips without paragraphs
`tipVisuals.ts`, keyed by `CoachItem.area`:

| area | 3D overlay | phase jumped to |
|---|---|---|
| rotation | hip and shoulder bars with arcs; 3-dot firing order | forward swing |
| legs | knee arc with target wedge | backswing end |
| balance | floor dot (centre of mass) between feet, arrow to goal | finish |
| arm | elbow arc + wedge | contact |
| contact | target box ahead of hip; dots for all contacts | contact |
| follow_through | hand path + target path | finish |
| free_arm, recovery | highlight limb / ready-pose ghost | finish |
| consistency | all hand paths, best bold | contact |

**Gauge (one SVG component):** track, target band, your dot, error whisker, value. Inside: teal. Outside: amber. Error crosses the edge: grey, hollow. Use `target_lo/hi`, handling one-sided ranges. Honour `coach.blocked` and poor quality: show "Re-film" with a camera-position drawing, no verdicts.

## 3D viewer (`stage3d.ts`)
- **Body:** tapered capsules (thigh .075→.05 m, upper arm .045→.035), extruded torso and pelvis, head sphere, wedge shoes heel→toes. Drop face and finger joints. `MeshStandardMaterial`, off-white `#D9DEE4`; playing arm slightly brighter. Only the tip's segment is tinted. L/R colours become a debug toggle.
- **Depth:** soft shadow map onto a `ShadowMaterial` floor, faint 0.5 m rings, light fog.
- **Feet:** contact disc when ankle/toe is near floor and slow. This only displays contact; jitter still needs pipeline foot-locking.
- **Camera:** fixed per stroke (median pelvis), eased between strokes. Default behind the playing side, slightly high.
- **Table:** 2.74 × 1.525 × 0.76 m, net .1525. Needs new `result.scene.table {center, yaw, source}`. World +z is chest direction, not table direction, so never infer placement from it. Without an estimate, hide; if approximate, draw dashed. `eval/table` also found a ~0.80 depth-scale mismatch: fix before claiming player-table distances.
- **Racket:** blade + handle, only where tracked; needs exported head positions (`racket.head3d[]`). **Ball:** contact flash first; path only once `ball3d[]` exists. Never animate invented flight. Spin and incoming speed: leave out until measured.
- **Ghost:** translucent cyan wire-capsules. Scale by height; align pelvis x/z and hip-line yaw at contact; time-warp ready, backswing, contact, finish. Mirror for handedness.
- **Trails:** fading ribbon for hand/racket, last 0.4 s, brightness = speed.
- **Split:** synced you | pro, shared camera and phase clock.

## Interaction
- Rail dot = stroke; teal/amber = active metric verdict; ring = best. Swipe or `[ ]`.
- Drag the phase bar to scrub; tap labels to snap. Loop is default.
- Tapping a gauge or body segment selects that tip and camera preset.
- "Best vs this" ghosts your own best stroke (default if no pro motion).

## Style
`#0E1116` background, `#171C23` panels, `#E8ECF1` text, `#2DD4BF` good, `#FFB020` fix, `#5EC8FF` ghost. Barlow Condensed for numbers and titles, Barlow for labels, self-hosted. One motion moment: camera eases to the tip while the arc draws.

## Build order
1. Fixed camera, capsules, shadows (biggest visible win).
2. Report + Gauge; remove SummaryHero tiles, insight cards, StrokeStrip from the default view.
3. Replay: phase bar, rail, overlays, ghost (reuse ComparePanel alignment).
4. Pipeline fields: table, racket, ball.

Later, match analysis (rally trimming, placement map) becomes a third screen.
