# How the pasture demo was made

This documents how the blog demo of session `2026-04-02_16-47-02` (sheep
pasture, 12–25 s) was produced. It shows each bleat's sound source on the
video, two zoomed crops that follow the two calling sheep, and the spectrogram.

There are two outputs, built from the same pipeline.

**Interactive player (for the blog).** The camera clip plays in a native
`<video>` element, and the overlays are drawn live on canvases from exported
data. It stays sharp at any size, you can scrub it from the spectrogram, and
it can switch between the 4–6 kHz band and the harmonic selection.

```
conda run -n nature_sense python make_demo_player.py results/2026-04-02_16-47-02 \
    --start 12 --end 25          # -> results/blog_demo/player/{index.html, clip.mp4}
```

`index.html` is self-contained (the data and spectrogram are inlined), so it
works opened from disk or uploaded next to `clip.mp4`.

**Composited MP4 (fallback for places without JavaScript).**

```
conda run -n nature_sense python make_demo_video.py results/2026-04-02_16-47-02 \
    --start 12 --end 25 --output results/blog_demo/demo_12-25s.mp4
```

It also writes `demo_12-25s_calls.json`, every 10 Hz beamforming peak. Pass
`--harmonics` to beamform the harmonic selection instead of the band; that
also writes `<output>_harmonics.png`.

## 1. Recording

- **Mic array:** miniDSP UMA-16, a 4×4 grid of MEMS mics at 42 mm pitch
  (12.6 cm aperture), recorded at 44.1 kHz on a Raspberry Pi 5 (`record.py`).
  The geometry is acoular's `minidsp_uma-16_mirrored.xml`.
- **Camera:** 1920×1080, mounted with the array.
- `stitch.py` re-times the video to 30 fps and muxes it with a mono mix into
  `output.mp4`. Audio time *t* is taken to be video time *t*: frame 0 is
  assumed to coincide with audio sample 0 (see Limitations).

## 2. Camera intrinsics

`calibrate_april_tag.py` collects AprilTag-board detections over an
18-stage pose grid and fits a pinhole + 5-parameter distortion model
(OpenCV). Each run goes to `results/camera_calibration/<timestamp>/`;
`calibration_metrics.py --overwrite-yaml` promotes a good run to the active
`calibration.yaml`.

Active calibration (2026-04-18): fx ≈ 1023 px, fy ≈ 1021 px,
principal point (971, 501), **0.65 px RMS reprojection error**. That is an
86° × 56° field of view.

## 3. Mic↔camera extrinsic

The beamformer works in the mic array's frame and the video in the camera's,
so we need the rigid transform between them.

- **Rig:** a Pico W drives two speakers on the edges of an AprilTag board.
  They alternate 100 ms log chirps (200–8000 Hz and 500–10000 Hz) about every
  3 s while the board is waved in front of the camera.
- `calibrate_extrinsic.py`:
  1. detects chirps with a matched filter;
  2. measures time differences of arrival (TDOA) between mic pairs with
     GCC-PHAT;
  3. gets the board pose in the camera frame for each chirp from the
     AprilTags;
  4. solves jointly, by Huber-robust least squares, for the 6-DoF
     `mic_origin_T_camera_origin` and both speakers' positions on the board.
     It starts from four roll angles, because the array is mounted rolled
     about 180° about the optical axis and an identity start converges to
     garbage.

Active result (`extrinsic_calibration.yaml`, 2026-05-26): 43 chirps,
**11.6 µs RMS TDOA residual** (≈ 4 mm of path length). The translation is
5.5 cm and the rotation is a 180° roll within about 1°. Check:
`--visualize` writes a triage page of chirp frames with SRP-PHAT maps
projected through this calibration. The median angle between the map's
peak and the fitted speaker is **0.5°**.

## 4. Projecting beamforming into the image (`image_beamforming.py`)

Instead of beamforming onto a plane and stretching it over the video, we
beamform at the pixels themselves:

1. Take a grid of pixel centers (every 20 px for the demo).
2. Undistort each pixel with the intrinsics to get its viewing ray.
3. Place a point on the ray at the focus distance (10 m for the demo).
4. Transform the points into the mic frame with the extrinsic.
5. Steer the array at those points.

Because the mics sit 5.5 cm from the camera, the focus distance barely
matters beyond a few metres: moving it from 3 m to infinity shifts the map
by about 1°.

We use **SRP-PHAT**: the phase-transformed cross-spectral matrix, summed
over mic pairs and frequency bins. Each bin and pair votes with unit weight,
so loud low-frequency energy can't dominate, and sidelobes and grating lobes
average away across frequencies. Its peak value divided by its maximum
possible value (n(n−1) × bins) is the **agreement**: 1 means every mic pair
agrees at every bin.

## 5. Finding the bleats

### NatureLM-audio 2.0 (tried, not used)

We first tried Earth Species Project's
[NatureLM-audio 2.0](https://earthspecies.org/2026/11/30/introducing-naturelm-audio-2-0-retrained-for-large-scale-animal-communication-research/).
Its weights aren't released yet, so we uploaded a 12 s mono mix to the hosted
Hugging Face demo. It did not segment individual bleats. It returned two
whole windows: 0–10 s as a great black-backed gull (*Larus marinus*) call and
10–12 s as a ruddy shelduck (*Tadorna ferruginea*) call. The release post
says birds are currently the best-supported group.

### Manual annotation in the viewer

`viewer.py` (`/?session=2026-04-02_16-47-02`):

1. Drag a box on the spectrogram. SRP-PHAT runs right away and the map is
   drawn on the video, which shows which animal is calling.
2. Give the box a label per animal (`A`, `B`) and click **Add annotation**.
   Boxes are saved to `<session>/annotations.json`.

The 12–25 s clip has 10 calls: 7 from A and 3 from B. The boxes are loose,
typically 0.3–9 kHz.

## 6. Which time–frequency bins to beamform

Beamforming each annotation's whole box mixes in wind and the gaps between
harmonics, and the low frequencies blur the map. We tried two ways to narrow
it down. Both use only the frames inside each annotation.

### 6a. Fixed 4–6 kHz band (default)

Every STFT bin from 4 to 6 kHz inside the call's time span, clipped to the
annotation box. Comparison on the 10 calls (SRP-PHAT, 10 Hz, 0.2 s windows):

| | harmonic selection (6b) | fixed 4–6 kHz |
|---|---|---|
| median peak per call | — | same as 6b within one 20 px grid step, on all 10 calls |
| half-power area of the map | 7–18% of the frame (B's last call: 41%) | **6–7%** |
| peak jitter within a call | 0–30 px | 0–24 px |
| agreement | 0.72–0.92 | A: 0.77–0.95; B: 0.47–0.87 |

The band gives the same peaks with maps about twice as tight. The harmonic
selection keeps the 1–3 kHz harmonics because their SNR is high, but their
lobes are wide.

In 4–6 kHz the bleats are only 3.5–13 dB above the noise. SRP-PHAT gives each
bin and mic pair an equal vote, so the diffuse wind noise adds a flat floor
rather than pulling the peak. B has less energy up there, which lowers its
agreement but doesn't move its peak.

4–6 kHz is above the in-view grating-lobe limit of a 42 mm pitch (about
4.9 kHz), but summing over 2 kHz of bins averages the grating lobes away; none
show up in the maps.

### 6b. Harmonic selection (`harmonic_selection.py`, `--harmonics`)

A bleat is a harmonic stack, f0 and its integer multiples. A loose box also
holds wind, other sheep and the gaps between harmonics. Beamforming each
harmonic on its own (one A call, SRP-PHAT) showed which ones are worth
using:

| harmonic | frequency | SNR | half-peak area of the map |
|---|---|---|---|
| 3 | 1.0 kHz | 10 dB | 93% of the frame |
| 4 | 1.3 kHz | 23 dB | 59% |
| 8 | 2.6 kHz | 22 dB | 22% |
| 14 | 4.5 kHz | 19 dB | 8% |
| 20 | 6.5 kHz | 9 dB | 4% |

- Below about 1 kHz a harmonic's lobe covers most of the frame, so it adds
  no localisation.
- Above that, harmonics with good SNR all put the peak in the same place.
- Weak harmonics (under about 10 dB) send the peak to the wrong place.

The selection, per call:

1. **Spectrogram and noise floor.** 2048-sample STFT (46 ms, 21.5 Hz bins).
   The noise floor is the per-bin median power over frames outside every
   annotation, and SNR is measured against it.
2. **Call f0.** For each candidate f0 from 80 to 1200 Hz, the comb score is
   the mean SNR on k·f0 minus the mean SNR at the 1/3, 1/2 and 2/3 points
   between harmonics. Then:
   - take the lowest f0 scoring at least 70% of the best, because 2× and 3×
     multiples sit on a subset of the true harmonics and score almost as
     well;
   - then, if the odd harmonics of that f0 carry less than 30% of the even
     harmonics' SNR above baseline, it is really f0/2, so double it.
3. **f0 track.** Repeat per frame within 0.8–1.25× of the call f0, then
   apply a 5-frame median filter, so the harmonics follow pitch glides.
4. **Keep harmonics** whose median SNR along k·f0(t) is **≥ 10 dB** and
   which lie **between 1 and 8 kHz** (and inside the box).
5. **Mask.** Take the STFT bins within ±1 bin of k·f0(t) for the kept
   harmonics, and drop any bin below 6 dB SNR.

Lessons from tuning this on the clip:

- 1024-sample frames (43 Hz bins) were too coarse. B's harmonics are only
  about 190 Hz apart, and the Hann main lobe leaked into the between-harmonic
  probes, which made the true f0 look worse than its multiples.
- The between-harmonic probes must read raw bins, not the ±1-bin maximum
  used for the harmonics themselves.
- The octave-down test is sensitive to the noise floor. A ratio of 0.5
  flipped one call to 2·f0 when the noise span changed; 0.25–0.35 was stable.

The result is consistent per animal: **A's f0 ≈ 284–348 Hz, B's ≈
184–204 Hz**. That is an independent check that the labels are two different
sheep.

Per call, with harmonic selection (from a `--harmonics` run):

| call | sheep | f0 (track) | harmonics kept | band | 10 Hz samples | median agreement | median peak (px) |
|---|---|---|---|---|---|---|---|
| 12.50–13.62 s | A | 339 Hz (273–343) | 15 (3–17) | 1.0–5.7 kHz | 12 | 0.76 | (770, 330) |
| 13.97–14.69 s | B | 184 Hz (160–208) | 18 (6–39) | 1.1–7.0 kHz | 7 | 0.89 | (1210, 530) |
| 15.40–16.34 s | A | 320 Hz (266–324) | 13 (4–16) | 1.3–5.0 kHz | 9 | 0.87 | (830, 350) |
| 16.56–17.59 s | B | 204 Hz (184–204) | 24 (6–34) | 1.2–6.7 kHz | 10 | 0.72 | (1120, 510) |
| 17.69–18.42 s | A | 328 Hz (287–330) | 20 (4–24) | 1.3–7.7 kHz | 8 | 0.83 | (770, 310) |
| 19.37–19.94 s | A | 308 Hz (264–310) | 22 (4–25) | 1.2–7.7 kHz | 6 | 0.86 | (770, 350) |
| 20.48–21.24 s | A | 348 Hz (282–435) | 11 (4–15) | 1.4–5.1 kHz | 8 | 0.76 | (770, 370) |
| 21.77–22.40 s | A | 311 Hz (292–352) | 12 (10–21) | 3.1–6.5 kHz | 7 | 0.90 | (770, 410) |
| 22.40–23.26 s | B | 192 Hz (186–198) | 11 (6–16) | 1.1–3.1 kHz | 8 | 0.88 | (990, 470) |
| 23.58–24.12 s | A | 312 Hz (254–298) | 11 (4–16) | 1.1–4.5 kHz | 6 | 0.92 | (850, 430) |

The peaks cluster by animal without any tracking. A's seven calls land at x ≈ 770–850,
y ≈ 310–430 px (the distant sheep by the shed); B's three at x ≈ 990–1210,
y ≈ 470–530 px (by the red netting). Median agreement is 0.72–0.92.

![Harmonic selection per call](../results/blog_demo/demo_12-24s_harmonics.png)

*(The image path is in the git-ignored `results/` folder; copy it next to the post to publish.)*

## 7. Beamforming at 10 Hz

For every call, a sample is computed every 0.1 s (on a global 10 Hz grid):

- **Input:** the masked bins within ±0.1 s (a 0.2 s window, 50% overlap).
- **CSM:** each bin's cross-spectral matrix is averaged only over the frames
  where the mask is set.
- **Map:** SRP-PHAT on the calibrated 96×54 image grid.
- **Skip rule:** windows with fewer than 20 masked cells are skipped.

Video frames (30 fps) interpolate linearly between the two neighbouring
samples. Heatmaps fade in and out over 0.12 s at the call edges.

## 8. Tracking and crops

For each animal:

1. Collect its samples' peak pixels where agreement is ≥ 0.15.
2. Apply a 5-sample median filter.
3. Interpolate across the gaps between calls.
4. Apply Gaussian smoothing with σ = 0.6 s.

That track centers a 280-pixel-wide crop of the 1920×1080 frame. That's about
3.3× the scale of the wide view. Each crop panel shows the animal's peak
marker while it is calling. Corner brackets on the wide view show where each
crop is, heavier while that animal is calling.

## 9. Display

Both outputs use the same visual language:

- **Wide view:** per-animal tinted SRP-PHAT maps (alpha ∝ intensity³), the
  half-power (0.5) contour, a white-ringed peak marker, and corner brackets
  for each crop.
- **Zoomed crops:** one per animal, with its peak marker and a "Calling"
  badge.
- **Spectrogram:** 0–8 kHz SNR with the annotation boxes. It shows either the
  beamformed band (dashed lines) or the harmonic tracks, highlights the
  current call, dims what's still to come, and has a playhead.

Differences:

- **Player** (`make_demo_player.py` + `templates/demo_player.html`): exports
  the 10 Hz maps (uint8, 96×54), peaks, agreements and crop tracks for both
  methods as inlined JSON.
  - The page blends between neighbouring samples just as the MP4 does, draws
    contours with marching squares, and crops straight from the `<video>`
    element.
  - It follows the exact presented frame (`requestVideoFrameCallback`) while
    playing.
  - Click or drag the spectrogram to seek. Space plays and pauses, and ←/→
    step one frame.
  - The clip is the stitched `output.mp4` cut to 12–25 s with its audio
    (CRF 24, about 19 MB).
- **MP4** (`make_demo_video.py`): a dark 1920×1080 layout with a header
  (title, method, timecode) and Helvetica Neue / SF Mono labels. The audio is
  a mono mix of the 16 channels, with 0.5 s fades.

## Limitations

- **Calibration dates.** Both calibrations were made after the recording
  (intrinsics 04-18, extrinsic 05-26; recording 04-02). The overlay is right
  only if the array hasn't moved on its mount since April.
- **A/V sync.** `stitch.py` assumes video frame 0 = audio sample 0. That
  hasn't been verified and is probably off by tens of ms. `sync.csv`'s
  sample rate is wrong for this session (it says 48 kHz, the audio is
  44.1 kHz), so `audio.h5`'s rate is used.
- **Labels are manual,** chosen by listening and by watching the overlay.
- **Overlapping callers.** A's call ending at 22.40 s and B's starting there
  touch. Each mask only follows its own harmonics, but shared bins can still
  pull the map.
- **Tuning.** The f0 tracker's thresholds were tuned on this clip.
