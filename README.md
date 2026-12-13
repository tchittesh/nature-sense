# Nature Sense

Tools for recording and analyzing synchronized audio and video with acoustic beamforming.

## Scripts

| Script | Description |
|--------|-------------|
| `record.py` | Captures synchronized 16-channel audio (UMA-16) and video, saving `audio.h5`, `video.mp4`, and `sync.csv` to a timestamped session directory. |
| `stitch.py` | Re-encodes a session's video to 30 fps (using `sync.csv` timestamps) and muxes it with mixed-down mono audio into `output.mp4`. |
| `reprocess.py` | Beamforms a whole session (SRP-PHAT or delay-and-sum, default 1–8 kHz at 10 Hz) onto a calibrated image-space grid, saving `beamforming_results.npz`; `--visualize` overlays the maps on `output.mp4` as `visualization.mp4`. |
| `calibrate_april_tag.py` | Interactive AprilTag-board calibration guided by an 18-stage pose grid; writes `calibration.yaml` + `calibration_detections.npz` to `results/camera_calibration/<timestamp>/`; the active root `calibration.yaml` is left untouched until promoted. |
| `calibration_metrics.py` | Loads `calibration_detections.npz` (default: latest run in `results/camera_calibration/`), computes per-frame reprojection residuals, and saves a PNG with spatial and per-stage error heatmaps next to it. `--overwrite-yaml` promotes that run's calibration to the active root `calibration.yaml`. |
| `calibrate_extrinsic.py` | Estimates the mic↔camera extrinsic transform from a recorded session by detecting speaker chirps via matched filtering, computing TDOA with GCC-PHAT, and jointly optimizing the rigid transform and speaker positions against AprilTag board poses. `--visualize` writes an HTML triage page (`extrinsic_triage/index.html`) of chirp frames overlaid with SRP-PHAT heatmaps, beamforming peaks, and fitted speaker positions. |
| `viewer.py` | Web viewer: spectrogram synced to video; drag a time–frequency box to auto-run delay-and-sum or SRP-PHAT beamforming, projected onto the video with the camera intrinsics and mic↔camera extrinsic. Labelled boxes can be saved as call annotations (`annotations.json`). Deep link with `/?session=<name>`. |
| `make_demo_video.py` | Renders a composited demo MP4 for a time range from `annotations.json`: 10 Hz SRP-PHAT on the calibrated image grid (fixed 4–6 kHz band by default, `--harmonics` for per-call harmonic selection), tracked zoom crops per labelled source, and a spectrogram with playhead. Process: `docs/demo_video_process.md`. |
| `make_demo_player.py` | Exports the same demo as an interactive web player (`index.html` + `clip.mp4`): native video with live canvas overlays, zoomed crops, and a seekable spectrogram. Beamforms a fixed band (default 4–6 kHz). |
| `make_static_viewer.py` | Exports a server-free version of `viewer.py` for the blog: precomputes SRP-PHAT maps per 0.5 s × frequency band on a coarse calibrated grid, so the page can beamform any spectrogram selection by combining tiles; also writes spectrograms and 1080p video re-encodes. |
| `harmonic_selection.py` | Library: tracks f0 in an annotated call, keeps harmonics with ≥10 dB SNR in 1–8 kHz and builds the time–frequency mask used for beamforming; also plots the selection. |
| `biodenoising_modal.py` | Modal serverless script that denoises animal vocalizations in a session audio file using the biodenoising model on a cloud GPU. |
| `sam_audio_modal.py` | Modal serverless script that isolates a target sound (by text description) from a session recording using Meta's SAM-Audio model on a cloud GPU. |

## Hardware Requirements

- miniDSP UMA-16 microphone array (16-channel USB audio interface)
- Webcam (for video recording)

## Installation

### 1. Create Conda Environment

```bash
conda create -n nature_sense python=3.11
conda activate nature_sense
```

### 2. Install Dependencies

First install binary dependencies via conda, then pip install the rest:

```bash
conda install -c conda-forge numba
pip install -r requirements.txt
```

### 3. Install Pre-Commit Hooks

This project uses [`prek`](https://github.com/j178/prek) (a fast pre-commit replacement) to run linting (`ruff`), formatting (`ruff-format`), and type checking (`mypy`) on every commit. Install the git hooks once after cloning:

```bash
prek install
```

To run all hooks across the repo manually:

```bash
prek run --all-files
```
