"""Beamform a whole recorded session onto the camera image.

Slides a window over the session's 16-channel audio and, at a fixed rate,
runs delay-and-sum or SRP-PHAT (image_beamforming.py) over an image-space grid
built from the camera intrinsics (calibration.yaml) and the mic↔camera
extrinsic (extrinsic_calibration.yaml), so every map is in video pixels.

Outputs (in the session directory):
- beamforming_results.npz: times_s, intensity (frames, rows, cols, [0, 1]),
  peak_pixels (frames, 2), peak_values, grid pixels, and the settings used.
- visualization.mp4 (--visualize): the stitched output.mp4 with the heatmap
  and peak crosshair overlaid, interpolated between beamforming samples.

Timing: audio time comes from the audio.h5 sample rate (sync.csv rates are
unreliable, see record.py). The overlay assumes, like stitch.py, that frame 0
of output.mp4 coincides with audio sample 0.

Usage:
    conda run -n nature_sense python reprocess.py <session_dir> [--method srp_phat|das] \
        [--f-low 1000] [--f-high 8000] [--rate-hz 10] [--visualize]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import h5py
import numpy as np
from tqdm import tqdm

from calibration_types import CalibrationResult, ExtrinsicCalibrationResult
from constants import BEAMFORMING_Z_M
from image_beamforming import (
    CSM_SEGMENT_SAMPLES,
    BeamformingMethod,
    ImageGrid,
    beamform_map,
    build_image_grid,
    cross_spectral_matrix,
    image_result_from_response,
    load_mic_positions,
    steering_vectors,
)
from session import SessionFiles

DEFAULT_F_LOW_HZ = 1000.0
"""Below ~1 kHz the UMA-16's lobe covers most of the frame."""
DEFAULT_F_HIGH_HZ = 8000.0
DEFAULT_RATE_HZ = 10.0
DEFAULT_WINDOW_S = 0.2
DEFAULT_GRID_STEP_PX = 30
"""64×36 grid on 1920×1080; maps are upsampled for display."""
OVERLAY_MAX_ALPHA = 0.7


def beamform_session(
    session: SessionFiles,
    grid: ImageGrid,
    method: BeamformingMethod,
    f_low_hz: float,
    f_high_hz: float,
    rate_hz: float,
    window_s: float,
) -> dict[str, np.ndarray]:
    """Beamform windows centered every 1/rate_hz seconds over the whole recording."""
    mic_positions = load_mic_positions()
    num_mics = mic_positions.shape[0]
    with h5py.File(session.audio, "r") as audio_file:
        time_data = audio_file["time_data"]
        sample_rate = float(time_data.attrs["sample_freq"])
        num_samples = time_data.shape[0]
        window_samples = max(int(round(window_s * sample_rate)), CSM_SEGMENT_SAMPLES)
        duration_s = num_samples / sample_rate
        times_s = np.arange(0.0, duration_s, 1.0 / rate_hz)
        print(
            f"Audio: {duration_s:.1f} s at {sample_rate:g} Hz, {len(times_s)} windows of {window_samples} samples"
        )

        steering: np.ndarray | None = None
        num_bins = 0
        intensities, peak_pixels, peak_values = [], [], []
        for time_s in tqdm(times_s, desc=f"Beamforming ({method})"):
            center = int(round(time_s * sample_rate))
            start = int(
                np.clip(center - window_samples // 2, 0, max(num_samples - window_samples, 0))
            )
            segment = time_data[start : start + window_samples]
            frequencies, csm = cross_spectral_matrix(segment, sample_rate, f_low_hz, f_high_hz)
            if steering is None:
                # Every full-length window has the same STFT bins, so steer once.
                steering = steering_vectors(frequencies, grid.points_mic, mic_positions)
                num_bins = len(frequencies)
            response = beamform_map(
                csm, frequencies, grid.points_mic, mic_positions, method, steering=steering
            )
            result = image_result_from_response(response, grid, method, num_mics, num_bins)
            intensities.append(result.intensity.astype(np.float32))
            peak_pixels.append(result.peak_pixel)
            peak_values.append(result.peak_value)

    return {
        "times_s": times_s,
        "intensity": np.stack(intensities),
        "peak_pixels": np.array(peak_pixels),
        "peak_values": np.array(peak_values),
        "grid_pixels": grid.pixels.reshape(grid.rows, grid.cols, 2),
        "image_size": np.array([grid.image_width, grid.image_height]),
    }


def interpolate_intensity(times_s: np.ndarray, intensity: np.ndarray, time_s: float) -> np.ndarray:
    """Linear interpolation between the two beamforming samples around time_s."""
    after = int(np.clip(np.searchsorted(times_s, time_s), 1, len(times_s) - 1))
    before = after - 1
    weight = float(
        np.clip((time_s - times_s[before]) / (times_s[after] - times_s[before]), 0.0, 1.0)
    )
    return (1 - weight) * intensity[before] + weight * intensity[after]


def render_visualization(
    session: SessionFiles,
    results: dict[str, np.ndarray],
    method: BeamformingMethod,
    f_low_hz: float,
    f_high_hz: float,
) -> None:
    """Overlay the beamforming maps on the stitched video (output.mp4), keeping its audio."""
    if not session.output.exists():
        raise FileNotFoundError(f"{session.output} not found; run stitch.py first")
    capture = cv2.VideoCapture(str(session.output))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    times_s, intensity = results["times_s"], results["intensity"]
    image_width, image_height = (float(v) for v in results["image_size"])
    scale_x, scale_y = frame_width / image_width, frame_height / image_height
    method_name = "SRP-PHAT" if method == "srp_phat" else "Delay-and-sum"

    with tempfile.TemporaryDirectory() as tmp:
        silent_path = Path(tmp) / "silent.mp4"
        writer = cv2.VideoWriter(
            str(silent_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height)
        )
        for frame_index in tqdm(range(total_frames), desc="Rendering video"):
            ok, frame = capture.read()
            if not ok:
                break
            time_s = frame_index / fps
            frame_intensity = cv2.resize(
                interpolate_intensity(times_s, intensity, time_s),
                (frame_width, frame_height),
                interpolation=cv2.INTER_CUBIC,
            )
            frame_intensity = np.clip(frame_intensity, 0.0, 1.0)
            colors = cv2.applyColorMap((frame_intensity * 255).astype(np.uint8), cv2.COLORMAP_JET)
            alpha = (OVERLAY_MAX_ALPHA * frame_intensity**2)[:, :, None]
            frame = (frame * (1 - alpha) + colors * alpha).astype(np.uint8)

            nearest = int(np.argmin(np.abs(times_s - time_s)))
            peak_x = int(results["peak_pixels"][nearest, 0] * scale_x)
            peak_y = int(results["peak_pixels"][nearest, 1] * scale_y)
            cv2.circle(frame, (peak_x, peak_y), 12, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.line(
                frame, (peak_x - 18, peak_y), (peak_x + 18, peak_y), (0, 255, 0), 2, cv2.LINE_AA
            )
            cv2.line(
                frame, (peak_x, peak_y - 18), (peak_x, peak_y + 18), (0, 255, 0), 2, cv2.LINE_AA
            )
            label = f"{method_name} {f_low_hz:.0f}-{f_high_hz:.0f} Hz   t = {time_s:6.2f} s"
            cv2.putText(
                frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA
            )
            cv2.putText(
                frame,
                label,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
        writer.release()
        capture.release()
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(silent_path), "-i", str(session.output),
                "-map", "0:v", "-map", "1:a?",
                "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p",
                "-c:a", "copy", "-movflags", "+faststart", "-shortest",
                str(session.visualization),
            ],
            check=True,
        )  # fmt: skip
    print(f"Visualization saved to {session.visualization}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session_dir", type=Path, help="Session directory (audio.h5, output.mp4)")
    parser.add_argument("--method", choices=["srp_phat", "das"], default="srp_phat")
    parser.add_argument("--f-low", type=float, default=DEFAULT_F_LOW_HZ, help="Band low edge (Hz)")
    parser.add_argument(
        "--f-high", type=float, default=DEFAULT_F_HIGH_HZ, help="Band high edge (Hz)"
    )
    parser.add_argument(
        "--rate-hz", type=float, default=DEFAULT_RATE_HZ, help="Beamforming samples per second"
    )
    parser.add_argument(
        "--window-s", type=float, default=DEFAULT_WINDOW_S, help="Audio window per sample (s)"
    )
    parser.add_argument(
        "--distance-m",
        type=float,
        default=BEAMFORMING_Z_M,
        help="Focus distance along each pixel ray (m)",
    )
    parser.add_argument("--grid-step-px", type=int, default=DEFAULT_GRID_STEP_PX)
    parser.add_argument(
        "--output", "-o", type=Path, default=None, help="Results .npz (default: session dir)"
    )
    parser.add_argument(
        "--visualize", "-v", action="store_true", help="Also render visualization.mp4"
    )
    args = parser.parse_args()

    session = SessionFiles(args.session_dir)
    if not session.audio.exists():
        raise SystemExit(f"Audio file not found: {session.audio}")
    method: BeamformingMethod = args.method
    grid = build_image_grid(
        CalibrationResult.load(),
        ExtrinsicCalibrationResult.load(),
        args.distance_m,
        step_px=args.grid_step_px,
    )
    print(
        f"Session {session.name}: {method}, {args.f_low:g}-{args.f_high:g} Hz, {grid.cols}x{grid.rows} grid"
    )
    results = beamform_session(
        session, grid, method, args.f_low, args.f_high, args.rate_hz, args.window_s
    )

    output_path = args.output or session.beamforming_results
    settings = {
        "method": method,
        "f_low_hz": args.f_low,
        "f_high_hz": args.f_high,
        "rate_hz": args.rate_hz,
        "window_s": args.window_s,
        "distance_m": args.distance_m,
    }
    arrays = {**results, "settings": np.array(json.dumps(settings))}
    # numpy's stub types **kwds as overlapping its allow_pickle flag; all values here are arrays.
    np.savez_compressed(output_path, **arrays)  # type: ignore[arg-type]
    print(f"Results saved to {output_path} ({results['intensity'].shape[0]} maps)")

    if args.visualize:
        render_visualization(session, results, method, args.f_low, args.f_high)


if __name__ == "__main__":
    main()
