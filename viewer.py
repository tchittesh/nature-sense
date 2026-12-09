"""Interactive web viewer for nature sense session data.

Serves a timeline spectrogram synced to video playback.  Users can drag a
rectangle on the spectrogram to select a time-frequency region, then run
delay-and-sum or SRP-PHAT beamforming on that region.  The map is computed on
an image-space grid using the camera intrinsics (calibration.yaml) and the
mic↔camera extrinsic (extrinsic_calibration.yaml), so it lines up with the
video frame.

Usage:
    conda run -n nature_sense python viewer.py [--results-dir results] [--port 5000]
"""

from __future__ import annotations

import argparse
import io
import json
import traceback
from functools import lru_cache
from pathlib import Path

import acoular as ac
import h5py
import matplotlib
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.image
import numpy as np
import scipy.signal
from flask import Flask, jsonify, render_template, request, send_file

matplotlib.use("Agg")

from calibration_types import CalibrationResult, ExtrinsicCalibrationResult
from constants import BEAMFORMING_Z_M
from image_beamforming import (
    ImageGrid,
    beamform_onto_image,
    build_image_grid,
    load_mic_positions,
)
from session import SessionFiles

SPECTROGRAM_FREQ_MAX_HZ = 12_000
"""Upper frequency limit for the displayed spectrogram."""

app = Flask(__name__)
RESULTS_DIR = Path("results")


# ── Session list ──────────────────────────────────────────────────────────────


@app.get("/api/sessions")
def list_sessions():
    sessions = sorted(d.name for d in RESULTS_DIR.iterdir() if d.is_dir())
    return jsonify(sessions)


# ── Session info ──────────────────────────────────────────────────────────────


@app.get("/api/session/<name>/info")
def session_info(name: str):
    session = SessionFiles(RESULTS_DIR / name)
    ts = ac.TimeSamples(file=str(session.audio))
    return jsonify(
        {
            "duration_s": float(ts.num_samples / ts.sample_freq),
            "sample_rate": float(ts.sample_freq),
            "n_channels": int(ts.num_channels),
            "freq_max_hz": SPECTROGRAM_FREQ_MAX_HZ,
        }
    )


# ── Video ─────────────────────────────────────────────────────────────────────


@app.get("/api/session/<name>/video")
def serve_video(name: str):
    """Serve the stitched H.264 output video for a session.

    Expects stitch.py to have already produced output.mp4 (H.264).
    Falls back to video.mp4 if output.mp4 is not present.
    """
    session = SessionFiles(RESULTS_DIR / name)
    for candidate in (session.output, session.video):
        if candidate.exists():
            return send_file(str(candidate), mimetype="video/mp4", conditional=True)
    return "Video not found", 404


# ── Spectrogram ───────────────────────────────────────────────────────────────


@lru_cache(maxsize=4)
def _spectrogram_cached(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute (and cache) the spectrogram for a session.

    Returns:
        (Sxx_db, times, freqs, sample_rate)
        Sxx_db shape: (n_freq_bins, n_time_bins)  — freq axis trimmed to FREQ_MAX
    """
    session = SessionFiles(RESULTS_DIR / name)
    ts = ac.TimeSamples(file=str(session.audio))
    sample_rate = float(ts.sample_freq)
    mono = ts.data[:].mean(axis=1)

    freqs, times, Sxx = scipy.signal.spectrogram(
        mono, fs=sample_rate, nperseg=4096, noverlap=3072, window="hann"
    )
    mask = freqs <= SPECTROGRAM_FREQ_MAX_HZ
    Sxx_db = 10.0 * np.log10(Sxx[mask] + 1e-10)
    return Sxx_db, times, freqs[mask], sample_rate


@app.get("/api/session/<name>/spectrogram.png")
def get_spectrogram(name: str):
    """Return spectrogram as a raw PNG image (no axes).

    Response headers carry duration and max-frequency metadata so the
    frontend can map canvas pixels to time/frequency without a separate
    request.
    """
    Sxx_db, times, freqs, _ = _spectrogram_cached(name)

    vmin = float(np.percentile(Sxx_db, 5))
    vmax = float(np.percentile(Sxx_db, 99))

    # Flip freq axis so row-0 of the image = high frequency (top of display).
    rgba = cm.inferno(mcolors.Normalize(vmin=vmin, vmax=vmax)(Sxx_db[::-1]))
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)

    buf = io.BytesIO()
    matplotlib.image.imsave(buf, rgb, format="png")
    buf.seek(0)

    resp = send_file(buf, mimetype="image/png")
    resp.headers["X-Duration-S"] = f"{float(times[-1]):.4f}"
    resp.headers["X-Freq-Max-Hz"] = f"{float(freqs[-1]):.1f}"
    resp.headers["Access-Control-Expose-Headers"] = "X-Duration-S, X-Freq-Max-Hz"
    return resp


# ── Beamforming ───────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def _calibrations() -> tuple[CalibrationResult, ExtrinsicCalibrationResult, np.ndarray]:
    """Load (once) the camera intrinsics, mic↔camera extrinsic, and mic geometry."""
    return CalibrationResult.load(), ExtrinsicCalibrationResult.load(), load_mic_positions()


@lru_cache(maxsize=8)
def _image_grid(focus_distance_m: float) -> ImageGrid:
    camera, extrinsic, _ = _calibrations()
    return build_image_grid(camera, extrinsic, focus_distance_m)


@app.post("/api/session/<name>/beamform")
def beamform(name: str):
    body = request.get_json()
    t1: float = float(body["t1"])
    t2: float = float(body["t2"])
    f1: float = float(body["f1"])
    f2: float = float(body["f2"])
    method = body.get("method", "das")
    if method not in ("das", "srp_phat"):
        return jsonify({"error": f"Unknown method {method!r}"}), 400
    focus_distance_m = float(body.get("distance_m", BEAMFORMING_Z_M))
    if not 0.2 <= focus_distance_m <= 100.0:
        return jsonify({"error": "Focus distance must be between 0.2 and 100 m"}), 400

    session = SessionFiles(RESULTS_DIR / name)
    with h5py.File(str(session.audio), "r") as hf:
        sample_rate = float(hf["time_data"].attrs.get("sample_freq", 48000))
        n_total = hf["time_data"].shape[0]
        s1 = max(0, int(t1 * sample_rate))
        s2 = min(n_total, int(t2 * sample_rate))
        if s2 - s1 < 1024:
            return jsonify({"error": "Time selection too short (need > ~25 ms)"}), 400
        audio_segment = hf["time_data"][s1:s2]

    try:
        _, _, mic_positions = _calibrations()
        grid = _image_grid(round(focus_distance_m, 2))
        result = beamform_onto_image(
            audio_segment, sample_rate, f1, f2, grid, mic_positions, method
        )
    except Exception as e:
        tb = traceback.format_exc()
        print(tb)
        return jsonify({"error": str(e), "traceback": tb}), 500

    return jsonify(
        {
            "intensity": np.round(result.intensity, 4).tolist(),
            "rows": grid.rows,
            "cols": grid.cols,
            "image_width": grid.image_width,
            "image_height": grid.image_height,
            "peak_x": result.peak_pixel[0],
            "peak_y": result.peak_pixel[1],
            "peak_value": result.peak_value,
            "units": result.units,
            "method": method,
            "distance_m": focus_distance_m,
        }
    )


# ── Annotations ───────────────────────────────────────────────────────────────


@app.get("/api/session/<name>/annotations")
def get_annotations(name: str):
    session = SessionFiles(RESULTS_DIR / name)
    if not session.annotations.exists():
        return jsonify([])
    return jsonify(json.loads(session.annotations.read_text()))


@app.put("/api/session/<name>/annotations")
def put_annotations(name: str):
    """Replace the session's annotations with the posted list."""
    session = SessionFiles(RESULTS_DIR / name)
    body = request.get_json()
    if not isinstance(body, list):
        return jsonify({"error": "Expected a list of annotations"}), 400
    annotations: list[dict[str, float | str]] = []
    for item in body:
        try:
            t1, t2 = sorted((float(item["t1"]), float(item["t2"])))
            f1, f2 = sorted((float(item["f1"]), float(item["f2"])))
        except (KeyError, TypeError, ValueError):
            return jsonify({"error": f"Malformed annotation: {item!r}"}), 400
        label = str(item.get("label", "")).strip()[:32]
        annotations.append({"t1": t1, "t2": t2, "f1": f1, "f2": f2, "label": label})
    annotations.sort(key=lambda annotation: float(annotation["t1"]))
    session.annotations.write_text(json.dumps(annotations, indent=2))
    return jsonify(annotations)


# ── Frontend ──────────────────────────────────────────────────────────────────


@app.get("/")
def index():
    return render_template("viewer.html")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nature Sense web viewer")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    RESULTS_DIR = Path(args.results_dir)
    app.run(host=args.host, port=args.port, debug=False)
