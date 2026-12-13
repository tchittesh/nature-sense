"""Export a static, server-free version of viewer.py for sessions on the blog.

viewer.py beamforms any spectrogram selection on demand in Python. A static
site can't, so this precomputes SRP-PHAT maps on a coarse calibrated image
grid for every (time tile × frequency band) of each session. The page sums
the tiles that overlap a selection, weighted by overlap, which approximates
beamforming that exact selection (PHAT weighting is per frequency bin, so
summing bands is exact; summing time tiles averages per-tile maps instead of
averaging the cross-spectra first).

Output folder (default results/blog_demo/viewer/):
- index.html: the viewer (templates/static_viewer.html) with the session index inlined
- data/<session>/spectrogram.jpg: mean-channel spectrogram, 0–12 kHz
- data/<session>/maps.bin: uint8 agreement, shape (tiles, bands, rows, cols), each
  (tile, band) quantized between its own min and max
- data/<session>/ranges.bin: float32 (min, max) agreement, shape (tiles, bands, 2)
- videos/<session>.mp4: 1080p re-encode of the session's output.mp4

Usage:
    conda run -n nature_sense python make_static_viewer.py results/2026-04-02_* \
        [--output-dir results/blog_demo/viewer] [--video-base-url videos/] [--skip-video]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import h5py
import matplotlib.cm as cm
import numpy as np
from scipy import signal as sp_signal

from calibration_types import CalibrationResult, ExtrinsicCalibrationResult
from image_beamforming import (
    CSM_SEGMENT_SAMPLES,
    build_image_grid,
    load_mic_positions,
    steering_vectors,
)
from session import SessionFiles

TEMPLATE_PATH = Path(__file__).parent / "templates" / "static_viewer.html"
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "results" / "blog_demo" / "viewer"
DATA_PLACEHOLDER = "/*__VIEWER_DATA__*/null"

TILE_S = 0.5
BAND_EDGES_HZ = (300.0, 600.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0, 6000.0, 8000.0, 12000.0)
GRID_STEP_PX = 40
FOCUS_DISTANCE_M = 10.0

SPECTROGRAM_MAX_HZ = 12_000.0
SPECTROGRAM_NPERSEG = 4096
SPECTROGRAM_HOP = 1024
SPECTROGRAM_ROWS = 360
AUDIO_READ_CHUNK_SAMPLES = 1 << 20

VIDEO_CRF = 35


@dataclass
class SessionExport:
    name: str
    duration_s: float
    tile_count: int
    bins_per_band: list[int]


def encode_video(session: SessionFiles, output_path: Path) -> None:
    """1080p H.264 + AAC with faststart, so the browser can seek before the file has loaded."""
    if output_path.exists():
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".tmp.mp4")
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(session.output),
            "-c:v", "libx264", "-preset", "medium", "-crf", str(VIDEO_CRF), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", str(temporary_path),
        ],
        check=True,
    )  # fmt: skip
    temporary_path.rename(output_path)


def mean_channel_audio(audio_dataset: h5py.Dataset) -> np.ndarray:
    total_samples = audio_dataset.shape[0]
    mono = np.empty(total_samples, dtype=np.float32)
    for start in range(0, total_samples, AUDIO_READ_CHUNK_SAMPLES):
        stop = min(total_samples, start + AUDIO_READ_CHUNK_SAMPLES)
        mono[start:stop] = audio_dataset[start:stop].mean(axis=1)
    return mono


def write_spectrogram(mono: np.ndarray, sample_rate_hz: float, output_path: Path) -> None:
    """Same spectrogram as viewer.py (Hann 4096, 75% overlap), resized to SPECTROGRAM_ROWS rows."""
    frequencies, _, power = sp_signal.spectrogram(
        mono,
        fs=sample_rate_hz,
        nperseg=SPECTROGRAM_NPERSEG,
        noverlap=SPECTROGRAM_NPERSEG - SPECTROGRAM_HOP,
        window="hann",
    )
    power_db = 10.0 * np.log10(power[frequencies <= SPECTROGRAM_MAX_HZ] + 1e-10)
    low, high = np.percentile(power_db, 5), np.percentile(power_db, 99)
    normalized = np.clip((power_db[::-1] - low) / (high - low), 0.0, 1.0)
    resized = cv2.resize(
        normalized.astype(np.float32),
        (normalized.shape[1], SPECTROGRAM_ROWS),
        interpolation=cv2.INTER_AREA,
    )
    rgb = (cm.inferno(resized)[:, :, :3] * 255).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])


def tile_agreement_maps(
    audio_dataset: h5py.Dataset,
    sample_rate_hz: float,
    steering: np.ndarray,
    band_of_bin: np.ndarray,
    bins_per_band: np.ndarray,
    in_band_bins: np.ndarray,
    num_mics: int,
) -> tuple[np.ndarray, np.ndarray]:
    """SRP-PHAT agreement per (tile, band, grid point), quantized to uint8 per (tile, band).

    Returns (maps, ranges): maps has shape (tiles, bands, points) and ranges
    (tiles, bands, 2) holds each map's (min, max) agreement. Low bands are
    nearly uniform (wavelengths far exceed the array), so a shared scale
    would erase their contrast.
    """
    tile_samples = int(round(TILE_S * sample_rate_hz))
    tile_count = audio_dataset.shape[0] // tile_samples
    num_bands = len(bins_per_band)
    num_points = steering.shape[1]
    off_diagonal = ~np.eye(num_mics, dtype=bool)
    maps = np.zeros((tile_count, num_bands, num_points), dtype=np.uint8)
    ranges = np.zeros((tile_count, num_bands, 2), dtype=np.float32)
    for tile_index in range(tile_count):
        start = tile_index * tile_samples
        segment = audio_dataset[start : start + tile_samples].T.astype(np.float64)
        _, _, spectra = sp_signal.stft(
            segment,
            fs=sample_rate_hz,
            window="hann",
            nperseg=CSM_SEGMENT_SAMPLES,
            noverlap=CSM_SEGMENT_SAMPLES // 2,
            boundary=None,
            padded=False,
        )
        band_spectra = spectra[:, in_band_bins, :]
        csm = np.einsum("aft,bft->fab", band_spectra, np.conj(band_spectra))
        magnitude = np.abs(csm)
        phat_csm = np.where(magnitude > 0, csm / np.maximum(magnitude, 1e-30), 0.0) * off_diagonal
        # response[f, p] = Re(sᴴ W s) for each bin f and grid point p.
        projected = steering @ np.transpose(phat_csm, (0, 2, 1))
        response = np.real(np.sum(np.conj(steering) * projected, axis=2))
        band_response = np.zeros((num_bands, num_points))
        np.add.at(band_response, band_of_bin, response)
        agreement = band_response / (num_mics * (num_mics - 1) * bins_per_band[:, None])
        low = agreement.min(axis=1, keepdims=True)
        span = np.maximum(agreement.max(axis=1, keepdims=True) - low, 1e-9)
        maps[tile_index] = np.round((agreement - low) / span * 255.0)
        ranges[tile_index, :, 0] = low[:, 0]
        ranges[tile_index, :, 1] = (low + span)[:, 0]
        if tile_index % 100 == 0:
            print(f"    tile {tile_index}/{tile_count}", flush=True)
    return maps, ranges


def export_session(
    session_dir: Path,
    output_dir: Path,
    grid_points_mic: np.ndarray,
    mic_positions: np.ndarray,
    encode: bool,
) -> SessionExport:
    session = SessionFiles(session_dir)
    name = session_dir.name
    session_output = output_dir / "data" / name
    print(f"{name}:")
    if encode:
        encode_video(session, output_dir / "videos" / f"{name}.mp4")

    with h5py.File(str(session.audio), "r") as audio_file:
        audio_dataset = audio_file["time_data"]
        sample_rate_hz = float(audio_dataset.attrs.get("sample_freq", 48000))
        duration_s = audio_dataset.shape[0] / sample_rate_hz

        spectrogram_path = session_output / "spectrogram.jpg"
        if not spectrogram_path.exists():
            write_spectrogram(mean_channel_audio(audio_dataset), sample_rate_hz, spectrogram_path)

        stft_frequencies = np.fft.rfftfreq(CSM_SEGMENT_SAMPLES, 1.0 / sample_rate_hz)
        band_of_bin_all = np.searchsorted(BAND_EDGES_HZ, stft_frequencies, side="right") - 1
        in_band_bins = (band_of_bin_all >= 0) & (band_of_bin_all < len(BAND_EDGES_HZ) - 1)
        band_of_bin = band_of_bin_all[in_band_bins]
        bins_per_band = np.bincount(band_of_bin, minlength=len(BAND_EDGES_HZ) - 1).astype(float)

        maps_path = session_output / "maps.bin"
        tile_count = audio_dataset.shape[0] // int(round(TILE_S * sample_rate_hz))
        if not maps_path.exists():
            steering = steering_vectors(
                stft_frequencies[in_band_bins], grid_points_mic, mic_positions
            ).astype(np.complex64)
            maps, ranges = tile_agreement_maps(
                audio_dataset,
                sample_rate_hz,
                steering,
                band_of_bin,
                bins_per_band,
                in_band_bins,
                mic_positions.shape[0],
            )
            maps.tofile(maps_path)
            ranges.tofile(session_output / "ranges.bin")

    return SessionExport(
        name=name,
        duration_s=duration_s,
        tile_count=tile_count,
        bins_per_band=[int(count) for count in bins_per_band],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("session_dirs", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--video-base-url",
        default="videos/",
        help="URL prefix the page loads <session>.mp4 from (e.g. an external host)",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Don't encode videos (e.g. they are hosted elsewhere)",
    )
    args = parser.parse_args()

    camera = CalibrationResult.load()
    extrinsic = ExtrinsicCalibrationResult.load()
    mic_positions = load_mic_positions()
    grid = build_image_grid(camera, extrinsic, FOCUS_DISTANCE_M, step_px=GRID_STEP_PX)

    sessions = [
        export_session(
            session_dir, args.output_dir, grid.points_mic, mic_positions, not args.skip_video
        )
        for session_dir in sorted(args.session_dirs)
    ]
    bins_per_band = sessions[0].bins_per_band
    if any(session.bins_per_band != bins_per_band for session in sessions):
        raise ValueError("All sessions must share a sample rate so the bands line up")
    viewer_data = {
        "tile_s": TILE_S,
        "band_edges_hz": list(BAND_EDGES_HZ),
        "bins_per_band": bins_per_band,
        "grid": {
            "rows": grid.rows,
            "cols": grid.cols,
            "image_width": grid.image_width,
            "image_height": grid.image_height,
            "step_px": GRID_STEP_PX,
        },
        "focus_distance_m": FOCUS_DISTANCE_M,
        "spectrogram_max_hz": SPECTROGRAM_MAX_HZ,
        "video_base_url": args.video_base_url,
        "sessions": [
            {
                "name": session.name,
                "duration_s": round(session.duration_s, 3),
                "tile_count": session.tile_count,
            }
            for session in sessions
        ],
    }
    html = TEMPLATE_PATH.read_text().replace(DATA_PLACEHOLDER, json.dumps(viewer_data))
    (args.output_dir / "index.html").write_text(html)
    print(f"Wrote {args.output_dir / 'index.html'}")


if __name__ == "__main__":
    main()
