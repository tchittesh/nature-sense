"""Acoustic camera extrinsic calibration via chirp TDOA optimization.

Estimates mic_origin_T_camera_origin by detecting speaker chirps in recorded
16-channel audio and matching them to AprilTag board poses from the video.
Jointly optimizes the rigid transform and unknown 3D speaker positions on the
calibration board.

Usage:
    conda run -n nature_sense python calibrate_extrinsic.py <session_dir>
"""

from __future__ import annotations

import argparse
import csv
import html
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import cv2
import h5py
import numpy as np
from scipy import signal as sp_signal
from scipy.optimize import least_squares

from calibrate_april_tag import (
    MIN_TAGS_PER_FRAME,
    TAG_CORNER_POINTS,
    detect_tags,
)
from calibration_types import (
    CalibrationResult,
    ExtrinsicCalibrationResult,
    SpeakerPosition,
)
from constants import EXTRINSIC_CALIBRATION_YAML_PATH, MIC_GEOMETRY_PATH, SPEED_OF_SOUND_M_S
from session import SessionFiles

# ── Chirp parameters (must match pico/main.py) ──────────────────────────────

SPEAKER_CHIRPS: list[tuple[float, float]] = [
    (200.0, 8_000.0),
    (500.0, 10_000.0),
]
CHIRP_DURATION_S = 0.1
RECORDING_SAMPLE_RATE_HZ = 48_000
REPEAT_PERIOD_S = 3.0

# ── Detection parameters ────────────────────────────────────────────────────

CHIRP_WINDOW_S = 0.15
MIN_CHIRP_PEAK_RATIO = 0.05
SEARCH_HALF_WINDOW_S = 0.15

# ── Initial guess for speaker positions (meters, board frame) ───────────────

BOARD_CENTER_M = 0.24
INITIAL_SPEAKER_Z_M = 0.02


# ── Microphone geometry ─────────────────────────────────────────────────────


def load_mic_positions() -> np.ndarray:
    """Load UMA-16 microphone positions from XML geometry file.

    Returns array of shape (16, 3) with [x, y, z] positions in meters.
    """
    tree = ElementTree.parse(MIC_GEOMETRY_PATH)
    positions = []
    for pos_element in tree.getroot().findall("pos"):
        positions.append(
            [
                float(pos_element.attrib["x"]),
                float(pos_element.attrib["y"]),
                float(pos_element.attrib["z"]),
            ]
        )
    return np.array(positions, dtype=np.float64)


# ── Chirp generation ────────────────────────────────────────────────────────


def generate_reference_chirp(
    f_start_hz: float,
    f_end_hz: float,
    duration_s: float = CHIRP_DURATION_S,
    sample_rate_hz: int = RECORDING_SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Generate a log-swept chirp matching pico/main.py's waveform at the recording rate."""
    num_samples = int(sample_rate_hz * duration_s)
    t = np.arange(num_samples) / sample_rate_hz

    frequency_ratio = f_end_hz / f_start_hz
    log_frequency_ratio = np.log(frequency_ratio)
    phase_scale = 2.0 * np.pi * f_start_hz * duration_s / log_frequency_ratio
    instantaneous_phase = phase_scale * (np.exp(log_frequency_ratio * t / duration_s) - 1.0)

    fade_samples = max(1, int(sample_rate_hz * 0.005))
    envelope = np.ones(num_samples)
    envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
    envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)

    return 0.5 * envelope * np.sin(instantaneous_phase)


# ── Chirp detection ─────────────────────────────────────────────────────────


@dataclass
class ChirpDetection:
    """A detected chirp event in the audio stream."""

    sample_index: int
    speaker_id: int
    peak_value: float


def _search_peak(
    combined_envelope: np.ndarray,
    expected_sample: int,
    search_half_window: int,
) -> tuple[int, float]:
    """Find the best peak near an expected position. Returns (sample_index, peak_value)."""
    start = max(0, expected_sample - search_half_window)
    end = min(len(combined_envelope), expected_sample + search_half_window)
    local_peak = start + int(np.argmax(combined_envelope[start:end]))
    return local_peak, float(combined_envelope[local_peak])


def detect_chirps(
    mono_audio: np.ndarray,
    sample_rate_hz: int = RECORDING_SAMPLE_RATE_HZ,
) -> list[ChirpDetection]:
    """Detect chirps by anchoring on the strongest peak and chaining at 3s intervals.

    Each found peak becomes the reference for the next, so clock drift between
    the Pico and the recording doesn't accumulate across the full session.
    """
    reference_chirps = [
        generate_reference_chirp(f_start, f_end, sample_rate_hz=sample_rate_hz)
        for f_start, f_end in SPEAKER_CHIRPS
    ]

    envelopes = []
    for reference in reference_chirps:
        correlation = sp_signal.fftconvolve(mono_audio, reference[::-1], mode="same")
        envelopes.append(np.abs(sp_signal.hilbert(correlation)))

    combined_envelope = np.maximum(envelopes[0], envelopes[1])

    anchor_sample = int(np.argmax(combined_envelope))
    anchor_peak_value = combined_envelope[anchor_sample]
    anchor_speaker = 0 if envelopes[0][anchor_sample] >= envelopes[1][anchor_sample] else 1

    period_samples = int(REPEAT_PERIOD_S * sample_rate_hz)
    search_half_window = int(SEARCH_HALF_WINDOW_S * sample_rate_hz)

    # Chain forward from anchor: strong peaks update drift tracking,
    # weak peaks bridge the gap using nominal spacing.
    forward: list[tuple[int, float]] = [(anchor_sample, anchor_peak_value)]
    prev_sample = anchor_sample
    while True:
        expected = prev_sample + period_samples
        if expected + search_half_window >= len(combined_envelope):
            break
        peak_sample, peak_value = _search_peak(combined_envelope, expected, search_half_window)
        forward.append((peak_sample, peak_value))
        if peak_value / anchor_peak_value >= MIN_CHIRP_PEAK_RATIO:
            prev_sample = peak_sample
        else:
            prev_sample = expected

    # Chain backward from anchor
    backward: list[tuple[int, float]] = []
    prev_sample = anchor_sample
    while True:
        expected = prev_sample - period_samples
        if expected - search_half_window < 0:
            break
        peak_sample, peak_value = _search_peak(combined_envelope, expected, search_half_window)
        backward.append((peak_sample, peak_value))
        if peak_value / anchor_peak_value >= MIN_CHIRP_PEAK_RATIO:
            prev_sample = peak_sample
        else:
            prev_sample = expected

    all_peaks = list(reversed(backward)) + forward
    anchor_list_index = len(backward)

    detections: list[ChirpDetection] = []
    for list_idx, (sample, peak_value) in enumerate(all_peaks):
        normalized_peak = peak_value / anchor_peak_value
        if normalized_peak < MIN_CHIRP_PEAK_RATIO:
            continue
        offset = list_idx - anchor_list_index
        speaker_id = anchor_speaker if offset % 2 == 0 else 1 - anchor_speaker
        detections.append(
            ChirpDetection(
                sample_index=sample,
                speaker_id=speaker_id,
                peak_value=normalized_peak,
            )
        )

    return detections


# ── GCC-PHAT TDOA estimation ────────────────────────────────────────────────


def gcc_phat_tdoa(
    signal_a: np.ndarray,
    signal_b: np.ndarray,
    sample_rate_hz: int,
    max_delay_seconds: float,
) -> tuple[float, float]:
    """Compute TDOA via GCC-PHAT with parabolic sub-sample interpolation.

    Positive TDOA means signal_a arrives after signal_b (source closer to mic b).

    Returns (tdoa_seconds, peak_value).
    """
    n = len(signal_a)
    n_fft = 1 << (2 * n - 2).bit_length()

    spec_a = np.fft.rfft(signal_a, n=n_fft)
    spec_b = np.fft.rfft(signal_b, n=n_fft)

    cross_spectrum = spec_a * np.conj(spec_b)
    cross_spectrum /= np.abs(cross_spectrum) + 1e-10

    gcc = np.fft.irfft(cross_spectrum, n=n_fft)

    max_delay_samples = int(max_delay_seconds * sample_rate_hz) + 1

    positive_indices = np.arange(0, min(max_delay_samples + 1, n_fft // 2))
    negative_indices = np.arange(max(n_fft - max_delay_samples, n_fft // 2 + 1), n_fft)
    search_indices = np.concatenate([positive_indices, negative_indices])

    best_local = np.argmax(gcc[search_indices])
    best_idx = int(search_indices[best_local])

    delay_samples = best_idx if best_idx <= n_fft // 2 else best_idx - n_fft

    # Parabolic interpolation for sub-sample accuracy
    y_m1 = gcc[(best_idx - 1) % n_fft]
    y_0 = gcc[best_idx]
    y_p1 = gcc[(best_idx + 1) % n_fft]

    denominator = 2.0 * (2.0 * y_0 - y_m1 - y_p1)
    delta = (y_m1 - y_p1) / denominator if abs(denominator) > 1e-12 else 0.0

    tdoa_seconds = (delay_samples + delta) / sample_rate_hz
    return tdoa_seconds, float(y_0)


def chirp_window_bounds(
    chirp_sample_index: int, num_samples: int, sample_rate_hz: int
) -> tuple[int, int]:
    """Audio sample range [start, end) analysed around a detected chirp.

    detect_chirps reports the matched-filter peak, which sits at the chirp's
    center, so a CHIRP_WINDOW_S window centered there covers the whole chirp.
    """
    half_window = int(CHIRP_WINDOW_S * sample_rate_hz) // 2
    return max(0, chirp_sample_index - half_window), min(
        num_samples, chirp_sample_index + half_window
    )


def compute_tdoa_matrix(
    multichannel_audio: np.ndarray,
    chirp_sample_index: int,
    mic_pairs: list[tuple[int, int]],
    sample_rate_hz: int,
    max_mic_distance_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute TDOA for all mic pairs around a chirp event.

    Returns (tdoa_array, quality_array) each of shape (n_pairs,).
    """
    start, end = chirp_window_bounds(
        chirp_sample_index, multichannel_audio.shape[0], sample_rate_hz
    )

    max_delay_s = max_mic_distance_m / SPEED_OF_SOUND_M_S

    tdoa_values = np.zeros(len(mic_pairs))
    quality_values = np.zeros(len(mic_pairs))

    for pair_idx, (mic_a, mic_b) in enumerate(mic_pairs):
        sig_a = multichannel_audio[start:end, mic_a]
        sig_b = multichannel_audio[start:end, mic_b]
        tdoa, quality = gcc_phat_tdoa(sig_a, sig_b, sample_rate_hz, max_delay_s)
        tdoa_values[pair_idx] = tdoa
        quality_values[pair_idx] = quality

    return tdoa_values, quality_values


# ── Sync and video ──────────────────────────────────────────────────────────


@dataclass
class SyncData:
    """Parsed synchronization data from sync.csv."""

    start_timestamp: float
    measured_sample_rate: float
    frame_timestamps: np.ndarray


def parse_sync_csv(sync_path: Path) -> SyncData:
    """Parse sync.csv to extract timing data for audio-video alignment."""
    start_timestamp = 0.0
    measured_sample_rate = float(RECORDING_SAMPLE_RATE_HZ)
    frame_data: list[tuple[int, float]] = []

    with open(sync_path) as f:
        reader = csv.reader(f)
        in_header = True
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                in_header = False
                continue
            if in_header and row[0].startswith("#"):
                key = row[0].lstrip("# ").strip()
                if key == "start_timestamp":
                    start_timestamp = float(row[1])
                elif key == "measured_sample_rate":
                    measured_sample_rate = float(row[1])
            elif not in_header and row[0] != "frame_idx":
                frame_data.append((int(row[0]), float(row[1])))

    return SyncData(
        start_timestamp=start_timestamp,
        measured_sample_rate=measured_sample_rate,
        frame_timestamps=np.array(frame_data, dtype=np.float64),
    )


def audio_sample_to_frame_index(sample_index: int, sync: SyncData) -> int | None:
    """Map an audio sample index to the nearest video frame index."""
    audio_timestamp = sync.start_timestamp + sample_index / sync.measured_sample_rate

    if len(sync.frame_timestamps) == 0:
        return None

    frame_times = sync.frame_timestamps[:, 1]
    best_match = int(np.argmin(np.abs(frame_times - audio_timestamp)))
    return int(sync.frame_timestamps[best_match, 0])


def estimate_board_pose(
    gray_frame: np.ndarray,
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
) -> np.ndarray | None:
    """Detect AprilTags and estimate board pose via solvePnP.

    Returns 4x4 camera_T_board matrix, or None if detection fails.
    """
    tag_detections = detect_tags(gray_frame)
    if len(tag_detections) < MIN_TAGS_PER_FRAME:
        return None

    tag_ids = [tag_id for tag_id, _ in tag_detections]
    corners_stack = np.stack([corners for _, corners in tag_detections], axis=0)

    object_points = TAG_CORNER_POINTS[tag_ids].reshape(-1, 3).astype(np.float64)
    image_points = corners_stack.reshape(-1, 1, 2).astype(np.float64)

    success, rvec, tvec = cv2.solvePnP(
        object_points, image_points, camera_matrix, distortion_coefficients
    )
    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rvec)
    camera_T_board = np.eye(4, dtype=np.float64)
    camera_T_board[:3, :3] = rotation_matrix
    camera_T_board[:3, 3] = tvec.flatten()
    return camera_T_board


# ── Optimization ────────────────────────────────────────────────────────────


@dataclass
class ChirpObservation:
    """A chirp with measured TDOAs and its corresponding board pose."""

    speaker_id: int
    sample_index: int
    detection_peak: float
    frame_index: int
    tdoa_values: np.ndarray
    tdoa_qualities: np.ndarray
    camera_T_board: np.ndarray


def state_to_transform(state: np.ndarray) -> np.ndarray:
    """Convert [rx, ry, rz, tx, ty, tz, ...] to 4x4 transform matrix."""
    rvec = state[:3]
    tvec = state[3:6]
    rotation_matrix, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation_matrix
    transform[:3, 3] = tvec
    return transform


def state_to_speaker_positions(state: np.ndarray) -> list[np.ndarray]:
    """Extract speaker positions [x, y, z] from state vector."""
    return [state[6:9], state[9:12]]


def compute_residuals(
    state: np.ndarray,
    observations: list[ChirpObservation],
    mic_positions: np.ndarray,
    mic_pairs: list[tuple[int, int]],
) -> np.ndarray:
    """Compute predicted-minus-measured TDOA residuals for all observations."""
    mic_origin_T_camera = state_to_transform(state)
    speaker_positions_board = state_to_speaker_positions(state)

    residuals = []
    for observation in observations:
        speaker_board_homo = np.append(speaker_positions_board[observation.speaker_id], 1.0)
        speaker_cam_homo = observation.camera_T_board @ speaker_board_homo
        speaker_mic_homo = mic_origin_T_camera @ speaker_cam_homo
        speaker_mic = speaker_mic_homo[:3]

        for pair_idx, (mic_a, mic_b) in enumerate(mic_pairs):
            distance_a = np.linalg.norm(speaker_mic - mic_positions[mic_a])
            distance_b = np.linalg.norm(speaker_mic - mic_positions[mic_b])
            predicted_tdoa = (distance_a - distance_b) / SPEED_OF_SOUND_M_S
            residuals.append(predicted_tdoa - observation.tdoa_values[pair_idx])

    return np.array(residuals)


def build_initial_state(initial_roll_rad: float = 0.0) -> np.ndarray:
    """Build initial state vector for optimization.

    The mic array and camera both face forward (+z), but the array can be
    mounted at any roll about that axis, so the initial rotation is a roll
    about z. The planar UMA-16 can't tell front from back, so starting at the
    wrong roll lets the optimizer settle in a bogus minimum.
    """
    return np.array(
        [
            0.0,
            0.0,
            initial_roll_rad,
            0.0,
            0.0,
            0.0,
            BOARD_CENTER_M,
            BOARD_CENTER_M,
            INITIAL_SPEAKER_Z_M,
            BOARD_CENTER_M,
            BOARD_CENTER_M,
            INITIAL_SPEAKER_Z_M,
        ],
        dtype=np.float64,
    )


INITIAL_ROLL_CANDIDATES_RAD = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]


# ── SRP-PHAT beamforming ────────────────────────────────────────────────────

SRP_UPSAMPLE_FACTOR = 4
"""GCC-PHAT functions are band-limited-interpolated by this factor for SRP lookups."""


@dataclass
class GccPhatFunctions:
    """GCC-PHAT cross-correlations for all mic pairs, cropped to physical lags."""

    lags_s: np.ndarray
    """Uniformly spaced lag axis, shape (n_lags,)."""
    values: np.ndarray
    """Correlation values, shape (n_pairs, n_lags)."""


def compute_gcc_phat_functions(
    multichannel_audio: np.ndarray,
    chirp_sample_index: int,
    mic_pairs: list[tuple[int, int]],
    sample_rate_hz: int,
    max_delay_s: float,
) -> GccPhatFunctions:
    """Compute interpolated GCC-PHAT functions for every mic pair around a chirp.

    Uses the same window and sign convention as compute_tdoa_matrix: a peak at
    positive lag means mic a hears the chirp after mic b.
    """
    start, end = chirp_window_bounds(
        chirp_sample_index, multichannel_audio.shape[0], sample_rate_hz
    )
    window = multichannel_audio[start:end].astype(np.float64)
    n_fft = 1 << (2 * window.shape[0] - 2).bit_length()

    spectra = np.fft.rfft(window, n=n_fft, axis=0)
    pair_a = np.array([mic_a for mic_a, _ in mic_pairs])
    pair_b = np.array([mic_b for _, mic_b in mic_pairs])
    cross_spectra = spectra[:, pair_a] * np.conj(spectra[:, pair_b])
    cross_spectra /= np.abs(cross_spectra) + 1e-10

    num_interpolated = n_fft * SRP_UPSAMPLE_FACTOR
    gcc = np.fft.irfft(cross_spectra, n=num_interpolated, axis=0) * SRP_UPSAMPLE_FACTOR

    interpolated_rate_hz = sample_rate_hz * SRP_UPSAMPLE_FACTOR
    max_lag = int(np.ceil(max_delay_s * interpolated_rate_hz)) + 2
    lag_indices = np.arange(-max_lag, max_lag + 1)
    return GccPhatFunctions(
        lags_s=lag_indices / interpolated_rate_hz,
        values=gcc[lag_indices % num_interpolated].T,
    )


def srp_phat_power(
    gcc_functions: GccPhatFunctions,
    points_mic: np.ndarray,
    mic_positions: np.ndarray,
    mic_pairs: list[tuple[int, int]],
) -> np.ndarray:
    """Steered response power (mean GCC-PHAT at predicted lags) for points in the mic frame.

    points_mic has shape (n_points, 3); returns shape (n_points,).
    """
    pair_a = np.array([mic_a for mic_a, _ in mic_pairs])
    pair_b = np.array([mic_b for _, mic_b in mic_pairs])
    distances = np.linalg.norm(points_mic[:, None, :] - mic_positions[None, :, :], axis=2)
    predicted_tdoa = (distances[:, pair_a] - distances[:, pair_b]) / SPEED_OF_SOUND_M_S

    lag_step_s = gcc_functions.lags_s[1] - gcc_functions.lags_s[0]
    num_lags = gcc_functions.lags_s.shape[0]
    fractional_index = (predicted_tdoa - gcc_functions.lags_s[0]) / lag_step_s
    lower_index = np.clip(np.floor(fractional_index).astype(int), 0, num_lags - 2)
    upper_weight = np.clip(fractional_index - lower_index, 0.0, 1.0)

    pair_index = np.arange(len(mic_pairs))[None, :]
    interpolated = (1.0 - upper_weight) * gcc_functions.values[
        pair_index, lower_index
    ] + upper_weight * gcc_functions.values[pair_index, lower_index + 1]
    return interpolated.mean(axis=1)


def pixels_to_board_plane(
    pixels: np.ndarray,
    camera_T_board: np.ndarray,
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
) -> np.ndarray:
    """Intersect camera rays through pixels with the board plane.

    Returns camera-frame points of shape (n_pixels, 3); NaN where the ray
    doesn't hit the plane in front of the camera.
    """
    normalized = cv2.undistortPoints(
        pixels.reshape(-1, 1, 2).astype(np.float64), camera_matrix, distortion_coefficients
    ).reshape(-1, 2)
    rays = np.column_stack([normalized, np.ones(len(normalized))])

    plane_normal = camera_T_board[:3, 2]
    plane_origin = camera_T_board[:3, 3]
    denominator = rays @ plane_normal
    with np.errstate(divide="ignore", invalid="ignore"):
        ray_scale = (plane_origin @ plane_normal) / denominator
    ray_scale[(np.abs(denominator) < 1e-9) | (ray_scale <= 0)] = np.nan
    return rays * ray_scale[:, None]


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to points of shape (n, 3)."""
    return points @ transform[:3, :3].T + transform[:3, 3]


# ── Triage page ─────────────────────────────────────────────────────────────

SPEAKER_COLORS_BGR = [
    (255, 100, 0),  # Speaker 0: blue
    (0, 0, 255),  # Speaker 1: red
]
SPEAKER_COLORS_CSS = ["#0064ff", "#ff0000"]
BOARD_COLOR_BGR = (0, 200, 0)
BEAMFORMING_PEAK_COLOR_BGR = (0, 255, 255)
MARKER_RADIUS_PX = 14
MARKER_THICKNESS_PX = 3
BOARD_CORNER_RADIUS_PX = 3
BEAMFORMING_PEAK_RADIUS_PX = 7

SRP_GRID_STEP_PX = 16
"""Pixel spacing of the coarse SRP-PHAT map."""
SRP_REFINE_STEP_PX = 2
"""Pixel spacing of the local grid used to refine the SRP-PHAT peak."""
HEATMAP_MAX_ALPHA = 0.65
SPEED_FRAME_OFFSET = 2
"""Frames on either side of the chirp frame used to estimate speaker speed."""
TRIAGE_JPEG_QUALITY = 85


@dataclass
class ChirpTriage:
    """Per-chirp beamforming-vs-model comparison for the triage page."""

    observation_index: int
    speaker_id: int
    time_s: float
    frame_index: int
    detection_peak: float
    tdoa_rms_us: float
    board_distance_m: float
    speaker_speed_m_s: float | None
    speaker_in_frame: bool
    pixel_error: float
    angular_error_deg: float
    image_filename: str


def _read_frame(video_capture: cv2.VideoCapture, frame_index: int) -> np.ndarray | None:
    video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = video_capture.read()
    return frame if ret else None


def estimate_speaker_speed(
    video_capture: cv2.VideoCapture,
    observation: ChirpObservation,
    speaker_position_board: np.ndarray,
    frame_timestamps: dict[int, float],
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
) -> float | None:
    """Estimate how fast the speaker moved (m/s) around the chirp frame."""
    speaker_cam_positions: list[np.ndarray] = []
    timestamps: list[float] = []
    for frame_index in (
        observation.frame_index - SPEED_FRAME_OFFSET,
        observation.frame_index + SPEED_FRAME_OFFSET,
    ):
        frame = _read_frame(video_capture, frame_index)
        if frame is None or frame_index not in frame_timestamps:
            return None
        camera_T_board = estimate_board_pose(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), camera_matrix, distortion_coefficients
        )
        if camera_T_board is None:
            return None
        speaker_cam_positions.append(
            transform_points(camera_T_board, speaker_position_board[None])[0]
        )
        timestamps.append(frame_timestamps[frame_index])
    elapsed_s = timestamps[1] - timestamps[0]
    if elapsed_s <= 0:
        return None
    return float(np.linalg.norm(speaker_cam_positions[1] - speaker_cam_positions[0]) / elapsed_s)


def render_triage_frame(
    frame: np.ndarray,
    srp_map: np.ndarray,
    observation: ChirpObservation,
    speaker_pixel: np.ndarray,
    peak_pixel: np.ndarray,
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
) -> np.ndarray:
    """Overlay the SRP-PHAT heatmap, board corners, fitted speaker, and beamforming peak."""
    frame_height, frame_width = frame.shape[:2]
    finite = np.isfinite(srp_map)
    map_min = float(srp_map[finite].min())
    map_max = float(srp_map[finite].max())
    normalized_map = np.where(finite, (srp_map - map_min) / max(map_max - map_min, 1e-12), 0.0)
    normalized_full = cv2.resize(
        normalized_map.astype(np.float32),
        (frame_width, frame_height),
        interpolation=cv2.INTER_LINEAR,
    )
    heatmap_colors = cv2.applyColorMap(
        (np.clip(normalized_full, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO
    ).astype(np.float32)
    alpha = (HEATMAP_MAX_ALPHA * normalized_full**2)[:, :, None]
    canvas = (frame.astype(np.float32) * (1.0 - alpha) + heatmap_colors * alpha).astype(np.uint8)

    rvec, _ = cv2.Rodrigues(observation.camera_T_board[:3, :3])
    board_corners, _ = cv2.projectPoints(
        TAG_CORNER_POINTS.reshape(-1, 3).astype(np.float64),
        rvec,
        observation.camera_T_board[:3, 3],
        camera_matrix,
        distortion_coefficients,
    )
    for corner in board_corners.reshape(-1, 2):
        if np.all(np.isfinite(corner)):
            cv2.circle(
                canvas,
                (int(round(corner[0])), int(round(corner[1]))),
                BOARD_CORNER_RADIUS_PX,
                BOARD_COLOR_BGR,
                -1,
            )

    speaker_center = (int(round(speaker_pixel[0])), int(round(speaker_pixel[1])))
    peak_center = (int(round(peak_pixel[0])), int(round(peak_pixel[1])))
    speaker_color = SPEAKER_COLORS_BGR[observation.speaker_id]

    cv2.line(canvas, speaker_center, peak_center, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(
        canvas, speaker_center, MARKER_RADIUS_PX, speaker_color, MARKER_THICKNESS_PX, cv2.LINE_AA
    )
    cv2.putText(
        canvas,
        f"S{observation.speaker_id}",
        (speaker_center[0] + MARKER_RADIUS_PX + 4, speaker_center[1] + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        speaker_color,
        2,
        cv2.LINE_AA,
    )
    cv2.circle(canvas, peak_center, BEAMFORMING_PEAK_RADIUS_PX + 2, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(
        canvas, peak_center, BEAMFORMING_PEAK_RADIUS_PX, BEAMFORMING_PEAK_COLOR_BGR, -1, cv2.LINE_AA
    )
    return canvas


def compute_chirp_triage(
    observation: ChirpObservation,
    frame: np.ndarray,
    gcc_functions: GccPhatFunctions,
    mic_origin_T_camera: np.ndarray,
    speaker_position_board: np.ndarray,
    mic_positions: np.ndarray,
    mic_pairs: list[tuple[int, int]],
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the SRP-PHAT map over the image and locate its peak.

    Returns (srp_map, speaker_pixel, peak_pixel, peak_point_mic).
    """
    frame_height, frame_width = frame.shape[:2]

    def srp_at_pixels(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points_cam = pixels_to_board_plane(
            pixels, observation.camera_T_board, camera_matrix, distortion_coefficients
        )
        valid = np.all(np.isfinite(points_cam), axis=1)
        points_mic = np.full_like(points_cam, np.nan)
        points_mic[valid] = transform_points(mic_origin_T_camera, points_cam[valid])
        power = np.full(len(pixels), np.nan)
        power[valid] = srp_phat_power(gcc_functions, points_mic[valid], mic_positions, mic_pairs)
        return power, points_mic

    grid_x = np.arange(SRP_GRID_STEP_PX / 2, frame_width, SRP_GRID_STEP_PX)
    grid_y = np.arange(SRP_GRID_STEP_PX / 2, frame_height, SRP_GRID_STEP_PX)
    mesh_x, mesh_y = np.meshgrid(grid_x, grid_y)
    coarse_pixels = np.column_stack([mesh_x.ravel(), mesh_y.ravel()])
    coarse_power, _ = srp_at_pixels(coarse_pixels)
    srp_map = coarse_power.reshape(mesh_x.shape)

    coarse_peak = coarse_pixels[int(np.nanargmax(coarse_power))]
    refine_offsets = np.arange(-SRP_GRID_STEP_PX, SRP_GRID_STEP_PX + 1, SRP_REFINE_STEP_PX)
    refine_x, refine_y = np.meshgrid(
        coarse_peak[0] + refine_offsets, coarse_peak[1] + refine_offsets
    )
    refine_pixels = np.column_stack([refine_x.ravel(), refine_y.ravel()])
    refine_power, refine_points_mic = srp_at_pixels(refine_pixels)
    best_refined = int(np.nanargmax(refine_power))

    speaker_cam = transform_points(observation.camera_T_board, speaker_position_board[None])
    speaker_pixel, _ = cv2.projectPoints(
        speaker_cam.reshape(1, 1, 3),
        np.zeros((3, 1)),
        np.zeros((3, 1)),
        camera_matrix,
        distortion_coefficients,
    )
    return (
        srp_map,
        speaker_pixel.reshape(2),
        refine_pixels[best_refined],
        refine_points_mic[best_refined],
    )


TRIAGE_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Extrinsic triage — __SESSION__</title>
<style>
  body { font-family: -apple-system, system-ui, sans-serif; margin: 20px; background: #111; color: #ddd; }
  h1 { font-size: 20px; margin: 0 0 8px; }
  .summary { display: flex; gap: 32px; flex-wrap: wrap; font-size: 13px; margin-bottom: 12px; }
  .summary pre { margin: 0; font-size: 12px; color: #bbb; }
  .legend { font-size: 13px; color: #aaa; margin-bottom: 12px; }
  .legend span { margin-right: 18px; }
  .controls { margin-bottom: 16px; font-size: 13px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(480px, 1fr)); gap: 14px; }
  .card { background: #1c1c1c; border-radius: 6px; overflow: hidden; }
  .card img { width: 100%; display: block; }
  .meta { padding: 8px 10px; font-size: 12px; line-height: 1.6; }
  .meta .title { font-size: 13px; font-weight: 600; }
  .badge { display: inline-block; padding: 0 6px; border-radius: 4px; font-weight: 600; color: #111; }
  .good { background: #5c5; } .warn { background: #fc4; } .bad { background: #f66; }
  .dim { color: #888; }
</style>
</head>
<body>
<h1>Extrinsic calibration triage — __SESSION__</h1>
<div class="summary">
  <div><b>mic_origin_T_camera_origin</b><pre>__TRANSFORM__</pre></div>
  <div>__SUMMARY__</div>
</div>
<div class="legend">
  <span style="color:#0c0">● board corners (detected pose)</span>
  <span style="color:#0064ff">◯ S0</span><span style="color:#f00">◯ S1</span> fitted speaker
  <span style="color:#ff0">● SRP-PHAT peak</span>
  <span>heatmap: SRP-PHAT power on the board plane, through the fitted transform</span>
</div>
<div class="controls">
  Sort by
  <select id="sort">
    <option value="time">time</option>
    <option value="angular_error_deg">angular error ↓</option>
    <option value="tdoa_rms_us">TDOA RMS ↓</option>
    <option value="speaker_speed_m_s">speaker speed ↓</option>
    <option value="detection_peak">detection peak ↑</option>
  </select>
</div>
<div class="grid" id="grid"></div>
<script>
const chirps = __DATA__;
const speakerColors = __SPEAKER_COLORS__;
function badgeClass(deg) { return deg < 2 ? "good" : deg < 5 ? "warn" : "bad"; }
function fmt(value, digits, suffix) {
  return value === null ? '<span class="dim">n/a</span>' : value.toFixed(digits) + suffix;
}
function render() {
  const key = document.getElementById("sort").value;
  const sorted = [...chirps].sort((a, b) => {
    if (key === "time") return a.time_s - b.time_s;
    if (key === "detection_peak") return a.detection_peak - b.detection_peak;
    return (b[key] ?? -1) - (a[key] ?? -1);
  });
  document.getElementById("grid").innerHTML = sorted.map(c => `
    <div class="card">
      <a href="${c.image_filename}" target="_blank"><img src="${c.image_filename}" loading="lazy"></a>
      <div class="meta">
        <div class="title">#${c.observation_index}
          · <span style="color:${speakerColors[c.speaker_id]}">S${c.speaker_id}</span>
          · t=${c.time_s.toFixed(2)} s · frame ${c.frame_index}</div>
        <div>peak↔speaker: <span class="badge ${badgeClass(c.angular_error_deg)}">
          ${c.angular_error_deg.toFixed(1)}°</span> (${c.pixel_error.toFixed(0)} px)
          · TDOA RMS ${c.tdoa_rms_us.toFixed(1)} µs
          ${c.speaker_in_frame ? "" : '<span class="badge warn">speaker off-screen</span>'}</div>
        <div>board ${c.board_distance_m.toFixed(2)} m · speaker speed ${fmt(c.speaker_speed_m_s, 2, " m/s")}
          · detection peak ${c.detection_peak.toFixed(2)}</div>
      </div>
    </div>`).join("");
}
document.getElementById("sort").addEventListener("change", render);
render();
</script>
</body>
</html>
"""


def write_triage_page(
    session: SessionFiles,
    observations: list[ChirpObservation],
    mic_origin_T_camera: np.ndarray,
    speaker_positions: list[np.ndarray],
    per_observation_tdoa_rms_s: np.ndarray,
    rms_tdoa_s: float,
    audio_data: np.ndarray,
    sample_rate: int,
    sync: SyncData,
    mic_positions: np.ndarray,
    mic_pairs: list[tuple[int, int]],
    max_mic_distance_m: float,
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
) -> Path:
    """Write an HTML grid of chirp frames with SRP-PHAT and fitted-speaker overlays."""
    output_dir = session.session_dir / "extrinsic_triage"
    output_dir.mkdir(exist_ok=True)
    for stale_image in output_dir.glob("chirp_*.jpg"):
        stale_image.unlink()

    frame_timestamps = {
        int(frame_index): float(timestamp) for frame_index, timestamp in sync.frame_timestamps
    }
    max_delay_s = max_mic_distance_m / SPEED_OF_SOUND_M_S
    video_capture = cv2.VideoCapture(str(session.video))
    triage_rows: list[ChirpTriage] = []

    for observation_index, observation in enumerate(observations):
        frame = _read_frame(video_capture, observation.frame_index)
        if frame is None:
            continue
        speaker_position_board = speaker_positions[observation.speaker_id]
        gcc_functions = compute_gcc_phat_functions(
            audio_data, observation.sample_index, mic_pairs, sample_rate, max_delay_s
        )
        srp_map, speaker_pixel, peak_pixel, peak_point_mic = compute_chirp_triage(
            observation,
            frame,
            gcc_functions,
            mic_origin_T_camera,
            speaker_position_board,
            mic_positions,
            mic_pairs,
            camera_matrix,
            distortion_coefficients,
        )

        speaker_cam = transform_points(observation.camera_T_board, speaker_position_board[None])[0]
        speaker_mic = transform_points(mic_origin_T_camera, speaker_cam[None])[0]
        cosine = float(
            np.dot(speaker_mic, peak_point_mic)
            / (np.linalg.norm(speaker_mic) * np.linalg.norm(peak_point_mic))
        )
        angular_error_deg = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

        speaker_speed = estimate_speaker_speed(
            video_capture,
            observation,
            speaker_position_board,
            frame_timestamps,
            camera_matrix,
            distortion_coefficients,
        )

        image_filename = f"chirp_{observation_index:03d}_frame{observation.frame_index:05d}.jpg"
        canvas = render_triage_frame(
            frame,
            srp_map,
            observation,
            speaker_pixel,
            peak_pixel,
            camera_matrix,
            distortion_coefficients,
        )
        cv2.imwrite(
            str(output_dir / image_filename),
            canvas,
            [cv2.IMWRITE_JPEG_QUALITY, TRIAGE_JPEG_QUALITY],
        )

        triage_rows.append(
            ChirpTriage(
                observation_index=observation_index,
                speaker_id=observation.speaker_id,
                time_s=observation.sample_index / sample_rate,
                frame_index=observation.frame_index,
                detection_peak=observation.detection_peak,
                tdoa_rms_us=float(per_observation_tdoa_rms_s[observation_index] * 1e6),
                board_distance_m=float(np.linalg.norm(observation.camera_T_board[:3, 3])),
                speaker_speed_m_s=speaker_speed,
                speaker_in_frame=bool(
                    0 <= speaker_pixel[0] < frame.shape[1]
                    and 0 <= speaker_pixel[1] < frame.shape[0]
                ),
                pixel_error=float(np.linalg.norm(speaker_pixel - peak_pixel)),
                angular_error_deg=angular_error_deg,
                image_filename=image_filename,
            )
        )
        print(
            f"  #{observation_index}: S{observation.speaker_id} "
            f"peak↔speaker {angular_error_deg:.1f}° ({triage_rows[-1].pixel_error:.0f} px)"
        )

    video_capture.release()

    angular_errors = np.array([row.angular_error_deg for row in triage_rows])
    pixel_errors = np.array([row.pixel_error for row in triage_rows])
    rotation_angle_deg = float(
        np.degrees(
            np.arccos(np.clip((np.trace(mic_origin_T_camera[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))
        )
    )
    summary_lines = [
        f"<b>Chirps:</b> {len(triage_rows)}",
        f"<b>RMS TDOA residual:</b> {rms_tdoa_s * 1e6:.1f} µs",
        f"<b>Translation:</b> {np.linalg.norm(mic_origin_T_camera[:3, 3]) * 100:.1f} cm"
        f" · <b>rotation angle:</b> {rotation_angle_deg:.1f}°",
        *[
            f"<b>Speaker {index} (board):</b> "
            f"[{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}] m"
            for index, position in enumerate(speaker_positions)
        ],
        f"<b>Peak↔speaker angle:</b> median {np.median(angular_errors):.1f}°,"
        f" p90 {np.percentile(angular_errors, 90):.1f}°, max {angular_errors.max():.1f}°",
        f"<b>Peak↔speaker pixels:</b> median {np.median(pixel_errors):.0f} px,"
        f" p90 {np.percentile(pixel_errors, 90):.0f} px",
    ]
    data = [
        {
            "observation_index": row.observation_index,
            "speaker_id": row.speaker_id,
            "time_s": row.time_s,
            "frame_index": row.frame_index,
            "detection_peak": row.detection_peak,
            "tdoa_rms_us": row.tdoa_rms_us,
            "board_distance_m": row.board_distance_m,
            "speaker_speed_m_s": row.speaker_speed_m_s,
            "speaker_in_frame": row.speaker_in_frame,
            "pixel_error": row.pixel_error,
            "angular_error_deg": row.angular_error_deg,
            "image_filename": row.image_filename,
        }
        for row in triage_rows
    ]
    page = (
        TRIAGE_HTML_TEMPLATE.replace("__SESSION__", html.escape(session.session_dir.name))
        .replace("__TRANSFORM__", html.escape(np.array2string(mic_origin_T_camera, precision=4)))
        .replace("__SUMMARY__", "<br>".join(summary_lines))
        .replace("__DATA__", json.dumps(data))
        .replace("__SPEAKER_COLORS__", json.dumps(SPEAKER_COLORS_CSS))
    )
    output_path = output_dir / "index.html"
    output_path.write_text(page)
    return output_path


# ── Main pipeline ───────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate mic-camera extrinsic transform from recorded chirps and AprilTags."
    )
    parser.add_argument("session_dir", type=Path, help="Path to recording session directory")
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Write an HTML triage page (<session>/extrinsic_triage/index.html) of chirp frames "
        "with SRP-PHAT heatmaps, beamforming peaks, and fitted speaker positions",
    )
    args = parser.parse_args()

    session = SessionFiles(args.session_dir)

    print("Loading mic geometry...")
    mic_positions = load_mic_positions()
    mic_pairs = list(itertools.combinations(range(len(mic_positions)), 2))
    max_mic_distance = max(
        float(np.linalg.norm(mic_positions[i] - mic_positions[j])) for i, j in mic_pairs
    )

    print("Loading camera calibration...")
    calibration = CalibrationResult.load()
    camera_matrix, distortion_coefficients = calibration.get_opencv_params()

    print("Loading audio...")
    with h5py.File(session.audio, "r") as f:
        time_data = f["time_data"]
        audio_data = time_data[:]
        sample_rate = int(time_data.attrs["sample_freq"])

    print("Parsing sync data...")
    sync = parse_sync_csv(session.sync)

    # Step 1: Detect chirps in mono audio
    print("Detecting chirps...")
    mono_audio = audio_data.mean(axis=1)
    chirp_detections = detect_chirps(mono_audio, sample_rate_hz=sample_rate)
    print(f"  Found {len(chirp_detections)} chirps")

    # Step 2: Compute TDOAs and match each chirp to a video frame with board pose
    print("Computing TDOAs and detecting board poses...")
    observations: list[ChirpObservation] = []

    video_capture = cv2.VideoCapture(str(session.video))

    for detection in chirp_detections:
        tdoa_values, tdoa_qualities = compute_tdoa_matrix(
            audio_data, detection.sample_index, mic_pairs, sample_rate, max_mic_distance
        )

        frame_idx = audio_sample_to_frame_index(detection.sample_index, sync)
        if frame_idx is None:
            continue

        video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = video_capture.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        camera_T_board = estimate_board_pose(gray, camera_matrix, distortion_coefficients)
        if camera_T_board is None:
            continue

        observations.append(
            ChirpObservation(
                speaker_id=detection.speaker_id,
                sample_index=detection.sample_index,
                detection_peak=detection.peak_value,
                frame_index=frame_idx,
                tdoa_values=tdoa_values,
                tdoa_qualities=tdoa_qualities,
                camera_T_board=camera_T_board,
            )
        )
        print(
            f"  Chirp {len(observations)}: speaker={detection.speaker_id}, "
            f"frame={frame_idx}, peak={detection.peak_value:.3f}"
        )

    video_capture.release()
    print(f"  {len(observations)} valid observations (of {len(chirp_detections)} chirps)")

    if len(observations) < 3:
        print("ERROR: Need at least 3 valid chirp observations for calibration.")
        return

    # Step 3: Joint optimization
    print("\nOptimizing transform and speaker positions...")
    result = None
    for initial_roll_rad in INITIAL_ROLL_CANDIDATES_RAD:
        candidate = least_squares(
            compute_residuals,
            build_initial_state(initial_roll_rad),
            args=(observations, mic_positions, mic_pairs),
            loss="huber",
            f_scale=2e-5,
        )
        print(f"  initial roll {np.degrees(initial_roll_rad):5.0f}°: cost={candidate.cost:.4e}")
        if result is None or candidate.cost < result.cost:
            result = candidate
    assert result is not None

    # Step 4: Extract and report results
    final_state = result.x
    mic_origin_T_camera = state_to_transform(final_state)
    speaker_positions = state_to_speaker_positions(final_state)

    final_residuals = compute_residuals(final_state, observations, mic_positions, mic_pairs)
    rms_tdoa = float(np.sqrt(np.mean(final_residuals**2)))

    print(f"\n{'=' * 60}")
    print("Extrinsic Calibration Result")
    print(f"{'=' * 60}")
    print(f"\nmic_origin_T_camera_origin:\n{mic_origin_T_camera}")
    for speaker_idx, speaker_position in enumerate(speaker_positions):
        print(
            f"\nSpeaker {speaker_idx} (board frame): "
            f"[{speaker_position[0]:.4f}, {speaker_position[1]:.4f}, "
            f"{speaker_position[2]:.4f}] m"
        )
    print(
        f"\nRMS TDOA residual: {rms_tdoa * 1e6:.1f} μs "
        f"({rms_tdoa * SPEED_OF_SOUND_M_S * 1e3:.2f} mm equivalent)"
    )
    print(f"Chirps used: {len(observations)}")
    print(f"Optimizer: {result.message}")

    # Save
    extrinsic_result = ExtrinsicCalibrationResult(
        mic_origin_T_camera_origin=mic_origin_T_camera.tolist(),
        speaker_positions=[SpeakerPosition.from_array(sp) for sp in speaker_positions],
        rms_tdoa_residual_seconds=rms_tdoa,
        num_chirps_used=len(observations),
    )
    extrinsic_result.save()
    print(f"\nSaved to {EXTRINSIC_CALIBRATION_YAML_PATH}")

    if args.visualize:
        print("\nGenerating triage page...")
        per_observation_tdoa_rms = np.sqrt(
            np.mean(final_residuals.reshape(len(observations), len(mic_pairs)) ** 2, axis=1)
        )
        output_path = write_triage_page(
            session,
            observations,
            mic_origin_T_camera,
            speaker_positions,
            per_observation_tdoa_rms,
            rms_tdoa,
            audio_data,
            sample_rate,
            sync,
            mic_positions,
            mic_pairs,
            max_mic_distance,
            camera_matrix,
            distortion_coefficients,
        )
        print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
