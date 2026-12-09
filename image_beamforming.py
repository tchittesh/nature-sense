"""Beamforming onto the camera image using the intrinsic and mic↔camera extrinsic calibrations.

Each grid cell is a camera pixel. Its ray is back-projected through the camera
intrinsics (with distortion), a point is placed on that ray at a chosen focus
distance, and the point is transformed into the mic frame with
mic_origin_T_camera_origin. Steering the array at those points gives a map that
lines up with the video frame by construction.

Two methods share one cross-spectral matrix (CSM) estimated over the selected
time window and frequency band:

- Delay-and-sum: conventional frequency-domain beamformer, P = wᴴ C w, in dB.
  Measures acoustic power, so louder sources make brighter peaks.
- SRP-PHAT: off-diagonal CSM entries normalised to unit magnitude (phase
  transform), steered and summed. Measures inter-channel agreement; sharper
  sidelobe behaviour, but no level information.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from xml.etree import ElementTree

import cv2
import numpy as np
from scipy import signal as sp_signal

from calibration_types import CalibrationResult, ExtrinsicCalibrationResult
from constants import MIC_GEOMETRY_PATH, SPEED_OF_SOUND_M_S

BeamformingMethod = Literal["das", "srp_phat"]

IMAGE_GRID_STEP_PX = 15
"""Pixel spacing of the image-space beamforming grid (divides 1920×1080 exactly)."""

CSM_SEGMENT_SAMPLES = 1024
"""STFT segment length used to estimate the cross-spectral matrix."""

DAS_DISPLAY_RANGE_DB = 10.0
"""Delay-and-sum maps are displayed over this many dB below their peak."""


def load_mic_positions() -> np.ndarray:
    """Load UMA-16 microphone positions from the XML geometry file.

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


@dataclass
class ImageGrid:
    """Image-space beamforming grid and its steering points in the mic frame."""

    pixels: np.ndarray
    """Pixel centers (x, y) in calibration-image coordinates, shape (rows * cols, 2)."""
    points_mic: np.ndarray
    """Steering points in the mic frame, shape (rows * cols, 3)."""
    rows: int
    cols: int
    image_width: int
    image_height: int


def build_image_grid(
    camera: CalibrationResult,
    extrinsic: ExtrinsicCalibrationResult,
    focus_distance_m: float,
    step_px: int = IMAGE_GRID_STEP_PX,
) -> ImageGrid:
    """Back-project a pixel grid to points at focus_distance_m and express them in the mic frame."""
    image_width = camera.image_size.width
    image_height = camera.image_size.height
    column_centers = np.arange(step_px / 2, image_width, step_px)
    row_centers = np.arange(step_px / 2, image_height, step_px)
    mesh_x, mesh_y = np.meshgrid(column_centers, row_centers)
    pixels = np.column_stack([mesh_x.ravel(), mesh_y.ravel()])

    camera_matrix, distortion_coefficients = camera.get_opencv_params()
    normalized = cv2.undistortPoints(
        pixels.reshape(-1, 1, 2).astype(np.float64), camera_matrix, distortion_coefficients
    ).reshape(-1, 2)
    rays = np.column_stack([normalized, np.ones(len(normalized))])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    points_camera = rays * focus_distance_m

    mic_origin_T_camera = extrinsic.get_transform_matrix()
    points_mic = points_camera @ mic_origin_T_camera[:3, :3].T + mic_origin_T_camera[:3, 3]
    return ImageGrid(
        pixels=pixels,
        points_mic=points_mic,
        rows=len(row_centers),
        cols=len(column_centers),
        image_width=image_width,
        image_height=image_height,
    )


def cross_spectral_matrix(
    audio_segment: np.ndarray,
    sample_rate_hz: float,
    f_low_hz: float,
    f_high_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Welch-style CSM over the segment for STFT bins in [f_low_hz, f_high_hz].

    audio_segment has shape (n_samples, n_channels). Returns (frequencies,
    csm) with csm[f, a, b] = mean over frames of X_a(f) · conj(X_b(f)).
    """
    segment_samples = min(CSM_SEGMENT_SAMPLES, audio_segment.shape[0])
    frequencies, _, spectra = sp_signal.stft(
        audio_segment.T.astype(np.float64),
        fs=sample_rate_hz,
        window="hann",
        nperseg=segment_samples,
        noverlap=segment_samples // 2,
        boundary=None,
        padded=False,
    )
    in_band = (frequencies >= f_low_hz) & (frequencies <= f_high_hz) & (frequencies > 0)
    if not np.any(in_band):
        nearest = int(np.argmin(np.abs(frequencies - np.sqrt(max(f_low_hz, 1.0) * f_high_hz))))
        in_band[max(nearest, 1)] = True
    band_spectra = spectra[:, in_band, :]  # (channels, freqs, frames)
    csm = np.einsum("aft,bft->fab", band_spectra, np.conj(band_spectra)) / band_spectra.shape[2]
    return frequencies[in_band], csm


def steering_vectors(
    frequencies: np.ndarray, points_mic: np.ndarray, mic_positions: np.ndarray
) -> np.ndarray:
    """Phase-only steering vectors exp(-2πi f τ), shape (n_freqs, n_points, n_mics).

    Precompute these when beamforming many segments with the same STFT bins
    and grid (e.g. reprocess.py); pass them to beamform_map(steering=...).
    """
    delays_s = (
        np.linalg.norm(points_mic[:, None, :] - mic_positions[None, :, :], axis=2)
        / SPEED_OF_SOUND_M_S
    )
    return np.exp(-2j * np.pi * frequencies[:, None, None] * delays_s[None, :, :])


def beamform_map(
    csm: np.ndarray,
    frequencies: np.ndarray,
    points_mic: np.ndarray,
    mic_positions: np.ndarray,
    method: BeamformingMethod,
    steering: np.ndarray | None = None,
) -> np.ndarray:
    """Steered response at each point, summed over frequency. Returns shape (n_points,).

    Delay-and-sum returns power (wᴴ C w with w = steering / n_mics); SRP-PHAT
    returns the sum of phase-transformed cross-spectra over all mic pairs.
    steering, if given, must come from steering_vectors(frequencies, points_mic, mic_positions).
    """
    num_mics = mic_positions.shape[0]
    if method == "srp_phat":
        magnitude = np.abs(csm)
        weighted_csm = np.where(magnitude > 0, csm / np.maximum(magnitude, 1e-30), 0.0)
        weighted_csm[:, np.arange(num_mics), np.arange(num_mics)] = 0.0
        scale = 1.0
    else:
        weighted_csm = csm
        scale = 1.0 / num_mics**2

    delays_s = None
    if steering is None:
        delays_s = (
            np.linalg.norm(points_mic[:, None, :] - mic_positions[None, :, :], axis=2)
            / SPEED_OF_SOUND_M_S
        )
    response = np.zeros(points_mic.shape[0])
    for frequency_index, frequency_hz in enumerate(frequencies):
        if steering is not None:
            bin_steering = steering[frequency_index]
        else:
            assert delays_s is not None
            bin_steering = np.exp(-2j * np.pi * frequency_hz * delays_s)
        projected = bin_steering @ weighted_csm[frequency_index].T
        response += np.real(np.sum(np.conj(bin_steering) * projected, axis=1))
    return response * scale


@dataclass
class ImageBeamformingResult:
    """Beamforming map on the image grid plus display-ready intensities."""

    intensity: np.ndarray
    """Display intensity in [0, 1], shape (rows, cols)."""
    peak_pixel: tuple[float, float]
    """Peak location (x, y) in calibration-image pixels."""
    peak_value: float
    """Peak value: dB for delay-and-sum, unitless agreement for SRP-PHAT."""
    units: str


def image_result_from_response(
    response: np.ndarray, grid: ImageGrid, method: BeamformingMethod, num_mics: int, num_bins: int
) -> ImageBeamformingResult:
    """Turn a beamform_map() response into display intensities and a peak.

    SRP-PHAT: intensity = response / peak, peak value = agreement (response
    over its maximum possible value n·(n−1)·bins). Delay-and-sum: intensity
    spans DAS_DISPLAY_RANGE_DB below the peak, peak value in dB.
    """
    peak_index = int(np.argmax(response))
    peak_x, peak_y = grid.pixels[peak_index]
    if method == "srp_phat":
        intensity = np.clip(response / max(response[peak_index], 1e-30), 0.0, 1.0)
        peak_value = float(response[peak_index] / (num_mics * (num_mics - 1) * num_bins))
        units = "agreement (0–1)"
    else:
        level_db = 10.0 * np.log10(np.maximum(response, 1e-30))
        intensity = np.clip(
            1.0 + (level_db - level_db[peak_index]) / DAS_DISPLAY_RANGE_DB, 0.0, 1.0
        )
        peak_value = float(level_db[peak_index])
        units = "dB"
    return ImageBeamformingResult(
        intensity=intensity.reshape(grid.rows, grid.cols),
        peak_pixel=(float(peak_x), float(peak_y)),
        peak_value=peak_value,
        units=units,
    )


def beamform_onto_image(
    audio_segment: np.ndarray,
    sample_rate_hz: float,
    f_low_hz: float,
    f_high_hz: float,
    grid: ImageGrid,
    mic_positions: np.ndarray,
    method: BeamformingMethod,
    steering: np.ndarray | None = None,
) -> ImageBeamformingResult:
    """Run delay-and-sum or SRP-PHAT over a time-frequency selection onto the image grid."""
    frequencies, csm = cross_spectral_matrix(audio_segment, sample_rate_hz, f_low_hz, f_high_hz)
    response = beamform_map(
        csm, frequencies, grid.points_mic, mic_positions, method, steering=steering
    )
    return image_result_from_response(
        response, grid, method, mic_positions.shape[0], len(frequencies)
    )
