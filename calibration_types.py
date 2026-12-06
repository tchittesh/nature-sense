"""Utilities for camera calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from constants import CALIBRATION_YAML_PATH, EXTRINSIC_CALIBRATION_YAML_PATH


@dataclass
class CameraMatrix:
    """Camera intrinsic matrix parameters."""

    fx: float
    fy: float
    cx: float
    cy: float

    def to_matrix(self) -> np.ndarray:
        """Convert to OpenCV camera matrix format."""
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> CameraMatrix:
        """Create from OpenCV camera matrix."""
        return cls(
            fx=float(matrix[0, 0]),
            fy=float(matrix[1, 1]),
            cx=float(matrix[0, 2]),
            cy=float(matrix[1, 2]),
        )


@dataclass
class ImageSize:
    """Image dimensions in pixels."""

    width: int
    height: int


@dataclass
class DistortionCoefficients:
    """Lens distortion coefficients (Brown-Conrady model)."""

    k1: float
    k2: float
    p1: float
    p2: float
    k3: float

    def to_array(self) -> np.ndarray:
        """Convert to OpenCV distortion coefficients format."""
        return np.array([[self.k1, self.k2, self.p1, self.p2, self.k3]], dtype=np.float64)

    @classmethod
    def from_array(cls, dist: np.ndarray) -> DistortionCoefficients:
        """Create from OpenCV distortion coefficients."""
        return cls(
            k1=float(dist[0, 0]),
            k2=float(dist[0, 1]),
            p1=float(dist[0, 2]),
            p2=float(dist[0, 3]),
            k3=float(dist[0, 4]),
        )


@dataclass
class CalibrationResult:
    """Complete camera calibration result."""

    camera_matrix: CameraMatrix
    distortion: DistortionCoefficients
    image_size: ImageSize
    rms_error_pixels: float

    def get_opencv_params(self) -> tuple[np.ndarray, np.ndarray]:
        """Get camera matrix and distortion coefficients for OpenCV functions."""
        return self.camera_matrix.to_matrix(), self.distortion.to_array()

    def save(self, path: Path = CALIBRATION_YAML_PATH) -> None:
        """Save calibration to a YAML file (default: the active CALIBRATION_YAML_PATH)."""
        with open(path, "w") as f:
            yaml.dump(asdict(self), f)

    @classmethod
    def load(cls, path: Path = CALIBRATION_YAML_PATH) -> CalibrationResult:
        """Load camera calibration from a YAML file (default: the active CALIBRATION_YAML_PATH)."""
        with open(path) as f:
            data = yaml.safe_load(f)

        return cls(
            camera_matrix=CameraMatrix(**data["camera_matrix"]),
            distortion=DistortionCoefficients(**data["distortion"]),
            image_size=ImageSize(**data["image_size"]),
            rms_error_pixels=data["rms_error_pixels"],
        )


@dataclass
class SpeakerPosition:
    """3D position of a speaker in the calibration board frame (meters)."""

    x: float
    y: float
    z: float

    def to_array(self) -> np.ndarray:
        """Convert to [x, y, z] array."""
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @classmethod
    def from_array(cls, array: np.ndarray) -> SpeakerPosition:
        """Create from [x, y, z] array."""
        return cls(x=float(array[0]), y=float(array[1]), z=float(array[2]))


@dataclass
class ExtrinsicCalibrationResult:
    """Mic-to-camera extrinsic calibration result.

    Stores the rigid transform mic_origin_T_camera_origin, the estimated
    speaker positions on the calibration board, and fit quality metrics.
    """

    mic_origin_T_camera_origin: list[list[float]]
    speaker_positions: list[SpeakerPosition]
    rms_tdoa_residual_seconds: float
    num_chirps_used: int

    def get_transform_matrix(self) -> np.ndarray:
        """Get the 4x4 transform matrix as a numpy array."""
        return np.array(self.mic_origin_T_camera_origin, dtype=np.float64)

    def save(self) -> None:
        """Save extrinsic calibration to YAML file."""
        data = {
            "mic_origin_T_camera_origin": self.mic_origin_T_camera_origin,
            "speaker_positions": [asdict(sp) for sp in self.speaker_positions],
            "rms_tdoa_residual_seconds": self.rms_tdoa_residual_seconds,
            "num_chirps_used": self.num_chirps_used,
        }
        with open(EXTRINSIC_CALIBRATION_YAML_PATH, "w") as f:
            yaml.dump(data, f)

    @classmethod
    def load(cls) -> ExtrinsicCalibrationResult:
        """Load extrinsic calibration from YAML file."""
        with open(EXTRINSIC_CALIBRATION_YAML_PATH) as f:
            data = yaml.safe_load(f)

        return cls(
            mic_origin_T_camera_origin=data["mic_origin_T_camera_origin"],
            speaker_positions=[SpeakerPosition(**sp) for sp in data["speaker_positions"]],
            rms_tdoa_residual_seconds=data["rms_tdoa_residual_seconds"],
            num_chirps_used=data["num_chirps_used"],
        )
