"""Configuration constants for nature sense tools."""

from __future__ import annotations

from pathlib import Path

import acoular as ac

CAMERA_INDEX = 0
"""Default camera index to use for video capture."""

MIC_GEOMETRY_PATH = Path(ac.__file__).parent / "xml" / "minidsp_uma-16_mirrored.xml"
"""Microphone geometry file path (absolute path within acoular package)."""

BEAMFORMING_Z_M = 2.0
"""Default focus distance (m) along each camera pixel ray for image-space beamforming."""

CALIBRATION_YAML_PATH = Path(__file__).parent / "calibration.yaml"
"""Path to the calibration yaml file."""

CAMERA_CALIBRATION_RESULTS_DIR = Path(__file__).parent / "results" / "camera_calibration"
"""Parent of timestamped camera-calibration run directories (detections, metrics plots)."""

CALIBRATION_DETECTIONS_FILENAME = "calibration_detections.npz"
"""Filename of the raw AprilTag detections saved inside each calibration run directory."""

EXTRINSIC_CALIBRATION_YAML_PATH = Path(__file__).parent / "extrinsic_calibration.yaml"
"""Path to the extrinsic (mic↔camera) calibration yaml file."""

SPEED_OF_SOUND_M_S = 343.0
"""Speed of sound in air at ~20°C, in meters per second."""
