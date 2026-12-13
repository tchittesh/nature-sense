"""Render a demo video of calibrated beamforming on annotated calls.

Pipeline (see docs/demo_video_process.md):
1. Load call annotations drawn in viewer.py (t1, t2, f1, f2, label). Each
   label is one source (one sheep).
2. For each call, choose the time–frequency bins to beamform: by default a
   fixed band (4–6 kHz) inside the annotated time span; with --harmonics, only
   the call's strong harmonics (harmonic_selection.py: f0(t) tracking,
   harmonics with SNR >= 10 dB between 1 and 8 kHz).
3. Every 1 / BEAMFORMING_RATE_HZ seconds inside a call, run SRP-PHAT on the
   masked cross-spectral matrix of a WINDOW_S window, over an image-space grid
   built from the camera intrinsics and mic↔camera extrinsic, so the map lands
   on the animal in the video. Video frames between samples interpolate.
4. Track each source's SRP-PHAT peak and smooth it into a moving crop.

Output layout (1920×1080):
- header: title, method, timecode
- wide view (1216×684): per-source tinted SRP-PHAT maps with half-power
  contours, peak markers, and corner brackets showing each crop
- one zoomed, moving crop per source (587×331, ~3.3× the wide view) with the
  source's peak marker
- spectrogram (0–8 kHz SNR): annotations, the beamformed band or harmonic
  tracks, the current call highlighted and a playhead
- 0.5 s fade in/out (video and audio)

Also writes <output>_calls.json (bins used and every 10 Hz peak) and, with
--harmonics, <output>_harmonics.png (per-call harmonic selection).

Usage:
    conda run -n nature_sense python make_demo_video.py <session_dir> --start 12 --end 24 \
        [--band 4000 6000 | --harmonics] [--annotations annotations.json] [--output demo.mp4]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import h5py
import matplotlib.cm as cm
import numpy as np
import scipy.io.wavfile
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d, median_filter

from calibration_types import CalibrationResult, ExtrinsicCalibrationResult
from harmonic_selection import (
    CallAnnotation,
    HarmonicSelection,
    MultichannelSpectrogram,
    compute_spectrogram,
    load_annotations,
    masked_cross_spectral_matrix,
    plot_harmonic_selection,
    select_harmonics,
)
from image_beamforming import beamform_map, build_image_grid, load_mic_positions
from session import SessionFiles

OUTPUT_SIZE = (1920, 1080)
HEADER_HEIGHT = 78
GUTTER_PX = 22
MAIN_SIZE = (1216, 684)
CROP_PANEL_SIZE = (587, 331)
"""Two crops stacked with a gutter match the main view's height."""
SPECTROGRAM_PLOT_HEIGHT = 246
OUTPUT_FPS = 30.0
FADE_IN_OUT_S = 0.5

VIDEO_TITLE = "Localizing sheep bleats with a microphone array"
FONT_DIR = Path("/System/Library/Fonts")
BACKGROUND_BGR = (20, 17, 14)
PANEL_BORDER_BGR = (64, 58, 52)
TEXT_BGR = (242, 240, 237)
MUTED_TEXT_BGR = (165, 158, 150)
CHIP_PADDING = (8, 4)

FOCUS_DISTANCE_M = 10.0
"""Steering distance; beyond a few metres the map barely depends on it (5.5 cm mic–camera offset)."""
GRID_STEP_PX = 20
BEAMFORMING_RATE_HZ = 10.0
WINDOW_S = 0.2
"""Each 10 Hz sample uses the masked bins within ±WINDOW_S/2 of its time (50% overlap)."""
MIN_MASKED_CELLS = 20
"""Skip a sample whose window has fewer masked time–frequency cells than this."""
MIN_AGREEMENT = 0.15
"""SRP-PHAT peak agreement below which a sample's peak is not used for tracking."""
SPECTROGRAM_CONTEXT_S = 2.0
"""Extra audio on each side of the clip for the noise floor."""
HEATMAP_MAX_ALPHA = 0.5
CROP_SOURCE_SIZE = (280, 158)
"""Region of the 1920×1080 frame shown in each crop panel (16:9); ~3.3× the main view's scale."""
TRACK_MEDIAN_SAMPLES = 5
"""Median filter (in 10 Hz samples) on each source's peaks before interpolation."""
TRACK_SMOOTHING_SIGMA_S = 0.6
"""Gaussian smoothing of the crop-center track."""
DEFAULT_BAND_HZ = (4000.0, 6000.0)
"""Default beamforming band: narrow lobes, and the same peaks as the harmonic mask on this clip."""
SPECTROGRAM_MAX_HZ = 8000.0
FADE_S = 0.12

SOURCE_COLORS_BGR = [(217, 219, 61), (182, 126, 255), (61, 196, 255), (255, 168, 110)]
"""Teal, pink, amber, blue."""


@dataclass
class BeamformingSample:
    """One 10 Hz SRP-PHAT map inside a call."""

    label: str
    time_s: float
    intensity: np.ndarray
    """(rows, cols) in [0, 1], normalised to the map's peak."""
    peak_pixel: tuple[float, float]
    agreement: float
    """Peak SRP-PHAT value / (n_mics·(n_mics−1)·n_bins): 1 = every mic pair agrees at every bin."""
    masked_cells: int


@dataclass
class CallMask:
    """Which spectrogram bins of one call are beamformed."""

    annotation: CallAnnotation
    frame_indices: np.ndarray
    """Spectrogram frames inside the call."""
    mask: np.ndarray
    """(n_bins, len(frame_indices)) bool."""
    description: str
    selection: HarmonicSelection | None = None
    """Set when the mask comes from harmonic selection."""


@dataclass
class CallResult:
    call_mask: CallMask
    samples: list[BeamformingSample]


def band_call_mask(
    spectrogram: MultichannelSpectrogram,
    annotation: CallAnnotation,
    f_low_hz: float,
    f_high_hz: float,
) -> CallMask:
    """All bins in [f_low_hz, f_high_hz] (clipped to the annotation box) for the call's frames."""
    frame_indices = np.flatnonzero(
        (spectrogram.times >= annotation.t1) & (spectrogram.times <= annotation.t2)
    )
    low, high = max(f_low_hz, annotation.f1), min(f_high_hz, annotation.f2)
    in_band = (spectrogram.frequencies >= low) & (spectrogram.frequencies <= high)
    mask = np.repeat(in_band[:, None], frame_indices.size, axis=1)
    return CallMask(annotation, frame_indices, mask, f"{low / 1000:.1f}–{high / 1000:.1f} kHz")


def harmonic_call_mask(
    spectrogram: MultichannelSpectrogram, annotation: CallAnnotation
) -> CallMask:
    selection = select_harmonics(spectrogram, annotation)
    numbers = selection.selected_numbers
    description = (
        f"harmonics {numbers[0]}–{numbers[-1]} of f0≈{selection.call_f0_hz:.0f} Hz"
        if numbers
        else "none"
    )
    return CallMask(annotation, selection.frame_indices, selection.mask, description, selection)


def beamform_calls(
    spectrogram: MultichannelSpectrogram,
    call_masks: list[CallMask],
) -> tuple[list[CallResult], tuple[int, int]]:
    """Run 10 Hz SRP-PHAT on each call's masked bins."""
    camera = CalibrationResult.load()
    extrinsic = ExtrinsicCalibrationResult.load()
    mic_positions = load_mic_positions()
    grid = build_image_grid(camera, extrinsic, FOCUS_DISTANCE_M, step_px=GRID_STEP_PX)
    num_mics = mic_positions.shape[0]

    results: list[CallResult] = []
    for call_mask in call_masks:
        annotation = call_mask.annotation
        call_times = spectrogram.times[call_mask.frame_indices]
        sample_times = (
            np.arange(
                np.ceil(annotation.t1 * BEAMFORMING_RATE_HZ),
                np.floor(annotation.t2 * BEAMFORMING_RATE_HZ) + 1,
            )
            / BEAMFORMING_RATE_HZ
        )
        samples: list[BeamformingSample] = []
        for sample_time in sample_times:
            in_window = np.abs(call_times - sample_time) <= WINDOW_S / 2
            window_mask = call_mask.mask[:, in_window]
            masked_cells = int(window_mask.sum())
            if masked_cells < MIN_MASKED_CELLS:
                continue
            spectra = spectrogram.spectra[:, :, call_mask.frame_indices[in_window]]
            bin_indices, csm = masked_cross_spectral_matrix(spectra, window_mask)
            response = beamform_map(
                csm,
                spectrogram.frequencies[bin_indices],
                grid.points_mic,
                mic_positions,
                "srp_phat",
            )
            peak_index = int(np.argmax(response))
            intensity = np.clip(response / max(response[peak_index], 1e-30), 0.0, 1.0)
            samples.append(
                BeamformingSample(
                    label=annotation.label,
                    time_s=float(sample_time),
                    intensity=intensity.reshape(grid.rows, grid.cols),
                    peak_pixel=(
                        float(grid.pixels[peak_index, 0]),
                        float(grid.pixels[peak_index, 1]),
                    ),
                    agreement=float(
                        response[peak_index] / (num_mics * (num_mics - 1) * len(bin_indices))
                    ),
                    masked_cells=masked_cells,
                )
            )
        print(
            f"  {annotation.label} {annotation.t1:.2f}-{annotation.t2:.2f}s  "
            f"{call_mask.description}  {len(samples)} samples"
        )
        results.append(CallResult(call_mask, samples))
    return results, (grid.image_width, grid.image_height)


@dataclass
class FrameMap:
    """Interpolated beamforming state of one call at one video frame."""

    label: str
    intensity: np.ndarray
    peak_pixel: tuple[float, float]
    agreement: float
    strength: float
    """Fade-in/out weight in [0, 1] near the call's edges."""


def interpolate_frame_map(call: CallResult, time_s: float) -> FrameMap | None:
    """Linear interpolation between the two 10 Hz samples around time_s (nearest at the ends)."""
    annotation = call.call_mask.annotation
    if not call.samples or not annotation.t1 <= time_s <= annotation.t2:
        return None
    times = np.array([sample.time_s for sample in call.samples])
    after = int(np.searchsorted(times, time_s))
    before = max(after - 1, 0)
    after = min(after, len(times) - 1)
    first, second = call.samples[before], call.samples[after]
    if after == before:
        weight = 0.0
    else:
        weight = float(np.clip((time_s - first.time_s) / (second.time_s - first.time_s), 0, 1))
    edge_distance = min(time_s - annotation.t1, annotation.t2 - time_s)
    return FrameMap(
        label=annotation.label,
        intensity=(1 - weight) * first.intensity + weight * second.intensity,
        peak_pixel=(
            (1 - weight) * first.peak_pixel[0] + weight * second.peak_pixel[0],
            (1 - weight) * first.peak_pixel[1] + weight * second.peak_pixel[1],
        ),
        agreement=(1 - weight) * first.agreement + weight * second.agreement,
        strength=float(np.clip(edge_distance / FADE_S, 0.0, 1.0)),
    )


def build_tracks(
    labels: list[str],
    calls: list[CallResult],
    frame_times: np.ndarray,
    image_size: tuple[int, int],
) -> dict[str, np.ndarray]:
    """Per-source crop centers for every frame: interpolate 10 Hz peaks between calls, then smooth."""
    tracks: dict[str, np.ndarray] = {}
    for label in labels:
        observed = sorted(
            (sample.time_s, sample.peak_pixel)
            for call in calls
            for sample in call.samples
            if sample.label == label and sample.agreement >= MIN_AGREEMENT
        )
        if not observed:
            tracks[label] = np.tile(np.array(image_size, dtype=float) / 2, (len(frame_times), 1))
            continue
        times = np.array([time_s for time_s, _ in observed])
        points = np.array([point for _, point in observed])
        points = median_filter(
            points, size=(min(TRACK_MEDIAN_SAMPLES, len(points)), 1), mode="nearest"
        )
        track = np.column_stack(
            [np.interp(frame_times, times, points[:, axis]) for axis in range(2)]
        )
        tracks[label] = gaussian_filter1d(
            track, sigma=TRACK_SMOOTHING_SIGMA_S * OUTPUT_FPS, axis=0, mode="nearest"
        )
    return tracks


def crop_rect(center: np.ndarray, image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Crop rectangle (x0, y0, x1, y1) of CROP_SOURCE_SIZE around center, kept inside the frame."""
    width, height = CROP_SOURCE_SIZE
    x0 = int(np.clip(center[0] - width / 2, 0, image_size[0] - width))
    y0 = int(np.clip(center[1] - height / 2, 0, image_size[1] - height))
    return x0, y0, x0 + width, y0 + height


def bgr_to_rgb(color: tuple[int, int, int]) -> tuple[int, int, int]:
    return (color[2], color[1], color[0])


def load_font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Helvetica Neue (macOS) for labels, SF Mono for the timecode; Pillow's default font elsewhere."""
    path, index = {
        "regular": (FONT_DIR / "HelveticaNeue.ttc", 0),
        "bold": (FONT_DIR / "HelveticaNeue.ttc", 1),
        "light": (FONT_DIR / "HelveticaNeue.ttc", 7),
        "mono": (FONT_DIR / "SFNSMono.ttf", 0),
    }[weight]
    try:
        return ImageFont.truetype(str(path), size, index=index)
    except OSError:
        return ImageFont.load_default(size=size)


@dataclass
class Fonts:
    title: ImageFont.FreeTypeFont | ImageFont.ImageFont
    subtitle: ImageFont.FreeTypeFont | ImageFont.ImageFont
    chip: ImageFont.FreeTypeFont | ImageFont.ImageFont
    small: ImageFont.FreeTypeFont | ImageFont.ImageFont
    timecode: ImageFont.FreeTypeFont | ImageFont.ImageFont

    @classmethod
    def create(cls) -> Fonts:
        return cls(
            title=load_font(30, "bold"),
            subtitle=load_font(18, "light"),
            chip=load_font(17, "bold"),
            small=load_font(15, "regular"),
            timecode=load_font(28, "mono"),
        )


def draw_chip(
    draw: ImageDraw.ImageDraw,
    origin: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill_bgr: tuple[int, int, int],
    text_bgr: tuple[int, int, int] = (20, 18, 16),
) -> tuple[int, int, int, int]:
    """Rounded label at origin (top-left). Returns its bounding box."""
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    width, height = right - left + 2 * CHIP_PADDING[0], bottom - top + 2 * CHIP_PADDING[1]
    box = (origin[0], origin[1], origin[0] + width, origin[1] + height)
    draw.rounded_rectangle(box, radius=height // 2, fill=bgr_to_rgb(fill_bgr))
    draw.text(
        (origin[0] + CHIP_PADDING[0] - left, origin[1] + CHIP_PADDING[1] - top),
        text,
        font=font,
        fill=bgr_to_rgb(text_bgr),
    )
    return box


def draw_peak_marker(
    image: np.ndarray, center: tuple[int, int], color: tuple[int, int, int], radius: int
) -> None:
    cv2.circle(image, center, radius + 2, (20, 18, 16), -1, cv2.LINE_AA)
    cv2.circle(image, center, radius, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(image, center, max(radius - 3, 2), color, -1, cv2.LINE_AA)


def draw_corner_brackets(
    image: np.ndarray, rect: tuple[int, int, int, int], color: tuple[int, int, int], thickness: int
) -> None:
    """Thin outline plus heavier corner brackets."""
    x0, y0, x1, y1 = rect
    cv2.rectangle(image, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
    length = max(10, min(x1 - x0, y1 - y0) // 5)
    for corner_x, corner_y, step_x, step_y in (
        (x0, y0, 1, 1),
        (x1, y0, -1, 1),
        (x0, y1, 1, -1),
        (x1, y1, -1, -1),
    ):
        cv2.line(
            image,
            (corner_x, corner_y),
            (corner_x + step_x * length, corner_y),
            color,
            thickness,
            cv2.LINE_AA,
        )
        cv2.line(
            image,
            (corner_x, corner_y),
            (corner_x, corner_y + step_y * length),
            color,
            thickness,
            cv2.LINE_AA,
        )


def overlay_heatmap(
    main: np.ndarray, frame_map: FrameMap, color: tuple[int, int, int]
) -> np.ndarray:
    """Tinted SRP-PHAT map (alpha ∝ intensity³) with its half-power contour, at main-view size."""
    intensity = np.clip(
        cv2.resize(
            frame_map.intensity.astype(np.float32), MAIN_SIZE, interpolation=cv2.INTER_CUBIC
        ),
        0.0,
        1.0,
    )
    alpha = (HEATMAP_MAX_ALPHA * frame_map.strength * intensity**3)[:, :, None]
    blended = (
        main.astype(np.float32) * (1 - alpha) + np.array(color, dtype=np.float32) * alpha
    ).astype(np.uint8)
    if frame_map.strength > 0.3:
        contours, _ = cv2.findContours(
            (intensity >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.polylines(blended, contours, True, color, 2, cv2.LINE_AA)
    return blended


@dataclass
class Layout:
    main_origin: tuple[int, int]
    crop_origins: list[tuple[int, int]]
    spectrogram_origin: tuple[int, int]
    spectrogram_size: tuple[int, int]

    @classmethod
    def create(cls) -> Layout:
        content_width = MAIN_SIZE[0] + GUTTER_PX + CROP_PANEL_SIZE[0]
        left = (OUTPUT_SIZE[0] - content_width) // 2
        crop_x = left + MAIN_SIZE[0] + GUTTER_PX
        spectrogram_y = HEADER_HEIGHT + MAIN_SIZE[1] + GUTTER_PX
        return cls(
            main_origin=(left, HEADER_HEIGHT),
            crop_origins=[
                (crop_x, HEADER_HEIGHT),
                (crop_x, HEADER_HEIGHT + CROP_PANEL_SIZE[1] + GUTTER_PX),
            ],
            spectrogram_origin=(left, spectrogram_y),
            spectrogram_size=(content_width, SPECTROGRAM_PLOT_HEIGHT),
        )


def render_spectrogram_strip(
    spectrogram: MultichannelSpectrogram,
    calls: list[CallResult],
    colors: dict[str, tuple[int, int, int]],
    start_s: float,
    end_s: float,
    size: tuple[int, int],
    band_hz: tuple[float, float] | None,
    fonts: Fonts,
) -> np.ndarray:
    """Static spectrogram panel: SNR (0–35 dB), annotation boxes, and the beamformed band or harmonic tracks."""
    width, height = size
    frames = (spectrogram.times >= start_s) & (spectrogram.times <= end_s)
    keep_bins = spectrogram.frequencies <= SPECTROGRAM_MAX_HZ
    normalized = np.clip(spectrogram.snr_db[np.ix_(keep_bins, frames)] / 35.0, 0, 1)[::-1]
    rgb = (cm.magma(normalized)[:, :, :3] * 255).astype(np.uint8)
    strip = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), size, interpolation=cv2.INTER_LINEAR)

    def to_x(time_s: np.ndarray | float) -> np.ndarray:
        return (np.asarray(time_s) - start_s) / (end_s - start_s) * width

    def to_y(frequency_hz: np.ndarray | float) -> np.ndarray:
        return (
            1 - np.minimum(np.asarray(frequency_hz), SPECTROGRAM_MAX_HZ) / SPECTROGRAM_MAX_HZ
        ) * height

    if band_hz is not None:
        for frequency_hz in band_hz:
            y = int(to_y(frequency_hz))
            for x in range(0, width, 14):
                cv2.line(strip, (x, y), (min(x + 7, width - 1), y), (235, 235, 235), 1, cv2.LINE_AA)
    for call in calls:
        call_mask = call.call_mask
        if call_mask.selection is None:
            continue
        color = colors[call_mask.annotation.label]
        track_x = to_x(spectrogram.times[call_mask.frame_indices])
        for number in call_mask.selection.selected_numbers:
            track_y = to_y(number * call_mask.selection.f0_track_hz)
            cv2.polylines(
                strip,
                [np.column_stack([track_x, track_y]).round().astype(np.int32)],
                False,
                color,
                1,
                cv2.LINE_AA,
            )
    for call in calls:
        annotation = call.call_mask.annotation
        top_left = (int(to_x(annotation.t1)), int(to_y(annotation.f2)))
        bottom_right = (int(to_x(annotation.t2)), int(to_y(annotation.f1)))
        cv2.rectangle(strip, top_left, bottom_right, colors[annotation.label], 1, cv2.LINE_AA)

    image = Image.fromarray(cv2.cvtColor(strip, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for call in calls:
        annotation = call.call_mask.annotation
        origin = (int(to_x(annotation.t1)) + 4, max(int(to_y(annotation.f2)) + 4, 4))
        draw_chip(draw, origin, annotation.label, fonts.small, colors[annotation.label])
    if band_hz is not None:
        label = f"beamformed band {band_hz[0] / 1000:g}–{band_hz[1] / 1000:g} kHz"
        label_box = draw.textbbox((0, 0), label, font=fonts.small)
        draw.text(
            (
                width - (label_box[2] - label_box[0]) - 10,
                int(to_y(band_hz[1])) - (label_box[3] - label_box[1]) - 8,
            ),
            label,
            font=fonts.small,
            fill=(235, 235, 235),
        )
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def render_background(
    layout: Layout, fonts: Fonts, start_s: float, end_s: float, subtitle: str
) -> np.ndarray:
    """Static canvas: background, header text and spectrogram axes."""
    canvas = np.full((OUTPUT_SIZE[1], OUTPUT_SIZE[0], 3), BACKGROUND_BGR, dtype=np.uint8)
    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    left = layout.main_origin[0]
    draw.text((left, 14), VIDEO_TITLE, font=fonts.title, fill=bgr_to_rgb(TEXT_BGR))
    draw.text((left, 50), subtitle, font=fonts.subtitle, fill=bgr_to_rgb(MUTED_TEXT_BGR))

    plot_x, plot_y = layout.spectrogram_origin
    plot_width, plot_height = layout.spectrogram_size
    for frequency_khz in range(0, int(SPECTROGRAM_MAX_HZ / 1000) + 1, 2):
        y = plot_y + int((1 - frequency_khz * 1000 / SPECTROGRAM_MAX_HZ) * plot_height)
        text = f"{frequency_khz}k"
        text_box = draw.textbbox((0, 0), text, font=fonts.small)
        draw.text(
            (
                plot_x - 8 - (text_box[2] - text_box[0]),
                y - (text_box[3] - text_box[1]) // 2 - text_box[1],
            ),
            text,
            font=fonts.small,
            fill=bgr_to_rgb(MUTED_TEXT_BGR),
        )
    for second in range(int(np.ceil(start_s)), int(np.floor(end_s)) + 1):
        x = plot_x + int((second - start_s) / (end_s - start_s) * plot_width)
        draw.line(
            [(x, plot_y + plot_height), (x, plot_y + plot_height + 5)],
            fill=bgr_to_rgb(MUTED_TEXT_BGR),
        )
        text = f"{second} s"
        text_box = draw.textbbox((0, 0), text, font=fonts.small)
        text_x = int(
            np.clip(x - (text_box[2] - text_box[0]) / 2, plot_x, plot_x + plot_width - text_box[2])
        )
        draw.text(
            (text_x, plot_y + plot_height + 8),
            text,
            font=fonts.small,
            fill=bgr_to_rgb(MUTED_TEXT_BGR),
        )
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def write_selection_outputs(
    spectrogram: MultichannelSpectrogram, calls: list[CallResult], output_path: Path
) -> None:
    """Save a JSON log of the bins used and the 10 Hz peaks (plus the harmonic figure, if used)."""
    selections = [
        call.call_mask.selection for call in calls if call.call_mask.selection is not None
    ]
    if selections:
        plot_harmonic_selection(
            spectrogram, selections, output_path.with_name(f"{output_path.stem}_harmonics.png")
        )
    log = []
    for call in calls:
        call_mask = call.call_mask
        entry: dict = (
            call_mask.selection.summary()
            if call_mask.selection is not None
            else {"annotation": asdict(call_mask.annotation)}
        )
        entry["bins_used"] = call_mask.description
        entry["beamforming_samples"] = [
            {
                "time_s": sample.time_s,
                "peak_pixel": [round(sample.peak_pixel[0], 1), round(sample.peak_pixel[1], 1)],
                "agreement": round(sample.agreement, 3),
                "masked_cells": sample.masked_cells,
            }
            for sample in call.samples
        ]
        log.append(entry)
    output_path.with_name(f"{output_path.stem}_calls.json").write_text(json.dumps(log, indent=2))


def load_audio_with_context(
    session: SessionFiles, annotations: list[CallAnnotation], start_s: float, end_s: float
) -> tuple[np.ndarray, float, float]:
    """16-channel audio covering the clip and all annotations plus SPECTROGRAM_CONTEXT_S on each side.

    Returns (audio (n_samples, n_channels), sample_rate_hz, audio_start_s).
    """
    with h5py.File(session.audio, "r") as audio_file:
        time_data = audio_file["time_data"]
        sample_rate = float(time_data.attrs["sample_freq"])
        audio_start_s = max(
            0.0, min(start_s, min(a.t1 for a in annotations)) - SPECTROGRAM_CONTEXT_S
        )
        audio_end_s = max(end_s, max(a.t2 for a in annotations)) + SPECTROGRAM_CONTEXT_S
        audio = time_data[int(audio_start_s * sample_rate) : int(audio_end_s * sample_rate)]
    return audio, sample_rate, audio_start_s


def render_video(
    session: SessionFiles,
    annotations: list[CallAnnotation],
    start_s: float,
    end_s: float,
    output_path: Path,
    band_hz: tuple[float, float] | None,
) -> None:
    """band_hz=None uses per-call harmonic selection instead of a fixed band."""
    frame_times = start_s + np.arange(int(round((end_s - start_s) * OUTPUT_FPS))) / OUTPUT_FPS
    labels = sorted({a.label for a in annotations})
    colors = {
        label: SOURCE_COLORS_BGR[i % len(SOURCE_COLORS_BGR)] for i, label in enumerate(labels)
    }

    audio, sample_rate, audio_start_s = load_audio_with_context(
        session, annotations, start_s, end_s
    )
    clip_start_sample = int((start_s - audio_start_s) * sample_rate)
    clip_end_sample = int((end_s - audio_start_s) * sample_rate)
    audio_mono = audio[clip_start_sample:clip_end_sample].mean(axis=1)

    spectrogram = compute_spectrogram(audio, sample_rate, audio_start_s, annotations)
    if band_hz is None:
        print("Selecting harmonics...")
        call_masks = [harmonic_call_mask(spectrogram, annotation) for annotation in annotations]
        method_text = "SRP-PHAT on each call's strongest harmonics"
    else:
        call_masks = [
            band_call_mask(spectrogram, annotation, *band_hz) for annotation in annotations
        ]
        method_text = f"SRP-PHAT, {band_hz[0] / 1000:g}–{band_hz[1] / 1000:g} kHz"
    print(
        f"Beamforming {len(annotations)} calls at {BEAMFORMING_RATE_HZ:g} Hz ({', '.join(labels)})..."
    )
    calls, image_size = beamform_calls(spectrogram, call_masks)
    write_selection_outputs(spectrogram, calls, output_path)
    tracks = build_tracks(labels, calls, frame_times, image_size)

    fonts = Fonts.create()
    layout = Layout.create()
    subtitle = f"16-mic UMA-16 array  ·  {method_text}  ·  projected through the camera and mic-to-camera calibration"
    background = render_background(layout, fonts, start_s, end_s, subtitle)
    base_strip = render_spectrogram_strip(
        spectrogram, calls, colors, start_s, end_s, layout.spectrogram_size, band_hz, fonts
    )
    main_scale = (MAIN_SIZE[0] / image_size[0], MAIN_SIZE[1] / image_size[1])
    plot_width, plot_height = layout.spectrogram_size

    def place(canvas: np.ndarray, panel: np.ndarray, origin: tuple[int, int]) -> None:
        canvas[origin[1] : origin[1] + panel.shape[0], origin[0] : origin[0] + panel.shape[1]] = (
            panel
        )

    capture = cv2.VideoCapture(str(session.output if session.output.exists() else session.video))
    with tempfile.TemporaryDirectory() as tmp:
        silent_path = Path(tmp) / "silent.mp4"
        wav_path = Path(tmp) / "audio.wav"
        writer = cv2.VideoWriter(
            str(silent_path), cv2.VideoWriter_fourcc(*"mp4v"), OUTPUT_FPS, OUTPUT_SIZE
        )

        for frame_index, time_s in enumerate(frame_times):
            capture.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000)
            ok, frame = capture.read()
            if not ok:
                break
            frame_maps = [
                m for m in (interpolate_frame_map(call, time_s) for call in calls) if m is not None
            ]
            active_labels = {m.label for m in frame_maps}
            canvas = background.copy()

            # Wide view: heatmaps, half-power contours, peak markers, crop brackets.
            main = cv2.resize(frame, MAIN_SIZE, interpolation=cv2.INTER_AREA)
            for frame_map in frame_maps:
                main = overlay_heatmap(main, frame_map, colors[frame_map.label])
            crop_rects = {
                label: crop_rect(tracks[label][frame_index], image_size) for label in labels[:2]
            }
            for label, (x0, y0, x1, y1) in crop_rects.items():
                scaled = (
                    int(x0 * main_scale[0]),
                    int(y0 * main_scale[1]),
                    int(x1 * main_scale[0]),
                    int(y1 * main_scale[1]),
                )
                draw_corner_brackets(
                    main, scaled, colors[label], 3 if label in active_labels else 2
                )
            for frame_map in frame_maps:
                if frame_map.agreement >= MIN_AGREEMENT:
                    center = (
                        int(frame_map.peak_pixel[0] * main_scale[0]),
                        int(frame_map.peak_pixel[1] * main_scale[1]),
                    )
                    draw_peak_marker(main, center, colors[frame_map.label], 7)
            place(canvas, main, layout.main_origin)

            # Zoomed crops with the source's peak marker.
            for panel_index, label in enumerate(labels[:2]):
                x0, y0, x1, y1 = crop_rects[label]
                crop = cv2.resize(
                    frame[y0:y1, x0:x1], CROP_PANEL_SIZE, interpolation=cv2.INTER_LANCZOS4
                )
                for frame_map in frame_maps:
                    if frame_map.label != label or frame_map.agreement < MIN_AGREEMENT:
                        continue
                    dot_x = (frame_map.peak_pixel[0] - x0) * CROP_PANEL_SIZE[0] / (x1 - x0)
                    dot_y = (frame_map.peak_pixel[1] - y0) * CROP_PANEL_SIZE[1] / (y1 - y0)
                    if 0 <= dot_x < CROP_PANEL_SIZE[0] and 0 <= dot_y < CROP_PANEL_SIZE[1]:
                        draw_peak_marker(crop, (int(dot_x), int(dot_y)), colors[label], 10)
                if label in active_labels:
                    cv2.rectangle(
                        crop,
                        (1, 1),
                        (CROP_PANEL_SIZE[0] - 2, CROP_PANEL_SIZE[1] - 2),
                        colors[label],
                        3,
                    )
                else:
                    cv2.rectangle(
                        crop,
                        (0, 0),
                        (CROP_PANEL_SIZE[0] - 1, CROP_PANEL_SIZE[1] - 1),
                        PANEL_BORDER_BGR,
                        1,
                    )
                place(canvas, crop, layout.crop_origins[panel_index])

            # Spectrogram: dim the future, highlight the current call, playhead.
            strip = base_strip.copy()
            playhead_x = int((time_s - start_s) / (end_s - start_s) * plot_width)
            strip[:, playhead_x:] = (strip[:, playhead_x:] * 0.5).astype(np.uint8)
            for call in calls:
                annotation = call.call_mask.annotation
                if annotation.t1 <= time_s <= annotation.t2:
                    x0 = int((annotation.t1 - start_s) / (end_s - start_s) * plot_width)
                    x1 = int((annotation.t2 - start_s) / (end_s - start_s) * plot_width)
                    y0 = int(
                        (1 - min(annotation.f2, SPECTROGRAM_MAX_HZ) / SPECTROGRAM_MAX_HZ)
                        * plot_height
                    )
                    y1 = int((1 - annotation.f1 / SPECTROGRAM_MAX_HZ) * plot_height)
                    cv2.rectangle(
                        strip, (x0, y0), (x1, y1), colors[annotation.label], 3, cv2.LINE_AA
                    )
            cv2.line(
                strip, (playhead_x, 0), (playhead_x, plot_height), (255, 255, 255), 2, cv2.LINE_AA
            )
            place(canvas, strip, layout.spectrogram_origin)

            # Text: timecode, crop labels, box labels.
            image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(image)
            timecode = f"{time_s:5.2f} s"
            timecode_box = draw.textbbox((0, 0), timecode, font=fonts.timecode)
            right_edge = layout.crop_origins[0][0] + CROP_PANEL_SIZE[0]
            draw.text(
                (right_edge - (timecode_box[2] - timecode_box[0]), 22),
                timecode,
                font=fonts.timecode,
                fill=bgr_to_rgb(TEXT_BGR),
            )
            for panel_index, label in enumerate(labels[:2]):
                panel_x, panel_y = layout.crop_origins[panel_index]
                chip_box = draw_chip(
                    draw, (panel_x + 14, panel_y + 14), f"SHEEP {label}", fonts.chip, colors[label]
                )
                if label in active_labels:
                    draw_chip(
                        draw,
                        (chip_box[2] + 8, panel_y + 14),
                        "CALLING",
                        fonts.chip,
                        (20, 18, 16),
                        text_bgr=colors[label],
                    )
                x0, y0, _, _ = crop_rects[label]
                main_x = layout.main_origin[0] + int(x0 * main_scale[0])
                main_y = layout.main_origin[1] + int(y0 * main_scale[1])
                draw_chip(draw, (main_x + 6, main_y + 6), label, fonts.small, colors[label])
            writer.write(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR))
        writer.release()
        capture.release()

        normalized = audio_mono / max(np.abs(audio_mono).max(), 1e-12) * 0.9
        scipy.io.wavfile.write(wav_path, int(sample_rate), (normalized * 32767).astype(np.int16))
        duration_s = end_s - start_s
        fade_out_start = max(duration_s - FADE_IN_OUT_S, 0.0)
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(silent_path), "-i", str(wav_path),
                "-vf", f"fade=t=in:st=0:d={FADE_IN_OUT_S},fade=t=out:st={fade_out_start}:d={FADE_IN_OUT_S}",
                "-af", f"afade=t=in:st=0:d={FADE_IN_OUT_S},afade=t=out:st={fade_out_start}:d={FADE_IN_OUT_S}",
                "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
                str(output_path),
            ],
            check=True,
        )  # fmt: skip
    print(f"Saved {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("--start", type=float, required=True, help="Clip start (s, audio time)")
    parser.add_argument("--end", type=float, required=True, help="Clip end (s, audio time)")
    parser.add_argument(
        "--annotations", type=Path, default=None, help="Default: <session>/annotations.json"
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Default: <session>/demo_<start>-<end>s.mp4"
    )
    parser.add_argument(
        "--band",
        type=float,
        nargs=2,
        default=list(DEFAULT_BAND_HZ),
        metavar=("LOW_HZ", "HIGH_HZ"),
        help="Fixed beamforming band (default 4000 6000)",
    )
    parser.add_argument(
        "--harmonics",
        action="store_true",
        help="Beamform each call's selected harmonics instead of --band",
    )
    args = parser.parse_args()

    session = SessionFiles(args.session_dir)
    annotations_path = args.annotations or session.annotations
    annotations = [
        a for a in load_annotations(annotations_path) if a.t2 > args.start and a.t1 < args.end
    ]
    if not annotations:
        raise SystemExit(
            f"No annotations between {args.start} and {args.end} s in {annotations_path}"
        )
    output_path = args.output or session.session_dir / f"demo_{args.start:g}-{args.end:g}s.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    band_hz = None if args.harmonics else (float(args.band[0]), float(args.band[1]))
    render_video(session, annotations, args.start, args.end, output_path, band_hz)


if __name__ == "__main__":
    main()
