"""Export an interactive web player for a demo clip with calibrated beamforming.

Instead of burning overlays into a video (make_demo_video.py), this writes a
folder that plays the plain camera clip in a native <video> element and draws
everything else live on canvases from exported data:

- per-call 10 Hz SRP-PHAT maps on the calibrated image grid (tinted heatmap,
  half-power contour, peak marker), from a fixed band (default 4–6 kHz)
- per-source crop tracks: corner brackets on the wide view and zoomed crops
  drawn straight from the video element
- the SNR spectrogram with the annotations, a playhead, and click-to-seek

Output folder (default results/blog_demo/player/):
- index.html: self-contained (data and spectrogram inlined); open from disk
- clip.mp4: the [start, end] cut of the session's stitched output.mp4

Usage:
    conda run -n nature_sense python make_demo_player.py <session_dir> --start 12 --end 25 \
        [--band 4000 6000] [--annotations annotations.json] [--output-dir results/blog_demo/player]
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from pathlib import Path

import cv2
import matplotlib.cm as cm
import numpy as np

from harmonic_selection import (
    CallAnnotation,
    MultichannelSpectrogram,
    compute_spectrogram,
    load_annotations,
)
from make_demo_video import (
    BEAMFORMING_RATE_HZ,
    CROP_SOURCE_SIZE,
    DEFAULT_BAND_HZ,
    FADE_S,
    FOCUS_DISTANCE_M,
    GRID_STEP_PX,
    HEATMAP_MAX_ALPHA,
    MIN_AGREEMENT,
    OUTPUT_FPS,
    SOURCE_COLORS_BGR,
    SPECTROGRAM_MAX_HZ,
    WINDOW_S,
    CallMask,
    CallResult,
    band_call_mask,
    beamform_calls,
    build_tracks,
    load_audio_with_context,
)
from session import SessionFiles

PLAYER_TEMPLATE_PATH = Path(__file__).parent / "templates" / "demo_player.html"
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "results" / "blog_demo" / "player"
DATA_PLACEHOLDER = "/*__PLAYER_DATA__*/null"


def bgr_to_hex(color: tuple[int, int, int]) -> str:
    return f"#{color[2]:02x}{color[1]:02x}{color[0]:02x}"


def encode_png(image_bgr: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def spectrogram_png(spectrogram: MultichannelSpectrogram, start_s: float, end_s: float) -> str:
    """SNR spectrogram (0–35 dB, magma) of the clip, 0–SPECTROGRAM_MAX_HZ, as a data URI."""
    frames = (spectrogram.times >= start_s) & (spectrogram.times <= end_s)
    keep_bins = spectrogram.frequencies <= SPECTROGRAM_MAX_HZ
    normalized = np.clip(spectrogram.snr_db[np.ix_(keep_bins, frames)] / 35.0, 0, 1)[::-1]
    rgb = (cm.magma(normalized)[:, :, :3] * 255).astype(np.uint8)
    return encode_png(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def export_method(
    name: str,
    calls: list[CallResult],
    labels: list[str],
    frame_times: np.ndarray,
    image_size: tuple[int, int],
) -> dict:
    """Calls (annotation, bins used, 10 Hz maps as base64 uint8) and per-source crop tracks."""
    exported_calls = []
    for call in calls:
        call_mask = call.call_mask
        annotation = call_mask.annotation
        exported_calls.append(
            {
                "label": annotation.label,
                "t1": annotation.t1,
                "t2": annotation.t2,
                "f1": annotation.f1,
                "f2": annotation.f2,
                "bins": call_mask.description,
                "samples": [
                    {
                        "t": sample.time_s,
                        "peak": [round(sample.peak_pixel[0], 1), round(sample.peak_pixel[1], 1)],
                        "agreement": round(sample.agreement, 3),
                        "grid": base64.b64encode(
                            np.round(sample.intensity * 255).astype(np.uint8).tobytes()
                        ).decode("ascii"),
                    }
                    for sample in call.samples
                ],
            }
        )
    tracks = build_tracks(labels, calls, frame_times, image_size)
    return {
        "name": name,
        "calls": exported_calls,
        "tracks": {
            label: {
                "t0": float(frame_times[0]),
                "fps": OUTPUT_FPS,
                "x": [round(float(v), 1) for v in track[:, 0]],
                "y": [round(float(v), 1) for v in track[:, 1]],
            }
            for label, track in tracks.items()
        },
    }


def cut_clip(session: SessionFiles, start_s: float, end_s: float, output_path: Path) -> None:
    """Frame-accurate cut of the stitched video (with its audio) for the <video> element."""
    if not session.output.exists():
        raise SystemExit(f"{session.output} not found; run stitch.py first")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(session.output), "-ss", f"{start_s}", "-to", f"{end_s}",
            "-c:v", "libx264", "-preset", "slow", "-crf", "24", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            str(output_path),
        ],
        check=True,
    )  # fmt: skip


def build_player(
    session: SessionFiles,
    annotations: list[CallAnnotation],
    start_s: float,
    end_s: float,
    band_hz: tuple[float, float],
    output_dir: Path,
) -> None:
    labels = sorted({a.label for a in annotations})
    frame_times = start_s + np.arange(int(round((end_s - start_s) * OUTPUT_FPS)) + 1) / OUTPUT_FPS
    audio, sample_rate, audio_start_s = load_audio_with_context(
        session, annotations, start_s, end_s
    )
    spectrogram = compute_spectrogram(audio, sample_rate, audio_start_s, annotations)

    methods = {}
    image_size = (0, 0)
    mask_sets: dict[str, tuple[str, list[CallMask]]] = {
        "band": (
            f"{band_hz[0] / 1000:g}–{band_hz[1] / 1000:g} kHz band",
            [band_call_mask(spectrogram, annotation, *band_hz) for annotation in annotations],
        ),
    }
    for key, (name, call_masks) in mask_sets.items():
        print(f"Beamforming ({name})...")
        calls, image_size = beamform_calls(spectrogram, call_masks)
        methods[key] = export_method(name, calls, labels, frame_times, image_size)

    rows = int(np.ceil(image_size[1] / GRID_STEP_PX))
    cols = int(np.ceil(image_size[0] / GRID_STEP_PX))
    data = {
        "session": session.name,
        "start_s": start_s,
        "end_s": end_s,
        "image": {"width": image_size[0], "height": image_size[1]},
        "grid": {"rows": rows, "cols": cols, "step_px": GRID_STEP_PX},
        "crop": {"width": CROP_SOURCE_SIZE[0], "height": CROP_SOURCE_SIZE[1]},
        "settings": {
            "rate_hz": BEAMFORMING_RATE_HZ,
            "window_s": WINDOW_S,
            "focus_distance_m": FOCUS_DISTANCE_M,
            "min_agreement": MIN_AGREEMENT,
            "fade_s": FADE_S,
            "heatmap_max_alpha": HEATMAP_MAX_ALPHA,
        },
        "spectrogram": {
            "png": spectrogram_png(spectrogram, start_s, end_s),
            "max_hz": SPECTROGRAM_MAX_HZ,
        },
        "labels": [
            {"label": label, "color": bgr_to_hex(SOURCE_COLORS_BGR[i % len(SOURCE_COLORS_BGR)])}
            for i, label in enumerate(labels)
        ],
        "methods": methods,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    print("Cutting clip...")
    cut_clip(session, start_s, end_s, output_dir / "clip.mp4")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    template = PLAYER_TEMPLATE_PATH.read_text()
    if DATA_PLACEHOLDER not in template:
        raise RuntimeError(f"{PLAYER_TEMPLATE_PATH} is missing {DATA_PLACEHOLDER}")
    (output_dir / "index.html").write_text(template.replace(DATA_PLACEHOLDER, payload))
    print(f"Saved {output_dir / 'index.html'} ({len(payload) / 1e6:.1f} MB data) and clip.mp4")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("--start", type=float, required=True, help="Clip start (s, audio time)")
    parser.add_argument("--end", type=float, required=True, help="Clip end (s, audio time)")
    parser.add_argument(
        "--band",
        type=float,
        nargs=2,
        default=list(DEFAULT_BAND_HZ),
        metavar=("LOW_HZ", "HIGH_HZ"),
        help="Fixed beamforming band (default 4000 6000)",
    )
    parser.add_argument(
        "--annotations", type=Path, default=None, help="Default: <session>/annotations.json"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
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
    build_player(
        session,
        annotations,
        args.start,
        args.end,
        (float(args.band[0]), float(args.band[1])),
        args.output_dir,
    )


if __name__ == "__main__":
    main()
