"""Pick the harmonics of an annotated call that are useful for beamforming.

Annotations from viewer.py are loose time–frequency boxes. Inside a box, a
bleat is a harmonic stack (f0 and its integer multiples) sitting on wind and
other sheep. Beamforming the whole box mixes in that noise, and low harmonics
add almost no spatial information (their SRP-PHAT lobe covers most of the
frame). This module:

1. Estimates the per-frame fundamental f0(t) with a harmonic comb score that
   penalises energy at 1/2, 1/3 and 2/3 offsets (avoids octave errors).
2. Measures each harmonic's SNR against a noise floor taken from the
   un-annotated parts of the recording.
3. Keeps harmonics with median SNR >= MIN_HARMONIC_SNR_DB inside
   [MIN_FREQUENCY_HZ, MAX_FREQUENCY_HZ], and builds a time–frequency mask that
   follows k·f0(t) for those harmonics (only bins above BIN_SNR_FLOOR_DB).

The mask feeds masked_cross_spectral_matrix(), so the beamformer only sees the
bins that carry the call.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal as sp_signal
from scipy.ndimage import median_filter

STFT_SEGMENT_SAMPLES = 2048
"""46 ms at 44.1 kHz, 21.5 Hz bins. Needed to resolve the low bleat's ~130 Hz harmonic spacing;
at 1024 samples the Hann main lobe (±2 bins) leaks into the between-harmonic probes."""
F0_MIN_HZ = 80.0
F0_MAX_HZ = 1200.0
F0_STEP_HZ = 0.5
F0_TRACK_RANGE = (0.8, 1.25)
"""Per-frame f0 search range, relative to the call's overall f0."""
F0_TRACK_MEDIAN_FRAMES = 5
COMB_OFFSETS = (1 / 3, 1 / 2, 2 / 3)
"""Inter-harmonic offsets: energy there means the candidate is a multiple of the true f0."""
COMB_MIN_FREQUENCY_HZ = 200.0
COMB_MAX_FREQUENCY_HZ = 8000.0
SUBHARMONIC_PREFERENCE = 0.7
"""Pick the lowest f0 whose call-level comb score is at least this fraction of the best (avoids 2×–5× errors)."""
SUBHARMONIC_EVIDENCE_RATIO = 0.3
"""Keep f0 only if its odd harmonics carry ≥ this fraction of its even harmonics' SNR (else it is f0/2)."""
MIN_COMB_SCORE_DB = 3.0
"""Frames whose best comb score is below this have no clear harmonic stack; their f0 is interpolated."""
HARMONIC_HALF_WIDTH_BINS = 1
"""A harmonic occupies the STFT bins within ±1 bin (±21.5 Hz) of k·f0(t)."""

MIN_HARMONIC_SNR_DB = 10.0
MIN_FREQUENCY_HZ = 1000.0
"""Below ~1 kHz the 16-mic UMA-16 SRP-PHAT lobe covers >40% of the camera frame."""
MAX_FREQUENCY_HZ = 8000.0
BIN_SNR_FLOOR_DB = 6.0
"""Within a selected harmonic, drop time–frequency bins this close to the noise floor."""
FALLBACK_HARMONIC_COUNT = 3
"""If no harmonic passes the SNR test, keep this many of the strongest in range."""


@dataclass
class CallAnnotation:
    """One annotated call from viewer.py (times in seconds of audio, frequencies in Hz)."""

    t1: float
    t2: float
    f1: float
    f2: float
    label: str


def load_annotations(path: Path) -> list[CallAnnotation]:
    raw = json.loads(path.read_text())
    return [
        CallAnnotation(
            t1=float(item["t1"]),
            t2=float(item["t2"]),
            f1=float(item["f1"]),
            f2=float(item["f2"]),
            label=str(item.get("label", "")) or "?",
        )
        for item in raw
    ]


@dataclass
class MultichannelSpectrogram:
    frequencies: np.ndarray
    """(n_bins,) Hz."""
    times: np.ndarray
    """(n_frames,) seconds of audio (frame centers)."""
    spectra: np.ndarray
    """(n_channels, n_bins, n_frames) complex STFT."""
    snr_db: np.ndarray
    """(n_bins, n_frames) mic-averaged power over the per-bin noise floor, in dB."""


def compute_spectrogram(
    audio: np.ndarray,
    sample_rate_hz: float,
    start_time_s: float,
    annotations: list[CallAnnotation],
    noise_margin_s: float = 0.1,
) -> MultichannelSpectrogram:
    """STFT of all channels plus SNR against a noise floor from un-annotated frames.

    audio has shape (n_samples, n_channels) and starts at start_time_s.
    """
    frequencies, times, spectra = sp_signal.stft(
        audio.T.astype(np.float64),
        fs=sample_rate_hz,
        window="hann",
        nperseg=STFT_SEGMENT_SAMPLES,
        noverlap=STFT_SEGMENT_SAMPLES // 2,
        boundary=None,
        padded=False,
    )
    times = times + start_time_s
    power = np.mean(np.abs(spectra) ** 2, axis=0)
    inside_any_call = np.zeros(times.shape, dtype=bool)
    for annotation in annotations:
        inside_any_call |= (times >= annotation.t1 - noise_margin_s) & (
            times <= annotation.t2 + noise_margin_s
        )
    noise_frames = power[:, ~inside_any_call] if np.any(~inside_any_call) else power
    noise_floor = np.median(noise_frames, axis=1) + 1e-20
    snr_db = 10 * np.log10(power / noise_floor[:, None] + 1e-20)
    return MultichannelSpectrogram(frequencies, times, spectra, snr_db)


def _dilated_snr(spectrogram: MultichannelSpectrogram, frame_indices: np.ndarray) -> np.ndarray:
    """(n_bins, len(frame_indices)) SNR maxed over ±HARMONIC_HALF_WIDTH_BINS, so a harmonic between bins still counts."""
    columns = spectrogram.snr_db[:, frame_indices]
    dilated = columns.copy()
    for offset in range(1, HARMONIC_HALF_WIDTH_BINS + 1):
        dilated[offset:] = np.maximum(dilated[offset:], columns[:-offset])
        dilated[:-offset] = np.maximum(dilated[:-offset], columns[offset:])
    return dilated


def _lookup(dilated_snr: np.ndarray, bin_hz: float, query_hz: np.ndarray) -> np.ndarray:
    """SNR at query frequencies (any shape, last axis = frames); 0 dB outside the spectrum."""
    bins = np.rint(query_hz / bin_hz).astype(int)
    valid = (bins >= 0) & (bins < dilated_snr.shape[0])
    frame_columns = np.broadcast_to(np.arange(dilated_snr.shape[1]), bins.shape)
    values = np.zeros(bins.shape)
    values[valid] = dilated_snr[bins[valid], frame_columns[valid]]
    return values


def comb_scores(
    snr_db: np.ndarray,
    dilated_snr: np.ndarray,
    bin_hz: float,
    f0_candidates: np.ndarray,
    f_low_hz: float,
    f_high_hz: float,
) -> np.ndarray:
    """Harmonic comb score (dB), shape (n_candidates, n_frames).

    Mean SNR on k·f0 (harmonics inside [f_low_hz, f_high_hz]) minus the mean
    SNR at the COMB_OFFSETS between harmonics. A candidate at 2× or 3× the
    true f0 finds energy between its "harmonics" and is penalised. Harmonics
    are read from dilated_snr (±1 bin tolerance); the between-harmonic probes
    read the raw snr_db so they don't pick up the neighbouring harmonic's peak.
    """
    max_harmonic = int(f_high_hz // f0_candidates.min()) + 1
    harmonic_numbers = np.arange(1, max_harmonic + 1)
    harmonic_hz = f0_candidates[:, None] * harmonic_numbers[None, :]  # (candidates, harmonics)
    in_band = (harmonic_hz >= f_low_hz) & (harmonic_hz <= f_high_hz)
    counts = in_band.sum(axis=1)
    clipped_dilated = np.clip(dilated_snr, 0, None)
    clipped_raw = np.clip(snr_db, 0, None)
    frame_ones = np.ones(snr_db.shape[1])

    def mean_snr(table: np.ndarray, query_hz: np.ndarray) -> np.ndarray:
        values = _lookup(table, bin_hz, query_hz[:, :, None] * frame_ones)
        return (values * in_band[:, :, None]).sum(axis=1) / np.maximum(counts, 1)[:, None]

    on_harmonic = mean_snr(clipped_dilated, harmonic_hz)
    between = np.mean(
        [
            mean_snr(clipped_raw, f0_candidates[:, None] * (harmonic_numbers[None, :] + offset))
            for offset in COMB_OFFSETS
        ],
        axis=0,
    )
    scores = on_harmonic - between
    scores[counts < 2] = -np.inf
    return scores


def estimate_f0_track(
    spectrogram: MultichannelSpectrogram, annotation: CallAnnotation
) -> tuple[np.ndarray, np.ndarray, float]:
    """Returns (frame_indices, f0 per frame in Hz, overall call f0 in Hz)."""
    frame_indices = np.where(
        (spectrogram.times >= annotation.t1) & (spectrogram.times <= annotation.t2)
    )[0]
    f_low = max(annotation.f1, COMB_MIN_FREQUENCY_HZ)
    f_high = min(annotation.f2, COMB_MAX_FREQUENCY_HZ)
    candidates = np.arange(F0_MIN_HZ, F0_MAX_HZ, F0_STEP_HZ)
    bin_hz = float(spectrogram.frequencies[1])
    frame_scores = comb_scores(
        spectrogram.snr_db[:, frame_indices],
        _dilated_snr(spectrogram, frame_indices),
        bin_hz,
        candidates,
        f_low,
        f_high,
    )

    # Pass 1: one f0 for the whole call.
    # (a) An integer multiple m·f0 sits on a subset of the true harmonics and can
    #     score nearly as well as f0, so take the lowest candidate scoring within
    #     SUBHARMONIC_PREFERENCE of the best, refined to the local maximum above it.
    call_scores = np.mean(frame_scores, axis=1)
    first_good = int(np.flatnonzero(call_scores >= SUBHARMONIC_PREFERENCE * np.max(call_scores))[0])
    refine = (candidates >= candidates[first_good]) & (candidates <= candidates[first_good] * 1.15)
    call_f0 = float(candidates[refine][int(np.argmax(call_scores[refine]))])

    # (b) In noisy calls (a) can overshoot to f0/2. Check that the odd harmonics
    #     of the chosen f0 (which 2·f0 would not predict) rise above the
    #     between-harmonic baseline by at least SUBHARMONIC_EVIDENCE_RATIO of
    #     what the even ones do; otherwise double it. Raw (not dilated) SNR, so
    #     a dense comb can't collect broadband noise as evidence.
    raw = np.clip(spectrogram.snr_db[:, frame_indices], 0, None)

    def call_mean(query_hz: np.ndarray) -> float:
        query_hz = query_hz[(query_hz >= f_low) & (query_hz <= f_high)]
        if query_hz.size == 0:
            return 0.0
        return float(np.mean(_lookup(raw, bin_hz, query_hz[:, None] * np.ones(raw.shape[1]))))

    for _ in range(3):
        numbers = np.arange(1, int(f_high // call_f0) + 1)
        even = call_mean(call_f0 * numbers[numbers % 2 == 0])
        odd = call_mean(call_f0 * numbers[numbers % 2 == 1])
        baseline = call_mean(call_f0 * (numbers + 0.5))
        if even <= baseline or odd - baseline >= SUBHARMONIC_EVIDENCE_RATIO * (even - baseline):
            break
        doubled = (candidates >= 2 * call_f0 * 0.97) & (candidates <= 2 * call_f0 * 1.03)
        if not np.any(doubled):
            break
        call_f0 = float(candidates[doubled][int(np.argmax(call_scores[doubled]))])

    # Pass 2: per-frame f0 near the call f0, so the mask follows pitch glides and vibrato.
    near = (candidates >= call_f0 * F0_TRACK_RANGE[0]) & (candidates <= call_f0 * F0_TRACK_RANGE[1])
    local_scores = frame_scores[near]
    best_local = np.max(local_scores, axis=0)
    f0_track = np.where(
        best_local >= MIN_COMB_SCORE_DB, candidates[near][np.argmax(local_scores, axis=0)], np.nan
    )
    known = ~np.isnan(f0_track)
    if not np.any(known):
        f0_track[:] = call_f0
    else:
        f0_track = np.interp(np.arange(f0_track.size), np.flatnonzero(known), f0_track[known])
    f0_track = median_filter(
        f0_track, size=min(F0_TRACK_MEDIAN_FRAMES, f0_track.size), mode="nearest"
    )
    return frame_indices, f0_track, call_f0


@dataclass
class HarmonicInfo:
    number: int
    median_frequency_hz: float
    median_snr_db: float
    selected: bool


@dataclass
class HarmonicSelection:
    annotation: CallAnnotation
    call_f0_hz: float
    frame_indices: np.ndarray = field(repr=False)
    """Spectrogram frames inside the call."""
    f0_track_hz: np.ndarray = field(repr=False)
    harmonics: list[HarmonicInfo]
    mask: np.ndarray = field(repr=False)
    """(n_bins, len(frame_indices)) bool: bins used for beamforming."""
    used_fallback: bool

    @property
    def selected_numbers(self) -> list[int]:
        return [h.number for h in self.harmonics if h.selected]

    def summary(self) -> dict:
        return {
            "annotation": asdict(self.annotation),
            "call_f0_hz": self.call_f0_hz,
            "f0_track_range_hz": [float(self.f0_track_hz.min()), float(self.f0_track_hz.max())],
            "selected_harmonics": self.selected_numbers,
            "used_fallback": self.used_fallback,
            "masked_bins": int(self.mask.sum()),
            "harmonics": [asdict(h) for h in self.harmonics],
        }


def select_harmonics(
    spectrogram: MultichannelSpectrogram, annotation: CallAnnotation
) -> HarmonicSelection:
    frame_indices, f0_track, call_f0 = estimate_f0_track(spectrogram, annotation)
    f_high = min(annotation.f2, MAX_FREQUENCY_HZ)
    max_harmonic = int(f_high // max(call_f0, 1.0))

    harmonics: list[HarmonicInfo] = []
    dilated_snr = _dilated_snr(spectrogram, frame_indices)
    bin_hz = float(spectrogram.frequencies[1])
    for number in range(1, max_harmonic + 1):
        frequencies_hz = number * f0_track
        snr_per_frame = _lookup(dilated_snr, bin_hz, frequencies_hz)
        median_frequency = float(np.median(frequencies_hz))
        in_range = (
            annotation.f1 <= median_frequency <= f_high and median_frequency >= MIN_FREQUENCY_HZ
        )
        median_snr = float(np.median(snr_per_frame))
        harmonics.append(
            HarmonicInfo(
                number, median_frequency, median_snr, in_range and median_snr >= MIN_HARMONIC_SNR_DB
            )
        )

    used_fallback = False
    if not any(h.selected for h in harmonics):
        candidates = [
            h
            for h in harmonics
            if MIN_FREQUENCY_HZ <= h.median_frequency_hz <= f_high
            and h.median_frequency_hz >= annotation.f1
        ]
        for h in sorted(candidates, key=lambda h: h.median_snr_db, reverse=True)[
            :FALLBACK_HARMONIC_COUNT
        ]:
            h.selected = True
        used_fallback = True

    mask = np.zeros((spectrogram.frequencies.size, frame_indices.size), dtype=bool)
    for h in harmonics:
        if not h.selected:
            continue
        centers = np.rint(h.number * f0_track / bin_hz).astype(int)
        for offset in range(-HARMONIC_HALF_WIDTH_BINS, HARMONIC_HALF_WIDTH_BINS + 1):
            rows = np.clip(centers + offset, 0, spectrogram.frequencies.size - 1)
            mask[rows, np.arange(frame_indices.size)] = True
    mask &= spectrogram.snr_db[:, frame_indices] >= BIN_SNR_FLOOR_DB
    return HarmonicSelection(
        annotation, call_f0, frame_indices, f0_track, harmonics, mask, used_fallback
    )


def masked_cross_spectral_matrix(
    spectra: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """CSM per frequency bin, averaged only over the frames where the mask is set.

    spectra: (n_channels, n_bins, n_frames); mask: (n_bins, n_frames).
    Returns (bin_indices, csm) with csm[i, a, b] for bin bin_indices[i].
    Bins with no masked frames are dropped.
    """
    bin_indices = np.flatnonzero(mask.any(axis=1))
    weights = mask[bin_indices].astype(np.float64)  # (bins, frames)
    selected = spectra[:, bin_indices, :]  # (channels, bins, frames)
    csm = (
        np.einsum("aft,bft,ft->fab", selected, np.conj(selected), weights)
        / weights.sum(axis=1)[:, None, None]
    )
    return bin_indices, csm


def plot_harmonic_selection(
    spectrogram: MultichannelSpectrogram,
    selections: list[HarmonicSelection],
    output_path: Path,
    max_frequency_hz: float = 9000.0,
    context_s: float = 0.15,
) -> None:
    """One panel per call: SNR spectrogram with selected harmonic tracks (solid) and rejected ones (dotted)."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    columns = min(5, len(selections))
    rows = int(np.ceil(len(selections) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(3.6 * columns, 3.4 * rows), squeeze=False)
    keep_bins = spectrogram.frequencies <= max_frequency_hz
    for axis, selection in zip(axes.flat, selections, strict=False):
        annotation = selection.annotation
        frames = (spectrogram.times >= annotation.t1 - context_s) & (
            spectrogram.times <= annotation.t2 + context_s
        )
        axis.pcolormesh(
            spectrogram.times[frames],
            spectrogram.frequencies[keep_bins] / 1000,
            spectrogram.snr_db[np.ix_(keep_bins, frames)],
            vmin=0,
            vmax=35,
            cmap="magma",
            shading="nearest",
            rasterized=True,
        )
        call_times = spectrogram.times[selection.frame_indices]
        for harmonic in selection.harmonics:
            track_khz = harmonic.number * selection.f0_track_hz / 1000
            if harmonic.selected:
                axis.plot(call_times, track_khz, color="#3df5c0", linewidth=1.2)
            else:
                axis.plot(
                    call_times, track_khz, color="white", linewidth=0.6, linestyle=":", alpha=0.6
                )
        axis.add_patch(
            plt.Rectangle(
                (annotation.t1, annotation.f1 / 1000),
                annotation.t2 - annotation.t1,
                (min(annotation.f2, max_frequency_hz) - annotation.f1) / 1000,
                fill=False,
                edgecolor="#ffd23d",
                linewidth=1,
                linestyle="--",
            )
        )
        axis.set_ylim(0, max_frequency_hz / 1000)
        numbers = selection.selected_numbers
        axis.set_title(
            f"{annotation.label}  {annotation.t1:.2f}–{annotation.t2:.2f} s\n"
            f"f0≈{selection.call_f0_hz:.0f} Hz, harmonics {numbers[0]}–{numbers[-1]} ({len(numbers)})"
            if numbers
            else f"{annotation.label}  {annotation.t1:.2f} s: none selected",
            fontsize=9,
        )
        axis.tick_params(labelsize=7)
    for axis in list(axes.flat)[len(selections) :]:
        axis.axis("off")
    figure.supxlabel("time (s)", fontsize=9)
    figure.supylabel("frequency (kHz)", fontsize=9)
    figure.tight_layout()
    figure.savefig(output_path, dpi=130)
    plt.close(figure)
