"""Two-speaker alternating chirp test for Pico W + MAX98357A.

Auto-runs on boot. Plays a logarithmic swept-sine chirp (per-speaker f_start
-> f_end over CHIRP_DURATION_S, frequency rising exponentially in time),
alternating between the speakers wired to the SD_MODE pins in SPEAKERS,
repeating forever with REPEAT_PERIOD_S between chirps. All SD_MODE pins are
held low except for the currently-active speaker, so the inactive amps stay
muted.

Deploy:
    mpremote cp pico/main.py :main.py && mpremote reset
"""

import math
import struct
import time

from machine import I2S, Pin

SAMPLE_RATE_HZ = 96_000
CHIRP_DURATION_S = 0.1
AMPLITUDE = 0.5
FADE_S = 0.005
REPEAT_PERIOD_S = 3.0

# (sd_mode_gpio, f_start_hz, f_end_hz) per speaker.
SPEAKERS = (
    (0, 200, 8_000),
    (1, 500, 10_000),
)
BCLK_GPIO = 10
LRC_GPIO = 11
DIN_GPIO = 12

I2S_ID = 0
I2S_BITS = 16
I2S_BUF_BYTES = 8192

CHIRP_TAIL_PAD_MS = 20


def generate_chirp_bytes(f_start_hz: float, f_end_hz: float) -> bytes:
    """Build a stereo (L=R) 16-bit little-endian log-sweep chirp with linear fade in/out."""
    num_samples = int(SAMPLE_RATE_HZ * CHIRP_DURATION_S)
    fade_samples = max(1, int(SAMPLE_RATE_HZ * FADE_S))
    max_int = 32767
    # f(t) = f_start * (f_end/f_start)^(t/T); phase(t) = 2π * f_start * T / ln(ratio) * (ratio^(t/T) - 1).
    frequency_ratio = f_end_hz / f_start_hz
    log_frequency_ratio = math.log(frequency_ratio)
    phase_scale = 2.0 * math.pi * f_start_hz * CHIRP_DURATION_S / log_frequency_ratio

    buffer = bytearray(num_samples * 4)
    for sample_index in range(num_samples):
        time_s = sample_index / SAMPLE_RATE_HZ
        instantaneous_phase = phase_scale * (
            math.exp(log_frequency_ratio * time_s / CHIRP_DURATION_S) - 1.0
        )
        envelope = AMPLITUDE
        if sample_index < fade_samples:
            envelope *= sample_index / fade_samples
        elif sample_index > num_samples - fade_samples:
            envelope *= (num_samples - sample_index) / fade_samples
        sample_value = int(envelope * max_int * math.sin(instantaneous_phase))
        struct.pack_into("<hh", buffer, sample_index * 4, sample_value, sample_value)
    return bytes(buffer)


def main() -> None:
    mute_pins = [Pin(gpio, Pin.OUT, value=0) for gpio, _, _ in SPEAKERS]
    chirps = [generate_chirp_bytes(f_start, f_end) for _, f_start, f_end in SPEAKERS]
    audio_out = I2S(
        I2S_ID,
        sck=Pin(BCLK_GPIO),
        ws=Pin(LRC_GPIO),
        sd=Pin(DIN_GPIO),
        mode=I2S.TX,
        bits=I2S_BITS,
        format=I2S.STEREO,
        rate=SAMPLE_RATE_HZ,
        ibuf=I2S_BUF_BYTES,
    )

    chirp_duration_ms = int(CHIRP_DURATION_S * 1000) + CHIRP_TAIL_PAD_MS
    gap_ms = max(0, int(REPEAT_PERIOD_S * 1000) - chirp_duration_ms)

    time.sleep_ms(200)
    active_speaker_index = 0
    while True:
        for index, mute_pin in enumerate(mute_pins):
            mute_pin.value(1 if index == active_speaker_index else 0)
        audio_out.write(chirps[active_speaker_index])
        time.sleep_ms(chirp_duration_ms)
        mute_pins[active_speaker_index].value(0)
        active_speaker_index = (active_speaker_index + 1) % len(mute_pins)
        if gap_ms > 0:
            time.sleep_ms(gap_ms)


main()
