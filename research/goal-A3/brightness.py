"""A3 frozen whole-mix treble-power fraction, measured on complete 44.1 kHz stereo WAVs."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def brightness(path):
    pcm, rate = sf.read(path, always_2d=True, dtype="float64")
    if rate != 44100 or pcm.shape[1] != 2 or not len(pcm) or not np.isfinite(pcm).all():
        raise ValueError("Expected finite, nonempty 44.1 kHz stereo PCM")
    frame = 2048
    pcm = np.pad(pcm, ((0, -len(pcm) % frame), (0, 0)))
    frames = pcm.reshape(-1, frame, 2) * np.hanning(frame)[None, :, None]
    power = np.square(np.abs(np.fft.rfft(frames, axis=1))).sum(axis=(0, 2))
    total = power.sum()
    return float(power[np.fft.rfftfreq(frame, 1/rate) >= 4000].sum()/total) if total else 0.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    print(brightness(parser.parse_args().wav))
