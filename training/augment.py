"""Random changes that stop the model relying on how a clip was recorded.

Volume is not varied: the feature extractor rescales every clip, which would
undo it.
"""
import numpy as np

RATE = 16000


def add_noise(audio, rng):
    snr_db = rng.uniform(10, 40)
    level = np.sqrt(np.mean(audio**2)) / (10 ** (snr_db / 20))
    return audio + rng.normal(0, level, len(audio)).astype("float32")


def add_echo(audio, rng):
    """Imitate a room with a short, fading random echo."""
    length = int(RATE * rng.uniform(0.05, 0.3))
    impulse = rng.normal(0, 1, length) * np.exp(-6 * np.arange(length) / length)
    impulse *= rng.uniform(0.05, 0.25) / np.max(np.abs(impulse))
    impulse[0] = 1.0
    size = len(audio) + length
    out = np.fft.irfft(np.fft.rfft(audio, size) * np.fft.rfft(impulse, size), size)
    out = out[: len(audio)]
    out *= np.std(audio) / (np.std(out) + 1e-9)
    return out.astype("float32")


def pad_or_trim_silence(audio, rng):
    """Sometimes cut the quiet ends, then add up to a second of quiet to each."""
    if rng.random() < 0.5:
        loud = np.flatnonzero(np.abs(audio) > 0.02 * np.max(np.abs(audio)))
        if len(loud):
            audio = audio[loud[0] : loud[-1] + 1]
    before, after = rng.integers(0, RATE, size=2)
    return np.pad(audio, (before, after)).astype("float32")


def augment(audio, rng):
    audio = pad_or_trim_silence(audio, rng)
    if rng.random() < 0.4:
        audio = add_echo(audio, rng)
    if rng.random() < 0.6:
        audio = add_noise(audio, rng)
    return audio
