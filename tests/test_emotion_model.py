import wave

import numpy as np
import pytest

from emotion_model import predict_emotion

LABELS = {"Neutral", "Happy", "Angry", "Sad"}


def write_wav(path, rate, channels, seconds=1.0):
    t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
    mono = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(np.repeat(mono, channels).tobytes())
    return str(path)


@pytest.fixture
def clip(tmp_path):
    return write_wav(tmp_path / "tone.wav", rate=16000, channels=1)


def test_same_recording_gives_same_emotion(clip):
    assert len({predict_emotion(clip) for _ in range(20)}) == 1


def test_returns_only_labels_the_model_knows(clip):
    assert {predict_emotion(clip) for _ in range(20)} <= LABELS


def test_accepts_stereo_44khz_audio(tmp_path):
    path = write_wav(tmp_path / "stereo.wav", rate=44100, channels=2)
    assert predict_emotion(path) in LABELS


def test_missing_file_raises(tmp_path):
    with pytest.raises(RuntimeError):
        predict_emotion(str(tmp_path / "nope.wav"))
