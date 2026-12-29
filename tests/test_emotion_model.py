import wave

import numpy as np
import pytest

import emotion_model
from emotion_model import predict_emotion

LABELS = {"Neutral", "Happy", "Angry", "Sad"}
ANSWERS = LABELS | {"Unsure"}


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
    assert {predict_emotion(clip) for _ in range(20)} <= ANSWERS


def test_accepts_stereo_44khz_audio(tmp_path):
    path = write_wav(tmp_path / "stereo.wav", rate=44100, channels=2)
    assert predict_emotion(path) in ANSWERS


def test_missing_file_raises(tmp_path):
    with pytest.raises(RuntimeError):
        predict_emotion(str(tmp_path / "nope.wav"))


def test_scores_cover_all_four_emotions(clip):
    scores = emotion_model.predict_emotion_scores(clip)
    assert set(scores) == LABELS
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-4)


def test_clear_winner_is_named():
    scores = {"Neutral": 0.1, "Happy": 0.1, "Angry": 0.7, "Sad": 0.1}
    assert emotion_model.label_for(scores) == "Angry"


def test_close_scores_are_reported_as_unsure():
    scores = {"Neutral": 0.05, "Happy": 0.40, "Angry": 0.45, "Sad": 0.10}
    assert emotion_model.label_for(scores) == "Unsure"


def test_loads_the_model_trained_for_this_app():
    assert emotion_model.MODEL_ID == "anish0/wav2vec2-base-emotion-4class"
    assert len(emotion_model.MODEL_REVISION) == 40
