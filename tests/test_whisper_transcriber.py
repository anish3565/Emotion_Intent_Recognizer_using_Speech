import pytest

import whisper_transcriber as wt


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def transcribe(path, **options):
        seen.append(options)
        return {"text": " Can you help me?", "language": options.get("language", "fr")}

    monkeypatch.setattr(wt.model, "transcribe", transcribe)
    return seen


def test_english_speech_is_not_translated_again(calls):
    assert wt.translate_to_english("clip.wav", " Hello", "en") == " Hello"
    assert calls == []


def test_other_languages_use_whisper_translation(calls):
    assert wt.translate_to_english("clip.wav", "Bonjour", "fr") == "Can you help me?"
    assert calls == [{"task": "translate", "language": "fr"}]


def test_empty_translation_is_not_passed_off_as_english(monkeypatch):
    monkeypatch.setattr(wt.model, "transcribe", lambda path, **o: {"text": "  "})
    assert wt.translate_to_english("clip.wav", "Bonjour", "fr") is None


def test_uses_the_small_whisper_model():
    # 768 is the audio encoder width of "small"; "base" is 512.
    assert wt.model.dims.n_audio_state == 768
