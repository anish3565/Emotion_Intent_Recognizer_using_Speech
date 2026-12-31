import whisper

model = whisper.load_model("small")


def transcribe_audio(audio_path):
    result = model.transcribe(audio_path)
    return result["text"], result["language"]


def translate_to_english(audio_path, text, lang):
    """Return English text for the clip, or None if Whisper produces nothing."""
    if lang == "en":
        return text
    result = model.transcribe(audio_path, task="translate", language=lang)
    return result["text"].strip() or None
