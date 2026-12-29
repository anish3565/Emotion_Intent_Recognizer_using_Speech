import os
import tempfile
import time
from TTS.api import TTS

# Creating the audio output folder to save audios
AUDIO_DIR = "audio"
os.makedirs(AUDIO_DIR, exist_ok=True)
KEEP_SECONDS = 60 * 60

# Initialize the TTS model
tts_model = TTS(model_name="tts_models/en/ljspeech/tacotron2-DDC", progress_bar=False)


def remove_old_replies():
    cutoff = time.time() - KEEP_SECONDS
    for entry in os.scandir(AUDIO_DIR):
        if entry.name.startswith("reply_") and entry.stat().st_mtime < cutoff:
            os.remove(entry.path)


def generate_tts(text):
    """Speak the text into a new file, so requests never share one."""
    remove_old_replies()
    handle, output_path = tempfile.mkstemp(
        prefix="reply_", suffix=".wav", dir=AUDIO_DIR
    )
    os.close(handle)
    tts_model.tts_to_file(text=text, file_path=output_path)
    return output_path
