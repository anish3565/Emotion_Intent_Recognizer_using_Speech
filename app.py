import glob
import os
import gradio as gr
from whisper_transcriber import transcribe_audio, translate_to_english
from emotion_model import label_for, predict_emotion_scores
from intent_model import predict_intent
from tts_response import generate_tts
from logger import log_prediction

APP_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = sorted(glob.glob(os.path.join(APP_DIR, "examples", "*.wav")))
# share=False: no public tunnel. The logo is served at /favicon.ico, where link
# previews and dashboards look for it.
LAUNCH_OPTIONS = {"share": False, "favicon_path": os.path.join(APP_DIR, "assets", "logo.svg")}


def failure(message, lang=""):
    return message, lang, "", "", None, "", None


def analyze(audio):
    try:
        if not audio:
            return failure("No audio received")

        audio_path = audio if isinstance(audio, str) else audio.name
        if not os.path.exists(audio_path):
            return failure("Audio file not found")

        # 1. Transcribe and detect language
        text, lang = transcribe_audio(audio_path)
        if not text:
            return failure("Transcription failed", lang)

        # 2. Translate to English
        english_text = translate_to_english(audio_path, text, lang)
        translated_text = english_text or "Translation unavailable"

        # 3. Predict emotion from raw audio
        scores = predict_emotion_scores(audio_path)
        emotion = label_for(scores)

        # 4. Predict intent from translated text
        intent = predict_intent(english_text or text) or "Unknown"

        # 5. Log all values
        log_prediction(lang, text, translated_text, emotion, intent)

        # 6. Generate TTS response
        if emotion == "Unsure":
            response_text = f"I am not sure about the emotion. Intent: {intent}."
        else:
            response_text = f"Detected emotion: {emotion}. Intent: {intent}."
        tts_path = generate_tts(response_text)

        return text, lang, translated_text, emotion, scores, intent, tts_path

    except Exception as e:
        return failure(f"Error: {str(e)}")

# Gradio UI setup
iface = gr.Interface(
    fn=analyze,
    inputs=gr.Audio(type="filepath", label="Upload or Record Audio"),
    outputs=[
        gr.Text(label="Original Transcription"),
        gr.Text(label="Detected Language"),
        gr.Text(label="Translated Text (English)"),
        gr.Text(label="Detected Emotion"),
        gr.Label(label="Emotion Scores", num_top_classes=4),
        gr.Text(label="Predicted Intent"),
        gr.Audio(label="Response Audio")
    ],
    title="🎙️ Real-Time Multilingual Speech Emotion + Intent Recognizer",
    description=(
        "Upload or record speech to detect emotion and intent. "
        "Supports multilingual input. Powered by Whisper, wav2vec2, BART and Coqui TTS. "
        "Emotion is limited to Neutral, Happy, Angry or Sad, "
        "and is often wrong, even when a score is high. "
        "The example clips are computer-generated speech."
    ),
    examples=EXAMPLES,
    cache_examples=False,
    flagging_mode="never",
)

if __name__ == "__main__":
    iface.launch(**LAUNCH_OPTIONS)