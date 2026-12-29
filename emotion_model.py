import torch
import whisper
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

# wav2vec2 fine-tuned on IEMOCAP for four emotions. The revision is pinned so
# that a rebuild always loads the same weights.
MODEL_ID = "superb/wav2vec2-base-superb-er"
MODEL_REVISION = "441a7599c3b22107314dcbd9166621c5c83f2cc5"
LABELS = {"neu": "Neutral", "hap": "Happy", "ang": "Angry", "sad": "Sad"}
SAMPLE_RATE = 16000

feature_extractor = AutoFeatureExtractor.from_pretrained(
    MODEL_ID, revision=MODEL_REVISION
)
model = AutoModelForAudioClassification.from_pretrained(
    MODEL_ID, revision=MODEL_REVISION
)
model.eval()


def predict_emotion(audio_path):
    audio = whisper.load_audio(audio_path, sr=SAMPLE_RATE)
    inputs = feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    return LABELS[model.config.id2label[int(logits.argmax())]]
