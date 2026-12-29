import torch
import whisper
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

# wav2vec2 fine-tuned on IEMOCAP for four emotions. The revision is pinned so
# that a rebuild always loads the same weights.
MODEL_ID = "superb/wav2vec2-base-superb-er"
MODEL_REVISION = "441a7599c3b22107314dcbd9166621c5c83f2cc5"
LABELS = {"neu": "Neutral", "hap": "Happy", "ang": "Angry", "sad": "Sad"}
SAMPLE_RATE = 16000
# If the two highest scores are closer than this, no emotion is named.
UNSURE_MARGIN = 0.2

feature_extractor = AutoFeatureExtractor.from_pretrained(
    MODEL_ID, revision=MODEL_REVISION
)
model = AutoModelForAudioClassification.from_pretrained(
    MODEL_ID, revision=MODEL_REVISION
)
model.eval()


def predict_emotion_scores(audio_path):
    """Return the model's score for each emotion. The scores add up to 1."""
    audio = whisper.load_audio(audio_path, sr=SAMPLE_RATE)
    inputs = feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    with torch.no_grad():
        probabilities = model(**inputs).logits.softmax(dim=-1)[0]
    return {
        LABELS[model.config.id2label[i]]: float(p)
        for i, p in enumerate(probabilities)
    }


def label_for(scores):
    """Name the highest-scoring emotion, or "Unsure" when it is a close call."""
    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    if scores[first] - scores[second] < UNSURE_MARGIN:
        return "Unsure"
    return first


def predict_emotion(audio_path):
    return label_for(predict_emotion_scores(audio_path))
