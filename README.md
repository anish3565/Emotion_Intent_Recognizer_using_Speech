---
title: Emotion Intent Recognizer Using Speech
emoji: 📈
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 5.39.0
python_version: "3.10"
app_file: app.py
pinned: false
---

# 🎙️ Real-Time Emotion + Intent Recognizer using Speech

This project **transcribes**, **translates**, and **analyzes speech** for **emotion** and **intent**. Record or upload a clip and it returns the transcription, the detected language, an English translation, an emotion label, an intent label and a spoken summary.

## 🚀 Features

- 🔍 **Speech recognition and language detection**: OpenAI Whisper (`base`).
- 🌐 **Translation to English**: Whisper's own translate task, so no text is sent to a translation service.
- 😀 **Emotion recognition**: [`superb/wav2vec2-base-superb-er`](https://huggingface.co/superb/wav2vec2-base-superb-er), a wav2vec2 model that reads the audio itself. It shows a score for each of `Neutral`, `Happy`, `Angry` and `Sad`, and answers `Unsure` when the top two scores are less than 0.2 apart.
- 🧠 **Intent recognition**: zero-shot classification with `facebook/bart-large-mnli` on the English text. Labels: `question`, `command`, `greeting`, `complaint`, `feedback`, `help`.
- 🔊 **Spoken response**: Coqui TTS (`tts_models/en/ljspeech/tacotron2-DDC`).
- 📝 **Prediction logging**: appends each result to a CSV file.

---

## 📊 Emotion model results

**Treat the emotion label as a rough guess. It is often wrong, even when its score is high.**

Measured on the 1,440 speech clips of [RAVDESS](https://zenodo.org/records/1188976) (24 actors reading two English sentences). The model was not trained on this dataset.

On the 672 clips whose true emotion is one of the four labels, its top-scoring emotion was right on **296 (44.0%)**:

| True emotion | Clips | Predicted Neutral | Predicted Happy | Predicted Angry | Predicted Sad | Correct |
|---|---|---|---|---|---|---|
| Neutral | 96 | **59** | 10 | 27 | 0 | 61.5% |
| Happy | 192 | 31 | **44** | 117 | 0 | 22.9% |
| Angry | 192 | 4 | 5 | **183** | 0 | 95.3% |
| Sad | 192 | 55 | 69 | 58 | **10** | 5.2% |

- With the `Unsure` rule, it answers `Unsure` on 105 of the 672 clips and is right on 260 of the other 567 (45.9%), so the rule helps very little.
- It leans heavily towards `Angry`, and it rarely recognizes `Sad`.
- It has no label for calm, fearful, disgusted or surprised speech. Those clips still get one of the four labels, most often `Angry` for fearful, disgusted and surprised.
- The model was fine-tuned on IEMOCAP, which is English conversational speech recorded by actors. Results on other voices, microphones and languages have not been measured here.

The larger [`superb/hubert-large-superb-er`](https://huggingface.co/superb/hubert-large-superb-er) was tried on the same clips and was not used: it was right on 292 of 672, recognized none of the 96 neutral clips, and ran about twice as slowly.

The other parts of the pipeline have not been measured.

---

## 🛠️ File Structure

```
├── app.py                   # Gradio UI and pipeline
├── emotion_model.py         # wav2vec2 emotion classification
├── intent_model.py          # BART zero-shot intent classification
├── logger.py                # CSV logging
├── tts_response.py          # Coqui TTS response audio
├── whisper_transcriber.py   # Whisper transcription, language detection and translation
├── examples/                # Computer-generated clips to try
├── tests/                   # Automated tests
├── pytest.ini
├── requirements.txt
├── .python-version
└── README.md
```

---

## 📦 Requirements

- Python 3.10
- [FFmpeg](https://ffmpeg.org/download.html), including `ffprobe`, on your `PATH`

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
python app.py
```

Then open http://127.0.0.1:7860. The app does not create a public link.

Two example clips are included. They are computer-generated speech (Coqui TTS), so their emotion scores say nothing about how the model does on people.

The first run downloads the Whisper, emotion, intent and speech models, which takes a few gigabytes and several minutes.

## 🧪 Tests

```bash
pip install pytest
pytest
```

---

## 📂 Logs and privacy

`logger.py` appends each result to `logs/predictions.csv` with:

* Timestamp
* Language
* Original text
* Translated text
* Predicted emotion
* Predicted intent

The file holds what was said, so `logs/` is ignored by Git. On a hosted copy, the log is written on the server.

Reply audio is written to a new file in `audio/` for each request, and replies older than an hour are removed on the next request.

---

## 📬 Contact & Author

**Anish Tripathi**
🔹 AI/ML Developer | LLM Engineering | Semantic Search | Vector DBs | RAG Workflows
🔗 [GitHub](https://github.com/anish3565)
📧 [tripathianish12@gmail.com](mailto:tripathianish12@gmail.com)
