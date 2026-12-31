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

<img src="assets/logo.svg" alt="" width="72">

# 🎙️ Real-Time Emotion + Intent Recognizer using Speech

This project **transcribes**, **translates**, and **analyzes speech** for **emotion** and **intent**. Record or upload a clip and it returns the transcription, the detected language, an English translation, an emotion label, an intent label and a spoken summary.

## 🚀 Features

- 🔍 **Speech recognition and language detection**: OpenAI Whisper (`small`).
- 🌐 **Translation to English**: Whisper's own translate task, so no text is sent to a translation service.
- 😀 **Emotion recognition**: [`anish0/wav2vec2-base-emotion-4class`](https://huggingface.co/anish0/wav2vec2-base-emotion-4class), a wav2vec2 model fine-tuned for this project that reads the audio itself. It shows a score for each of `Neutral`, `Happy`, `Angry` and `Sad`, and answers `Unsure` when the top two scores are less than 0.2 apart. For non-commercial use only.
- 🧠 **Intent recognition**: zero-shot classification with `facebook/bart-large-mnli` on the English text. Labels: `question`, `command`, `greeting`, `complaint`, `feedback`, `help`.
- 🔊 **Spoken response**: Coqui TTS (`tts_models/en/ljspeech/tacotron2-DDC`).
- 📝 **Prediction logging**: appends each result to a CSV file.

---

## 🗣️ Speech recognition: `small` compared with `base`

| Measured | `base` | `small` |
|---|---|---|
| Word error rate, 100 acted English clips (CREMA-D, RAVDESS) | 5.1% | 3.4% |
| Median transcription time per English clip | 2.5 s | 8.9 s |
| Word error rate, 40 read Hindi clips (FLEURS) | 105% | 59% |

Lower is better. Times are from a laptop limited to 2 CPU threads, not from the hosted copy. The English clips are short, fixed sentences, so real speech will likely do worse. **Hindi is still poor**, and other languages have not been measured.

---

## 📊 Emotion model results

**Treat the emotion label as a rough guess. It is often wrong, even when its score is high.**

The model was fine-tuned from `facebook/wav2vec2-base` on [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) and [TESS](https://doi.org/10.5683/SP2/E8H2MF). The fairest test is [EMO-DB](https://audeering.github.io/datasets/datasets/emodb.html), which played no part in training or tuning. On its 339 listener-verified clips (German, acted) the top-scoring emotion was right on **249 (73.5%)**; the previously used `superb/wav2vec2-base-superb-er` got 186 (54.9%).

| True emotion | Clips | Predicted Neutral | Predicted Happy | Predicted Angry | Predicted Sad | Correct |
|---|---|---|---|---|---|---|
| Neutral | 79 | **37** | 18 | 10 | 14 | 46.8% |
| Happy | 71 | 0 | **69** | 2 | 0 | 97.2% |
| Angry | 127 | 0 | 46 | **81** | 0 | 63.8% |
| Sad | 62 | 0 | 0 | 0 | **62** | 100% |

Other measurements, which are less telling:

| Test set | Clips | This model | Previous model |
|---|---|---|---|
| CREMA-D, 14 actors held out (same sentences as training) | 748 | 84.2% | 43.2% |
| RAVDESS (used to choose the training epoch) | 672 | 66.7% | 44.0% |

- It recognizes neutral speech less well than the previous model did on EMO-DB, and often calls angry speech happy.
- All training and test audio is acted. It has not been measured on spontaneous speech or on everyday microphone recordings.
- It has no label for calm, fearful, disgusted or surprised speech. Those clips still get one of the four labels.

The other parts of the pipeline have not been measured.

### Reproducing

The training and evaluation code is in `training/`. The datasets are not included, and their licences apply: CREMA-D (Open Database License), TESS (CC BY-NC 4.0), RAVDESS (CC BY-NC-SA 4.0) and EMO-DB (CC0).

```bash
python -m training.train --data <CREMA-D>/AudioWAV --tess <TESS> --dev <RAVDESS> --out <model folder>
python -m training.evaluate --emodb <EMO-DB> --model <model folder>
```

Training also needs `soundfile` and `soxr`, and was run on a 4 GB GPU with a CUDA build of PyTorch.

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
├── training/                # Emotion model training and evaluation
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
