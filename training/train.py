"""Fine-tune wav2vec2-base on CREMA-D for Neutral, Happy, Angry and Sad.

Run from the repository root:
    python -m training.train --data <CREMA-D>/AudioWAV --out <model folder>
"""
import argparse
import json
import os
import random
import time

import numpy as np
import soundfile as sf
import torch
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    get_linear_schedule_with_warmup,
)

from training.dataset import LABEL_IDS, label_for_file, split_by_actor

BASE_MODEL = "facebook/wav2vec2-base"
BASE_REVISION = "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8"
SAMPLE_RATE = 16000
MAX_SAMPLES = 4 * SAMPLE_RATE


def load(folder, names):
    clips = []
    for name in names:
        audio, rate = sf.read(f"{folder}/{name}", dtype="float32")
        assert rate == SAMPLE_RATE and audio.ndim == 1, name
        clips.append((audio, LABEL_IDS[label_for_file(name)]))
    return clips


def add_noise(audio):
    """Mix in faint noise so the model does not rely on a silent studio."""
    snr_db = random.uniform(15, 40)
    level = np.sqrt(np.mean(audio**2)) / (10 ** (snr_db / 20))
    return audio + np.random.normal(0, level, len(audio)).astype("float32")


def batches(clips, size, extractor, training):
    order = list(range(len(clips)))
    if training:
        random.shuffle(order)
    for start in range(0, len(order), size):
        audios, labels = [], []
        for i in order[start : start + size]:
            audio, label = clips[i]
            audio = audio[:MAX_SAMPLES]
            if training and random.random() < 0.5:
                audio = add_noise(audio)
            audios.append(audio)
            labels.append(label)
        inputs = extractor(
            audios,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        yield inputs, torch.tensor(labels)


def evaluate(model, clips, extractor, device):
    """Return overall accuracy and the mean of the per-emotion recalls."""
    model.eval()
    truth, predicted = [], []
    with torch.no_grad():
        # One clip at a time, which is how the app runs the model.
        for inputs, labels in batches(clips, 1, extractor, training=False):
            logits = model(**inputs.to(device)).logits
            predicted.append(int(logits.argmax()))
            truth.append(int(labels))
    truth, predicted = np.array(truth), np.array(predicted)
    recalls = [(predicted[truth == i] == i).mean() for i in LABEL_IDS.values()]
    return float((truth == predicted).mean()), float(np.mean(recalls))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--max-clips", type=int, default=0, help="for a trial run")
    args = parser.parse_args()

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    names = [p for p in os.listdir(args.data) if p.endswith(".wav")]
    names = [n for n in names if label_for_file(n)]
    splits = split_by_actor(names)
    if args.max_clips:
        splits = {k: v[: args.max_clips] for k, v in splits.items()}
    print({k: len(v) for k, v in splits.items()}, flush=True)
    train, val = load(args.data, splits["train"]), load(args.data, splits["val"])

    extractor = AutoFeatureExtractor.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    id2label = {i: label for label, i in LABEL_IDS.items()}
    model = AutoModelForAudioClassification.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        num_labels=len(LABEL_IDS),
        id2label=id2label,
        label2id=LABEL_IDS,
    )
    model.freeze_feature_encoder()
    model.gradient_checkpointing_enable()
    model.to(device)

    head = [p for n, p in model.named_parameters() if not n.startswith("wav2vec2.")]
    body = [p for p in model.wav2vec2.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": body, "lr": 3e-5}, {"params": head, "lr": 5e-4}]
    )
    steps = args.epochs * (len(train) // (args.batch * args.accumulate) + 1)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)

    best, history = 0.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        started, total, count = time.time(), 0.0, 0
        for step, (inputs, labels) in enumerate(
            batches(train, args.batch, extractor, training=True), 1
        ):
            # Full precision on purpose: 16-bit maths gave NaN losses here.
            loss = model(**inputs.to(device), labels=labels.to(device)).loss
            if not torch.isfinite(loss):
                raise SystemExit(f"loss became {float(loss)} in epoch {epoch}")
            (loss / args.accumulate).backward()
            total, count = total + float(loss.detach()), count + 1
            if step % args.accumulate == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                schedule.step()
        accuracy, mean_recall = evaluate(model, val, extractor, device)
        row = {
            "epoch": epoch,
            "loss": round(total / count, 4),
            "val_accuracy": round(accuracy, 4),
            "val_mean_recall": round(mean_recall, 4),
            "seconds": round(time.time() - started),
        }
        if device == "cuda":
            row["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        history.append(row)
        print(row, flush=True)
        # The epoch is chosen on the validation actors only.
        if mean_recall > best:
            best = mean_recall
            model.save_pretrained(args.out)
            extractor.save_pretrained(args.out)
    with open(f"{args.out}/history.json", "w") as f:
        json.dump({"splits": splits, "history": history}, f, indent=1)


if __name__ == "__main__":
    main()
