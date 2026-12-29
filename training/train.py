"""Fine-tune wav2vec2-base for Neutral, Happy, Angry and Sad.

Trains on CREMA-D, plus TESS if given. With --dev, the epoch is chosen on
RAVDESS instead of the CREMA-D validation actors.

Run from the repository root:
    python -m training.train --data <CREMA-D>/AudioWAV --out <model folder> \
        --tess <TESS folder> --dev <RAVDESS folder>
"""
import argparse
import glob
import json
import os
import random
import time

import numpy as np
import soundfile as sf
import soxr
import torch
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    get_linear_schedule_with_warmup,
)

from training.augment import augment
from training.dataset import (
    LABEL_IDS,
    label_for_file,
    label_for_ravdess,
    label_for_tess,
    split_by_actor,
)

BASE_MODEL = "facebook/wav2vec2-base"
BASE_REVISION = "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8"
SAMPLE_RATE = 16000
MAX_SAMPLES = 6 * SAMPLE_RATE


def load(items):
    """Read (path, label) pairs as 16 kHz mono audio."""
    clips = []
    for path, label in items:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if rate != SAMPLE_RATE:
            audio = soxr.resample(audio, rate, SAMPLE_RATE).astype("float32")
        clips.append((audio, LABEL_IDS[label]))
    return clips


def batches(clips, size, extractor, training, rng=None):
    order = list(range(len(clips)))
    if training:
        random.shuffle(order)
    for start in range(0, len(order), size):
        audios, labels = [], []
        for i in order[start : start + size]:
            audio, label = clips[i]
            if training:
                audio = augment(audio, rng)
            audio = audio[:MAX_SAMPLES]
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
    parser.add_argument("--tess")
    parser.add_argument("--dev", help="RAVDESS folder used to choose the epoch")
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
    def crema(part):
        return [(f"{args.data}/{n}", label_for_file(n)) for n in splits[part]]

    train_items = crema("train")
    if args.tess:
        tess = sorted(glob.glob(f"{args.tess}/*.wav"))
        tess = [(p, label_for_tess(os.path.basename(p))) for p in tess]
        train_items += [item for item in tess if item[1]][: args.max_clips or None]
    train, val = load(train_items), load(crema("val"))
    dev = None
    if args.dev:
        paths = sorted(glob.glob(f"{args.dev}/**/*.wav", recursive=True))
        items = [(p, label_for_ravdess(os.path.basename(p))) for p in paths]
        dev = load([item for item in items if item[1]][: args.max_clips or None])
    print({"train": len(train), "val": len(val), "dev": len(dev or [])}, flush=True)
    rng = np.random.default_rng(0)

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
            batches(train, args.batch, extractor, True, rng), 1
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
        score = mean_recall
        if dev:
            accuracy, score = evaluate(model, dev, extractor, device)
            row["dev_accuracy"] = round(accuracy, 4)
            row["dev_mean_recall"] = round(score, 4)
        if device == "cuda":
            row["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        history.append(row)
        print(row, flush=True)
        # The final test sets play no part in choosing the epoch.
        if score > best:
            best = score
            model.save_pretrained(args.out)
            extractor.save_pretrained(args.out)
    with open(f"{args.out}/history.json", "w") as f:
        json.dump(
            {"splits": splits, "tess": bool(args.tess), "history": history},
            f,
            indent=1,
        )


if __name__ == "__main__":
    main()
