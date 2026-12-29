"""Measure an emotion model with the same code path the app uses.

Run from the repository root:
    python -m training.evaluate --crema <CREMA-D>/AudioWAV --ravdess <folder> \
        --model <model folder or Hugging Face id>
"""
import argparse
import glob
import os

from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

import emotion_model
from training.dataset import LABEL_IDS, label_for_file, split_by_actor

RAVDESS_CODES = {"01": "neu", "03": "hap", "04": "sad", "05": "ang"}


def report(title, clips):
    """Print a confusion table of the top-scoring emotion for (path, label) pairs."""
    names = [emotion_model.LABELS[label] for label in LABEL_IDS]
    table = {truth: dict.fromkeys(names, 0) for truth in names}
    for path, label in clips:
        scores = emotion_model.predict_emotion_scores(path)
        table[emotion_model.LABELS[label]][max(scores, key=scores.get)] += 1
    print(f"\n{title}: {len(clips)} clips")
    print("true     " + "".join(n.rjust(9) for n in names) + "   correct")
    recalls, right = [], 0
    for truth, row in table.items():
        total = sum(row.values())
        right += row[truth]
        recalls.append(row[truth] / total)
        cells = "".join(str(row[n]).rjust(9) for n in names)
        print(truth.ljust(9) + cells + f"   {row[truth]}/{total}")
    print(f"overall {right}/{len(clips)} = {100 * right / len(clips):.1f}%")
    print(f"mean of the four per-emotion rates {100 * sum(recalls) / 4:.1f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crema", required=True)
    parser.add_argument("--ravdess", required=True)
    parser.add_argument("--model", help="leave out to measure the app's model")
    args = parser.parse_args()

    if args.model:
        emotion_model.feature_extractor = AutoFeatureExtractor.from_pretrained(args.model)
        model = AutoModelForAudioClassification.from_pretrained(args.model)
        emotion_model.model = model.eval()

    names = [n for n in os.listdir(args.crema) if n.endswith(".wav")]
    test = split_by_actor([n for n in names if label_for_file(n)])["test"]
    report("CREMA-D, held-out actors", [(f"{args.crema}/{n}", label_for_file(n)) for n in test])

    ravdess = []
    for path in sorted(glob.glob(f"{args.ravdess}/**/*.wav", recursive=True)):
        code = os.path.basename(path).split("-")[2]
        if code in RAVDESS_CODES:
            ravdess.append((path, RAVDESS_CODES[code]))
    report("RAVDESS, never used in training", ravdess)


if __name__ == "__main__":
    main()
