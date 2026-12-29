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
from training.dataset import (
    LABEL_IDS,
    emodb_clips,
    label_for_file,
    label_for_ravdess,
    label_for_tess,
    split_by_actor,
)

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
        if not total:
            continue
        right += row[truth]
        recalls.append(row[truth] / total)
        cells = "".join(str(row[n]).rjust(9) for n in names)
        print(truth.ljust(9) + cells + f"   {row[truth]}/{total}")
    print(f"overall {right}/{len(clips)} = {100 * right / len(clips):.1f}%")
    print(f"mean of the per-emotion rates {100 * sum(recalls) / len(recalls):.1f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crema")
    parser.add_argument("--ravdess")
    parser.add_argument("--emodb", help="folder holding EMO-DB 2.0.0")
    parser.add_argument("--voice", help="own clips, named like happy_1.wav")
    parser.add_argument("--model", help="leave out to measure the app's model")
    args = parser.parse_args()

    if args.model:
        extractor = AutoFeatureExtractor.from_pretrained(args.model)
        emotion_model.feature_extractor = extractor
        model = AutoModelForAudioClassification.from_pretrained(args.model)
        emotion_model.model = model.eval()

    if args.crema:
        names = [n for n in os.listdir(args.crema) if n.endswith(".wav")]
        test = split_by_actor([n for n in names if label_for_file(n)])["test"]
        clips = [(f"{args.crema}/{n}", label_for_file(n)) for n in test]
        report("CREMA-D, held-out actors", clips)

    if args.ravdess:
        paths = sorted(glob.glob(f"{args.ravdess}/**/*.wav", recursive=True))
        clips = [(p, label_for_ravdess(os.path.basename(p))) for p in paths]
        report("RAVDESS", [c for c in clips if c[1]])

    if args.emodb:
        report("EMO-DB", emodb_clips(args.emodb))

    if args.voice:
        clips = []
        for path in sorted(glob.glob(f"{args.voice}/*")):
            word = os.path.basename(path).split("_")[0].lower()
            clips.append((path, label_for_tess(f"{word}.wav")))
        report("Own recordings", [c for c in clips if c[1]])


if __name__ == "__main__":
    main()
