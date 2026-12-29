"""File labels and the speaker split for CREMA-D."""
import random

# Same order as the labels of the model the app used before.
LABEL_IDS = {"neu": 0, "hap": 1, "ang": 2, "sad": 3}
# This recording is documented by the dataset authors as having no audio.
BROKEN = {"1076_MTI_SAD_XX.wav"}
VAL_ACTORS = 14
TEST_ACTORS = 14


def label_for_file(name):
    """Return the acted emotion from a CREMA-D file name, or None."""
    label = name.split("_")[2].lower()
    return label if label in LABEL_IDS else None


def split_by_actor(names, seed=0):
    """Split clips so that each actor appears in only one part."""
    usable = sorted(n for n in names if label_for_file(n) and n not in BROKEN)
    actors = sorted({n.split("_")[0] for n in usable})
    random.Random(seed).shuffle(actors)
    part_of = dict.fromkeys(actors[:TEST_ACTORS], "test")
    part_of.update(dict.fromkeys(actors[TEST_ACTORS:TEST_ACTORS + VAL_ACTORS], "val"))
    splits = {"train": [], "val": [], "test": []}
    for name in usable:
        splits[part_of.get(name.split("_")[0], "train")].append(name)
    return splits
