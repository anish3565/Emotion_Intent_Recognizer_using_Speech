import pytest

from training.dataset import LABEL_IDS, label_for_file, split_by_actor

NAMES = [
    f"{actor}_DFA_{emotion}_XX.wav"
    for actor in range(1001, 1092)
    for emotion in ("ANG", "HAP", "NEU", "SAD", "FEA", "DIS")
]


def test_label_ids_match_the_app_model():
    assert LABEL_IDS == {"neu": 0, "hap": 1, "ang": 2, "sad": 3}


@pytest.mark.parametrize(
    "name, label",
    [("1001_DFA_ANG_XX.wav", "ang"), ("1001_DFA_NEU_XX.wav", "neu")],
)
def test_label_comes_from_the_file_name(name, label):
    assert label_for_file(name) == label


def test_emotions_outside_the_four_are_skipped():
    assert label_for_file("1001_DFA_FEA_XX.wav") is None


def test_no_actor_is_in_two_splits():
    splits = split_by_actor(NAMES)
    actors = {k: {name.split("_")[0] for name in v} for k, v in splits.items()}
    assert not actors["train"] & actors["val"]
    assert not actors["train"] & actors["test"]
    assert not actors["val"] & actors["test"]
    assert [len(actors[k]) for k in ("train", "val", "test")] == [63, 14, 14]


def test_every_four_emotion_clip_is_used_once():
    used = [name for part in split_by_actor(NAMES).values() for name in part]
    assert sorted(used) == sorted(n for n in NAMES if label_for_file(n))


def test_split_is_the_same_every_run():
    assert split_by_actor(NAMES) == split_by_actor(list(reversed(NAMES)))
