import numpy as np

from training.augment import add_echo, add_noise, augment, pad_or_trim_silence
from training.dataset import emodb_clips, label_for_tess

RATE = 16000


def tone(seconds=1.0):
    t = np.arange(int(RATE * seconds)) / RATE
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype("float32")


def test_noise_changes_the_sound_but_not_the_length():
    clip = tone()
    out = add_noise(clip, np.random.default_rng(0))
    assert out.shape == clip.shape and out.dtype == np.float32
    assert not np.array_equal(out, clip)


def test_echo_keeps_length_and_loudness():
    clip = tone()
    out = add_echo(clip, np.random.default_rng(0))
    assert out.shape == clip.shape and out.dtype == np.float32
    assert not np.array_equal(out, clip)
    np.testing.assert_allclose(np.std(out), np.std(clip), rtol=0.01)


def test_silence_is_added_at_the_ends_at_most_one_second_each():
    clip = tone()
    lengths = {
        len(pad_or_trim_silence(clip, np.random.default_rng(seed)))
        for seed in range(30)
    }
    assert max(lengths) <= len(clip) + 2 * RATE
    assert any(length > len(clip) for length in lengths)


def test_quiet_ends_can_be_cut_but_speech_is_kept():
    quiet = np.zeros(RATE, dtype="float32")
    clip = np.concatenate([quiet, tone(), quiet])
    lengths = [
        len(pad_or_trim_silence(clip, np.random.default_rng(seed)))
        for seed in range(30)
    ]
    assert min(lengths) < len(clip)
    assert min(lengths) >= RATE


def test_augment_is_finite_and_repeatable():
    first = augment(tone(), np.random.default_rng(3))
    second = augment(tone(), np.random.default_rng(3))
    np.testing.assert_array_equal(first, second)
    assert np.isfinite(first).all()


def test_tess_labels_come_from_the_file_name():
    assert label_for_tess("OAF_back_angry.wav") == "ang"
    assert label_for_tess("YAF_dog_happy.wav") == "hap"
    assert label_for_tess("OA_bite_neutral.wav") == "neu"
    assert label_for_tess("OAF_back_sad.wav") == "sad"
    assert label_for_tess("OAF_back_fear.wav") is None


def test_emodb_uses_only_the_listener_verified_clips(tmp_path):
    header = "file,emotion\n"
    (tmp_path / "db.emotion.categories.train.gold_standard.csv").write_text(
        header + "wav/a.wav,happiness\nwav/b.wav,fear\n"
    )
    (tmp_path / "db.emotion.categories.test.gold_standard.csv").write_text(
        header + "wav/c.wav,anger\n"
    )
    (tmp_path / "db.emotion.csv").write_text(header + "wav/d.wav,sadness\n")
    assert emodb_clips(str(tmp_path)) == [
        (f"{tmp_path}/wav/a.wav", "hap"),
        (f"{tmp_path}/wav/c.wav", "ang"),
    ]
