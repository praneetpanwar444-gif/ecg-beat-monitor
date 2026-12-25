"""Tests. The ones that need the database are skipped until it is downloaded."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from ecg.data import FOLDER, FS, TEST, TRAIN, read_beats, read_signal
from ecg.detect import clean, find_beats, match
from ecg.features import NAMES, beat_features

needs_data = pytest.mark.skipif(not (FOLDER / "100.dat").exists(), reason="run download_data.py first")
needs_model = pytest.mark.skipif(not (FOLDER.parent.parent / "results" / "model.joblib").exists(), reason="run train.py first")


def fake_ecg(beat_times, seconds, noise=0.02):
    """A simple made-up ECG: one narrow spike and one wide bump per beat."""
    t = np.arange(int(seconds * FS)) / FS
    signal = np.random.default_rng(0).normal(0, noise, len(t)) + 0.2 * np.sin(2 * np.pi * 0.2 * t)
    for b in beat_times:
        signal += np.exp(-((t - b) / 0.012) ** 2) + 0.25 * np.exp(-((t - b - 0.25) / 0.05) ** 2)
    return signal


def test_finds_every_beat_in_a_clean_signal():
    times = np.arange(0.6, 29.5, 0.8)
    found = find_beats(fake_ecg(times, 30))
    assert len(found) == len(times)
    assert np.abs(found / FS - times).max() < 0.03


def test_match_uses_each_beat_once():
    pairs = match([100, 110, 500], [105, 495, 900])
    assert pairs.tolist() == [[0, 0], [2, 1]]


def test_early_beat_has_short_gap_before_and_long_gap_after():
    times = list(np.arange(0.6, 20, 0.8))
    times[12] -= 0.3
    signal = fake_ecg(times, 21)
    rows, used = beat_features(clean(signal), find_beats(signal))
    early = rows[list(used).index(12)]
    assert early[NAMES.index("gap_before_ratio")] < 0.75
    assert early[NAMES.index("gap_after_ratio")] > 1.25


def test_no_recording_is_in_both_sets():
    assert not set(TRAIN) & set(TEST)
    assert len(TRAIN) == len(TEST) == 22


@needs_data
def test_reads_the_published_beat_counts_of_record_100():
    positions, classes = read_beats(100)
    assert len(read_signal(100)) == 650000
    assert np.bincount(classes).tolist() == [2239, 33, 1]


@needs_data
@needs_model
def test_live_result_agrees_with_the_stored_recording():
    import joblib

    from ecg.live import LiveMonitor
    model = joblib.load(FOLDER.parent.parent / "results" / "model.joblib")["model"]
    signal = read_signal(200)[: 90 * FS]
    monitor, live = LiveMonitor(model), []
    for i in range(0, len(signal), FS // 4):
        live += monitor.add(signal[i: i + FS // 4])
    beats = find_beats(signal)
    rows, used = beat_features(clean(signal), beats)
    stored = dict(zip(beats[used].tolist(), model.predict(rows).tolist()))
    pairs = match([p for p, _ in live], sorted(stored))
    same = sum(live[i][1] == stored[sorted(stored)[j]] for i, j in pairs)
    assert len(pairs) > 0.95 * len(stored)
    assert same > 0.95 * len(pairs)
