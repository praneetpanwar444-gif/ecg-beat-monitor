"""Describe each heartbeat with numbers that a model can learn from."""
from collections import deque

import numpy as np

from .data import FS

BEFORE, AFTER = int(0.25 * FS), int(0.40 * FS)  # part of the signal kept around each beat
HISTORY = 40  # earlier beats used to learn what is usual for this patient
REFRESH = 10  # the patient's usual beat shape is updated every 10 beats

TIMING = ["gap_before", "gap_after", "gap_before_ratio", "gap_after_ratio", "gap_change", "gap_spread"]
SHAPE = ["qrs_width", "height_ratio", "energy_ratio", "similarity", "qrs_similarity", "p_wave_similarity"]
WAVE = [f"wave_{i}" for i in range(24)]
NAMES = TIMING + SHAPE + WAVE
EDGES = np.linspace(0, BEFORE + AFTER, len(WAVE) + 1).astype(int)
QRS = slice(BEFORE - int(0.10 * FS), BEFORE + int(0.10 * FS))
P_WAVE = slice(BEFORE - int(0.22 * FS), BEFORE - int(0.06 * FS))


def similarity(a, b):
    """Correlation between two pieces of signal: 1 means the same shape."""
    a, b = a - a.mean(), b - b.mean()
    size = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / size) if size > 0 else 0.0


class PatientHistory:
    """Remembers a patient's recent beats, so each new beat is compared with them.

    It needs only past beats and the gap to the next beat. The same code
    therefore runs on a stored recording and on a live signal.
    """

    def __init__(self):
        self.waves, self.gaps = deque(maxlen=HISTORY), deque(maxlen=HISTORY)
        self.count, self.usual = 0, None

    def describe(self, wave, before, after):
        """Return the features of one beat. Gaps to its neighbours are in seconds."""
        wave = wave - np.median(wave)
        self.waves.append(wave)
        self.gaps.append(before)
        if self.count < REFRESH or self.count % REFRESH == 0:
            self.usual = np.median(np.array(self.waves), axis=0)
        self.count += 1

        gaps = np.array(self.gaps)
        typical = np.median(gaps)
        timing = [before, after, before / typical, after / typical, after / before, gaps.std() / typical]

        qrs, usual_qrs = wave[QRS], self.usual[QRS]
        slope = np.abs(np.diff(qrs))
        steep = np.flatnonzero(slope > 0.25 * slope.max())
        width = (steep[-1] - steep[0]) / FS if len(steep) else 0.0
        usual_height = (usual_qrs.max() - usual_qrs.min()) or 1.0
        shape = [width, (qrs.max() - qrs.min()) / usual_height,
                 np.sqrt((wave @ wave) / ((self.usual @ self.usual) or 1.0)),
                 similarity(wave, self.usual), similarity(qrs, usual_qrs),
                 similarity(wave[P_WAVE], self.usual[P_WAVE])]

        steps = np.add.reduceat(wave, EDGES[:-1]) / np.diff(EDGES) / usual_height
        return np.concatenate([timing, shape, steps]).astype(np.float32)


def beat_features(signal, beats):
    """Return one row of features per beat, plus the index of each beat used."""
    history, rows, used = PatientHistory(), [], []
    for k in range(1, len(beats) - 1):
        r = beats[k]
        if r >= BEFORE and r + AFTER <= len(signal):
            rows.append(history.describe(signal[r - BEFORE: r + AFTER],
                                         (r - beats[k - 1]) / FS, (beats[k + 1] - r) / FS))
            used.append(k)
    return np.array(rows, dtype=np.float32).reshape(-1, len(NAMES)), np.array(used, dtype=int)
