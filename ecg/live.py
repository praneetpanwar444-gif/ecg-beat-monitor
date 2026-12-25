"""Run the detector and the classifier on a signal that arrives bit by bit."""
import numpy as np

from .data import FS
from .detect import clean, find_beats
from .features import AFTER, BEFORE, PatientHistory

WINDOW = 12 * FS   # the last 12 seconds are kept and searched again
SETTLE = FS        # a beat is accepted once a full second has followed it
SHORTEST = int(0.25 * FS)


class LiveMonitor:
    def __init__(self, model):
        self.model, self.history = model, PatientHistory()
        self.signal, self.offset = np.zeros(0), 0  # offset = samples already dropped
        self.beats = []

    def add(self, samples):
        """Add new samples. Return (position, class) for every newly judged beat."""
        self.signal = np.concatenate([self.signal, samples])
        extra = max(len(self.signal) - WINDOW, 0)
        self.signal, self.offset = self.signal[extra:], self.offset + extra
        if len(self.signal) < 4 * FS:
            return []

        smooth, judged = clean(self.signal), []
        for r in find_beats(self.signal):
            position = r + self.offset
            if r > len(self.signal) - SETTLE or (self.beats and position < self.beats[-1] + SHORTEST):
                continue
            self.beats = self.beats[-20:] + [position]
            if len(self.beats) < 3:
                continue
            # Judge the previous beat: its gap to the next beat is now known.
            previous, beat, following = self.beats[-3:]
            at = beat - self.offset
            if at >= BEFORE and at + AFTER <= len(self.signal):
                row = self.history.describe(smooth[at - BEFORE: at + AFTER],
                                            (beat - previous) / FS, (following - beat) / FS)
                judged.append((int(beat), int(self.model.predict(row[None])[0])))
        return judged

    def heart_rate(self):
        """Beats per minute, from the middle one of the last eight gaps."""
        gaps = np.diff(self.beats[-9:])
        return round(60 * FS / float(np.median(gaps))) if len(gaps) else None
