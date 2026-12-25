"""Find heartbeats (R peaks) in an ECG signal, following the Pan-Tompkins idea."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from .data import FS

QRS_BAND = butter(2, [5, 18], btype="bandpass", fs=FS, output="sos")
CLEAN_BAND = butter(2, [0.5, 40], btype="bandpass", fs=FS, output="sos")


def clean(signal):
    """Remove slow baseline drift and high-frequency noise."""
    return sosfiltfilt(CLEAN_BAND, signal)


def find_beats(signal):
    """Return the sample index of every heartbeat found in the signal."""
    # 1. Keep the frequencies where the sharp QRS spike is strongest.
    band = sosfiltfilt(QRS_BAND, signal)
    # 2. The slope is steep in a QRS. Squaring makes steep parts stand out.
    energy = uniform_filter1d(np.gradient(band) ** 2, int(0.12 * FS))
    # 3. Candidate beats are energy peaks at least 0.25 s apart.
    peaks, _ = find_peaks(energy, distance=int(0.25 * FS))

    # 4. Accept a peak if it is high compared with the last beats and the noise.
    start = energy[: 8 * FS]
    beat_level = np.median([part.max() for part in np.array_split(start, 8)])
    noise_level = np.median(start)
    beats, gaps, skipped = [], [], []
    for peak in peaks:
        height = energy[peak]
        threshold = noise_level + 0.25 * (beat_level - noise_level)
        # If a beat seems to be missing, look again with a lower threshold.
        if beats and gaps and skipped and peak - beats[-1] > 1.6 * np.mean(gaps[-8:]):
            best = max(skipped, key=lambda p: energy[p])
            if energy[best] > 0.4 * threshold and best - beats[-1] > 0.3 * FS:
                gaps.append(best - beats[-1])
                beats.append(best)
                beat_level += 0.25 * (min(energy[best], 3 * beat_level) - beat_level)
            skipped = []
        if height > threshold:
            if beats:
                gaps.append(peak - beats[-1])
            beats.append(peak)
            skipped = []
            beat_level += 0.125 * (min(height, 3 * beat_level) - beat_level)
        else:
            skipped.append(peak)
            noise_level += 0.125 * (height - noise_level)

    # 5. Move each beat to the largest deflection close to the energy peak.
    reach = int(0.1 * FS)
    exact = [max(b - reach, 0) + int(np.argmax(np.abs(band[max(b - reach, 0): b + reach]))) for b in beats]
    return np.array(sorted(set(exact)), dtype=int)


def match(found, truth, tolerance=int(0.15 * FS)):
    """Pair found beats with labelled beats that lie within 150 ms.

    Returns index pairs (found, truth). Each beat is used once.
    """
    pairs, j = [], 0
    for i, position in enumerate(found):
        while j < len(truth) and truth[j] < position - tolerance:
            j += 1
        if j < len(truth) and abs(int(truth[j]) - int(position)) <= tolerance:
            pairs.append((i, j))
            j += 1
    return np.array(pairs, dtype=int).reshape(-1, 2)
