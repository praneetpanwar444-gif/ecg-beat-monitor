"""Read MIT-BIH recordings and group their beat labels into three classes."""
from pathlib import Path

import numpy as np

FS = 360  # samples per second in this database
FOLDER = Path(__file__).parent.parent / "data" / "mitdb"

CLASSES = ["Normal", "Supraventricular", "Ventricular"]

# Annotation code -> class. Codes come from the WFDB annotation format.
# 0 = normal and bundle branch block beats, 1 = early beats from above the
# ventricles, 2 = beats from the ventricles (fusion beats are counted here).
BEAT_CLASS = {1: 0, 2: 0, 3: 0, 34: 0, 11: 0,
              8: 1, 4: 1, 7: 1, 9: 1,
              5: 2, 10: 2, 6: 2}
OTHER_BEATS = {12, 38, 13, 25, 30, 35, 41}  # paced, unclassifiable and rare beats

# The usual patient split for this database (de Chazal et al., 2004). The four
# recordings with pacemakers (102, 104, 107, 217) are left out.
TRAIN = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122,
         124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
TEST = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
        212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]


def read_signal(record, folder=FOLDER):
    """Return lead MLII in millivolts (or the first lead if there is no MLII)."""
    header = (Path(folder) / f"{record}.hea").read_text().splitlines()
    channels, length = int(header[0].split()[1]), int(header[0].split()[3])
    leads = [line.split() for line in header[1: 1 + channels]]
    if channels != 2 or any(lead[1] != "212" for lead in leads):
        raise ValueError(f"{record}: unexpected signal format")
    use = 1 if leads[1][-1] == "MLII" else 0
    gain, zero = float(leads[use][2].split("(")[0].split("/")[0]), int(leads[use][4])
    # Format 212 packs two 12-bit samples, one per lead, into three bytes.
    raw = np.fromfile(Path(folder) / f"{record}.dat", dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    samples = raw[:, 0] | ((raw[:, 1] & 0x0F) << 8) if use == 0 else raw[:, 2] | ((raw[:, 1] & 0xF0) << 4)
    samples[samples > 2047] -= 4096
    return (samples[:length] - zero) / gain


def read_beats(record, folder=FOLDER):
    """Return beat positions and classes. Class -1 marks a beat we do not classify."""
    words = np.fromfile(Path(folder) / f"{record}.atr", dtype="<u2")
    time, i, positions, classes = 0, 0, [], []
    while i < len(words):
        code, step = int(words[i]) >> 10, int(words[i]) & 1023
        i += 1
        if code == 0 and step == 0:
            break
        if code == 59:  # long gap: the next two words hold the time step
            gap = (int(words[i]) << 16) | int(words[i + 1])
            time += gap - (1 << 32) if gap >= 1 << 31 else gap
            i += 2
        elif code == 63:  # text note: skip it
            i += (step + 1) // 2
        elif code < 50:
            time += step
            if code in BEAT_CLASS or code in OTHER_BEATS:
                positions.append(time)
                classes.append(BEAT_CLASS.get(code, -1))
    return np.array(positions), np.array(classes)
