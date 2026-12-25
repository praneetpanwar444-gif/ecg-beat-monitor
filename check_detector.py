"""Compare the heartbeat detector with the beats that cardiologists labelled."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ecg.data import TEST, TRAIN, read_beats, read_signal
from ecg.detect import find_beats, match


def check(record):
    found, (truth, _) = find_beats(read_signal(record)), read_beats(record)
    return record, len(truth), len(found), len(match(found, truth))


def summary(rows):
    truth, found, hits = (sum(row[i] for row in rows) for i in (1, 2, 3))
    return {"records": len(rows), "labelled_beats": truth, "missed": truth - hits, "false_alarms": found - hits,
            "sensitivity": round(hits / truth, 4), "precision": round(hits / found, 4)}


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(check, TRAIN + TEST))
    for record, truth, found, hits in sorted(rows, key=lambda r: r[1] + r[2] - 2 * r[3])[-8:]:
        print(f"record {record}: missed {truth - hits}, false alarms {found - hits}, of {truth}")
    result = {"train_records": summary(rows[: len(TRAIN)]), "test_records": summary(rows[len(TRAIN):])}
    print(json.dumps(result, indent=2))
    Path(__file__).parent.joinpath("results", "detector.json").write_text(json.dumps(result, indent=2))
