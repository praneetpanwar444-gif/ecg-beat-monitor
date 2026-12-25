"""Train the beat classifier and test it once on patients it has never seen.

python train.py --compare   compare models using only the training patients
python train.py             train the chosen model, test it and save it
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ecg.data import CLASSES, TEST, TRAIN, read_beats, read_signal
from ecg.detect import clean, find_beats, match
from ecg.features import NAMES, beat_features

RESULTS = Path(__file__).parent / "results"
MODELS = {
    "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
    "random forest": RandomForestClassifier(100, min_samples_leaf=10, class_weight="balanced_subsample", n_jobs=4, random_state=0),
    "gradient boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                                        class_weight="balanced", random_state=0),
}
CHOSEN = "gradient boosting"


def load(record):
    """Find the beats ourselves, then take each beat's class from the matching label."""
    signal = read_signal(record)
    found, (truth, classes) = find_beats(signal), read_beats(record)
    rows, used = beat_features(clean(signal), found)
    label_of = dict(match(found, truth))
    labels = np.array([classes[label_of[k]] if k in label_of else -1 for k in used])
    keep = labels >= 0
    lost = np.bincount(classes[classes >= 0], minlength=3) - np.bincount(labels[keep], minlength=3)
    return rows[keep], labels[keep], np.full(keep.sum(), record), lost


def load_all(records):
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(load, records))
    return [np.concatenate([p[i] for p in parts]) for i in range(3)] + [sum(p[3] for p in parts)]


def scores(truth, guess, lost=(0, 0, 0)):
    """Recall, precision and F1 per class. Beats the detector lost count as missed."""
    table = confusion_matrix(truth, guess, labels=[0, 1, 2])
    result = {}
    for c, name in enumerate(CLASSES):
        hit = table[c, c]
        recall, precision = hit / (table[c].sum() + lost[c]), hit / max(table[:, c].sum(), 1)
        result[name] = {"beats": int(table[c].sum() + lost[c]), "recall": round(recall, 3),
                        "precision": round(precision, 3), "f1": round(2 * recall * precision / max(recall + precision, 1e-9), 3)}
    result["accuracy"] = round(np.trace(table) / (table.sum() + sum(lost)), 4)
    result["macro_f1"] = round(float(np.mean([result[n]["f1"] for n in CLASSES])), 3)
    return result, table


def compare():
    x, y, patient, _ = load_all(TRAIN)
    print("training beats per class:", dict(zip(CLASSES, np.bincount(y).tolist())))
    out = {}
    for name, model in MODELS.items():
        guess = cross_val_predict(model, x, y, groups=patient, cv=GroupKFold(5))
        out[name] = scores(y, guess)[0]
        print(f"{name}: macro F1 {out[name]['macro_f1']}", {c: out[name][c]["f1"] for c in CLASSES})
    # The same model looks far better when beats of one patient are allowed in
    # both parts. That score is misleading, so it is kept only as a warning.
    guess = cross_val_predict(MODELS[CHOSEN], x, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    out["misleading: patients mixed"] = scores(y, guess)[0]
    print("patients mixed (misleading): macro F1", out["misleading: patients mixed"]["macro_f1"])
    (RESULTS / "model_comparison.json").write_text(json.dumps(out, indent=2))


def draw(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    share = table / table.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{table[i, j]:,}\n{share[i, j]:.1%}", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "black")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Model says", ylabel="Cardiologist label", title="Beats from 22 unseen test recordings")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=150)


def train_and_test():
    x, y, _, _ = load_all(TRAIN)
    model = MODELS[CHOSEN].fit(x, y)
    joblib.dump({"model": model, "features": NAMES, "classes": CLASSES}, RESULTS / "model.joblib")
    x, y, record, lost = load_all(TEST)
    guess = model.predict(x)
    result, table = scores(y, guess, lost)
    # Record 202 comes from the same person as training record 201, so the
    # score is also given without it.
    other = record != 202
    result["without_record_202"] = {k: v for k, v in scores(y[other], guess[other])[0].items() if k != "accuracy"}
    print(json.dumps(result, indent=2))
    print(table)
    (RESULTS / "test_scores.json").write_text(json.dumps(result, indent=2))
    draw(table)


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--compare", action="store_true")
    if options.parse_args().compare:
        compare()
    else:
        train_and_test()
