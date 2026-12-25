# ECG beat monitor

Finds heartbeats in an ECG, sorts each beat into normal, supraventricular or ventricular, and shows the result on a live dashboard. It is trained and tested on the public [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/).

This is a student project, built with AI coding assistance. It is not a medical device.

![Dashboard](results/dashboard.jpg)

## Results

All results are on 22 test recordings that were not used for training.

**Finding heartbeats:** 99.86% of 49,712 labelled beats found, with 99.89% precision (71 missed, 56 false alarms).

**Classifying them**, using the beats that the detector found:

| Beat type | Labelled beats | Found (recall) | Correct when flagged (precision) | F1 |
|---|---|---|---|---|
| Normal | 44,259 | 96.7% | 96.3% | 0.965 |
| Ventricular | 3,609 | 92.9% | 81.6% | 0.869 |
| Supraventricular | 1,837 | 14.5% | 26.3% | 0.187 |

Beats that the detector missed count as missed here. The confusion matrix in `results/` leaves them out, so its percentages are slightly higher.

## What does not work yet

- **Supraventricular beats are mostly missed.** They look almost like normal beats and differ mainly in timing. Also, 1,382 of the 1,837 test examples come from one recording (232). Early beats are so common there that they probably look usual to a model that compares each beat with the patient's own recent beats.
- **Ventricular flutter confuses the detector.** In training recording 207 it reports 376 extra beats.
- **One person is in both sets.** Test recording 202 comes from the same person as training recording 201. This is part of the usual split for this database. Without 202, ventricular recall is 94.0% on the beats that were found.
- The data comes from 47 people recorded between 1975 and 1979. Nothing here has been tried on a real sensor.

## Why the split matters

Beats from one person look alike. If they are in both the training and the test part, the score looks far better than it really is. The same model, on the training recordings only:

| How the beats were split (5-fold) | Accuracy | Macro F1 |
|---|---|---|
| By patient | 93.0% | 0.70 |
| Randomly, so patients are mixed | 99.1% | 0.95 |

Only the first number says how the model does on a new patient.

## How it works

1. `ecg/data.py` reads the recordings and groups the labels into three classes.
2. `ecg/detect.py` finds beats: 5 to 18 Hz band-pass filter, squared slope, moving average, then a threshold that adapts to the signal. It follows the idea of Pan and Tompkins (1985).
3. `ecg/features.py` describes each beat with 36 numbers: gaps to its neighbours, QRS width and height, how similar it is to this patient's usual beat, and a coarse copy of its shape.
4. `train.py` compares three models on the training patients, trains the best one (gradient boosting) and tests it once.
5. `ecg/live.py` and `monitor.py` run the same steps on a signal that arrives in quarter-second pieces.

## Run it

```
pip install -r requirements.txt
python download_data.py      # about 94 MB, checksums are verified
python check_detector.py
python train.py --compare    # optional, compares the models
python train.py
python monitor.py            # then open http://localhost:8360
python -m pytest tests
```

## Sources

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng in Med and Biol 20(3):45-50, 2001.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23):e215-e220, 2000.
- Pan J, Tompkins WJ. A real-time QRS detection algorithm. IEEE Trans Biomed Eng 32(3):230-236, 1985.
- de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE Trans Biomed Eng 51(7):1196-1206, 2004 (patient split).
