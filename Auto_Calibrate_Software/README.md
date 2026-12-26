# Aura Calibrate (PiEEG)

Gesture recognition on the Aura wristband **with a short calibration for each user**. The app works like the
Aura Model Tester used for the challenge live test, with one difference: the user first records a few holds of each gesture,
and a personal model is trained from them in under a second.

## Setup (once, Windows)
1. Install **Python 3.12** from python.org (tick "Add python.exe to PATH").
2. Double-click **setup.bat** (about 2 minutes).
3. Start the app with **run.bat**.

## How to use (about 8 minutes per person)
1. **Connect**: switch Aura on, press *Scan*, pick the device marked `*`, press *Connect*
   (or tick *Demo mode* to try the app without the wristband).
2. **Calibrate**: type the user's name and press **Calibrate**. The app asks for each gesture 5 times in random order
   (30 holds, about 3.5 min). Hold each gesture for the whole 3 seconds. Training takes under 1 second.
   The *Self-check accuracy* is a cross-check on the calibration holds themselves.
   It should be above about 70%. If it is lower, press *Calibrate* again and make the gestures clearly.
3. **Test**: press **Test**. This gives 30 prompted trials, scored exactly like the challenge live test
   (same 1.4 s window, 0.8-2.2 s after GO, macro F1). The right panel shows the score, each gesture and the confusion matrix.
4. **Free mode**: live recognition of any gesture, updated 10 times per second, with probability bars.
5. **Learn from last test**: adds the test trials (their labels are known) to the calibration and retrains.
   In the offline tests, twice the calibration data gave more accuracy for tester A (see below).

**Signal match** (under the model) compares the live EMG with the calibration. About 1 means the signal is the same as during calibration.
**Above about 2.2, the band has probably moved or the skin contact changed, so recalibrate.** Do not take the band
off between calibration and use.

Each user's calibration and model are saved in `users/<name>/`. Type the same name later and they load automatically.
Test results go to `sessions/<date>_<name>_test/` (`trials.csv`, `meta.json`, `windows.npz`).

## The method (chosen on the real live data of the Aura challenge)
- EMG 8 channels at 250 Hz. Each window has its mean removed, then a 20-110 Hz band-pass and a 50 Hz notch filter.
- Features:
  - **Riemannian tangent space** of the 8×8 channel covariance, taken at the mean covariance of the user's own calibration.
    This re-centres every user and removes much of the difference caused by electrode position.
  - **Time-domain features** per channel: log RMS, MAV and waveform length, Hjorth mobility and complexity, zero crossings,
    slope sign changes and relative channel energy.
- Classifier: standardisation followed by **shrinkage LDA**. Every calibration hold is cut into overlapping 0.8 s
  sub-windows (0.1 s step), so 30 holds give about 500 training examples. A prediction averages the sub-windows inside the test window.
- The IMU is not used. A prediction takes about 4 ms.

### Offline evaluation on the 330 live trials of the challenge (2 testers, 11 sessions)
Each tester's session was used as the calibration. The model was then tested on the **later** sessions of the same tester.

| Setup | Macro F1 |
|---|---|
| Best **calibration-free** model in the challenge (Anthoneo) | 0.273 |
| Calibration 3 holds/gesture | 0.505 |
| **Calibration 5 holds/gesture (30 holds)** | **0.563** (tester A 0.725, tester B 0.433) |
| Calibration 10 holds/gesture (2 sessions) | 0.587 (A 0.796, B 0.431) |

Calibration on one session, tested on the **next** session only:

| Tester | Session pair | Signal match | Macro F1 |
|---|---|---|---|
| A | 1→2 | 1.56 | 0.584 |
| A | 2→3 | 1.63 | 0.738 |
| A | 3→4 | 1.26 | 0.935 |
| A | 4→5 | 1.39 | 0.897 |
| B | 1→2 | 2.75 | 0.792 |
| B | 2→3 | 3.66 | 0.120 |
| B | 3→4 | 2.44 | 0.156 |
| B | 4→5 | 1.76 | 0.829 |
| B | 5→6 | 1.25 | 0.824 |

When the signal stays close to the calibration (signal match under about 2), next-session F1 is 0.58-0.94. The pairs with
F1 below 0.2 had a signal match above 2.4, which is consistent with the band having moved. That is why the app shows the signal match.

Pretraining on the Kaggle training recordings was also tried, but it did not help: the Kaggle-only model was at chance level
on these testers, and mixing it with the calibration lowered the score. So the app uses only the user's own calibration.

## Files
- `app.py` - the app (PySide6)
- `calib_model.py` - features, training, prediction and signal match
- `aura_core.py` - Aura Bluetooth protocol (same as the challenge test app)
- `synthetic.py` - simulated Aura for Demo mode
