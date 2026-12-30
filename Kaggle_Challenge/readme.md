# 🏆 Aura: Calibration-Free EMG Challenge — Final Results

<p align="center">
  <img src="images/results_poster.png" width="420" alt="Aura EMG Challenge results: 330 live trials, zero calibration">
</p>

Results, live-testing protocol and test software of the PiEEG Kaggle competition
**[Aura: Calibration-Free EMG Challenge](https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg)**.

**The task:** recognise 6 hand gestures (`rest`, `fist`, `open`, `point`, `pinch`, `thumb-up`) from the
**Aura** wristband (8-channel EMG + IMU) on **people the model has never seen**, with **no calibration**.

---

## 🎥 Watch how we tested

[![Watch the live test on YouTube](images/video_thumbnail.png)](https://youtu.be/AemgOgaBZrA)

▶️ **https://youtu.be/AemgOgaBZrA**

---

## 🥇 Winners

| | Participant | Live macro F1 | Correct (of 330) | Prize |
|---|---|---|---|---|
| 🥇 | **Anthoneo** | **0.273** | 95 (28.8%) | **$500** |
| 🥈 | **Krishna** | 0.247 | 87 (26.4%) | **$300** |
| 🥉 | **Emre Cirak** | 0.240 | 83 (25.2%) | **$200** |

Congratulations, and thank you to everyone who took part! 🙏

## 📊 Full live leaderboard

![Live leaderboard](images/leaderboard.png)

16 models were submitted; **14 could run in real time and were tested live**.
2 testers who are not in the training data · 11 sessions · **330 live trials** · all 6 gestures balanced · **zero calibration**.
Every model classified **exactly the same windows**. The dashed line is chance level (1/6).

| Rank | Participant | Macro F1 | Correct / 330 |
|---|---|---|---|
| 1 | Anthoneo | 0.273 | 95 |
| 2 | Krishna | 0.247 | 87 |
| 3 | Emre Cirak | 0.240 | 83 |
| 4 | Omer | 0.238 | 95 |
| 5 | Swandip | 0.234 | 89 |
| 6 | Jatin | 0.220 | 89 |
| 7 | Prathamesh Chavan | 0.211 | 78 |
| 8 | Abderrahman | 0.204 | 71 |
| 9 | Vishal | 0.200 | 80 |
| 10 | Shalabi | 0.193 | 71 |
| 11 | Dung | 0.179 | 77 |
| 12 | Vedant | 0.175 | 69 |
| 13 | Shivam | 0.167 | 64 |
| 14 | Zin Zin | 0.091 | 44 |

Anthoneo ranked first on pooled macro F1, on the average of the two testers and on the number of sessions won.

## ✋ Which gestures work without calibration?

![Recognition per gesture](images/per_gesture_recall.png)

**Rest** (60% on average) and **thumb-up** (26%) are recognised best; **pinch** (6%) and **fist** (16%) are the hardest.

## 💡 What we learned

- Offline (Kaggle test set) the top models reached **≈ 0.7 macro F1**. Live, on new users, this dropped to **≈ 0.27**.
- **The dataset is not big enough yet**: it does not cover enough people, arm shapes and electrode positions
  for full cross-user generalisation.
- Still, the best model is **1.7× above chance with zero calibration** — real progress on one of the hardest open
  problems in EMG. 🚀

---

## 🔬 Live-testing protocol

![One trial](images/protocol_trial.png)

- **Device:** PiEEG Aura wristband, 8-ch EMG (250 Hz) + 6-axis IMU, Bluetooth LE.
- **Session:** 30 trials = 5 repetitions × 6 gestures in random order. Each trial: gesture shown → countdown →
  **GO** → hold for 3 s.
- **Window:** 0.8–2.2 s after GO (1.4 s), in exactly the Kaggle v2 format
  (`t, emg_new, imu_new, ch1..ch8, ax, ay, az, gx, gy, gz`, each channel mean-centred).
- **Row rate matched to Kaggle:** live streams were thinned to ≈ 215 rows/s, like the training recordings.
- **Rules:** zero calibration, no adaptation, no memory between windows; each model in its own process,
  on a normal Windows PC (8 GB RAM, CPU only). Two submissions could not run in real time on it and were not ranked.
- **Score:** macro F1 over the 6 gestures, pooled over all 330 trials (same metric as on Kaggle).

### The test app

All 14 models answer every trial at the same time — green = correct, red = wrong:

![All models answer each trial](images/app_live_answers.png)

The scoreboard updates after every trial:

![Live scoreboard](images/app_scoreboard.png)

<details>
<summary>App overview (Aura connection, camera check, participants, EMG bars)</summary>

![App overview](images/app_overview.png)

</details>

---

## 📦 Download

**[Kaggle_Challenge.zip](Kaggle_Challenge.zip)** contains:

| File | Content |
|---|---|
| `PROTOCOL.md` | Complete live-testing protocol and scoring |
| `MODELS.md` | Model interface and how to get a model |
| `results/final_live_leaderboard.csv` | Final ranking, F1 per tester, session statistics, bootstrap |
| `results/per_gesture_recall.csv` | Share of each gesture recognised, per model |
| `results/live_trials_predictions.csv` | Every live trial: true gesture + prediction of all 14 models (testers anonymised as A and B) |
| `AuraModelTester/` | The Windows app used for the live test (Aura BLE streaming, camera check, isolated model runner, scoring) |

Recompute the leaderboard yourself:

```python
import pandas as pd
from sklearn.metrics import f1_score
d = pd.read_csv("results/live_trials_predictions.csv")
for m in d.columns[5:]:
    print(m, round(f1_score(d.true_gesture, d[m], average="macro"), 3))
```

## 🤖 About the models

**We do not publish the participants' model weights or code — every model belongs to its author.**
If you want to study a specific model, please contact the author directly on Kaggle.
Participants who want to open-source their model can send it to **pieeg@pieeg.com**,
and we will add it here with their permission.

**Open-source solutions shared by participants:**

- [Vedant](https://github.com/Vedant-Singhal/aura-emg-gesture-recognition): live model, training code and an analysis of the offline-to-live gap (12th live, 14th on the Kaggle private leaderboard)

---

**PiEEG** · [pieeg.com](https://pieeg.com) · pieeg@pieeg.com
