"""User-calibrated gesture model for the Aura wristband.

Method (chosen on the 330 live trials of the Aura challenge, calibrate on one session -> test on later sessions):
  1. EMG 8 channels, 250 Hz, each window: remove mean, band-pass 20-110 Hz, notch 50 Hz.
  2. Features per window
       - Riemannian tangent space of the 8x8 channel covariance, taken at the mean covariance of the
         user's own calibration data (this re-centres the user, so electrode position and skin differences
         are largely removed),
       - classic time-domain features per channel (log RMS, log MAV, log waveform length, Hjorth mobility and
         complexity, zero crossings, slope sign changes, relative channel energy).
  3. Standardise, shrinkage LDA (fast, robust with little data).
  4. Training uses many overlapping 0.8 s sub-windows of every calibration hold; a prediction averages the
     class probabilities of the 0.8 s sub-windows inside the test window.

No IMU is used (the hand pose, not the arm motion, should decide the gesture).
"""
import pickle
import time

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FS = 250.0
GESTURES = ["rest", "fist", "open", "point", "pinch", "thumb-up"]
SUB_LEN = 200        # 0.8 s sub-windows
SUB_STEP = 25        # 0.1 s step
_SOS = butter(4, [20, 110], btype="band", fs=FS, output="sos")
_BN, _AN = iirnotch(50, 30, fs=FS)
_IU = np.triu_indices(8)
_W = np.where(_IU[0] == _IU[1], 1.0, np.sqrt(2.0))


def prep(x):
    x = np.asarray(x, float)
    x = x - x.mean(0)
    if len(x) > 40:
        pad = min(30, len(x) - 1)
        x = sosfiltfilt(_SOS, x, axis=0, padlen=pad)
        x = filtfilt(_BN, _AN, x, axis=0, padlen=pad)
    return x


def _eig_fn(C, f):
    e, V = np.linalg.eigh(C)
    return (V * f(e)) @ V.T


def cov(xf, shrink=0.01):
    C = np.cov(xf.T)
    return C + shrink * np.trace(C) / 8 * np.eye(8)


def td_features(xf):
    rms = np.sqrt((xf ** 2).mean(0)) + 1e-6
    mav = np.abs(xf).mean(0) + 1e-6
    d1 = np.diff(xf, axis=0)
    d2 = np.diff(d1, axis=0)
    wl = np.abs(d1).mean(0) + 1e-6
    mob = np.sqrt(d1.var(0) / (xf.var(0) + 1e-9))
    comp = np.sqrt(d2.var(0) / (d1.var(0) + 1e-9)) / (mob + 1e-9)
    thr = 0.05 * rms
    zc = ((xf[:-1] * xf[1:] < 0) & (np.abs(xf[:-1] - xf[1:]) > thr)).mean(0)
    ssc = (d1[:-1] * d1[1:] < 0).mean(0)
    lr = np.log(rms)
    return np.concatenate([lr, np.log(mav), np.log(wl), mob, comp, zc, ssc, lr - lr.mean()])


def sub_windows(x, length=SUB_LEN, step=SUB_STEP):
    if len(x) < length:
        return [x]
    return [x[s:s + length] for s in range(0, len(x) - length + 1, step)]


class CalibratedModel:
    def __init__(self):
        self.ref_isqrt = None
        self.pipe = None
        self.classes_ = None
        self.info = {}
        self.centroids = None
        self.ref_dist = None

    # ---- features
    def _feat(self, xf):
        C = cov(xf)
        T = _eig_fn(self.ref_isqrt @ C @ self.ref_isqrt, np.log)[_IU] * _W
        return np.concatenate([T, td_features(xf)])

    def _subs(self, x):
        return [prep(s) for s in sub_windows(np.asarray(x, float))]

    # ---- training
    def fit(self, windows, labels):
        """windows: list of (n, 8) EMG arrays (uV, ~250 Hz), one per calibration hold; labels: gesture names."""
        t0 = time.time()
        subs, y, grp = [], [], []
        for i, (x, l) in enumerate(zip(windows, labels)):
            for s in self._subs(x):
                subs.append(s); y.append(l); grp.append(i)
        logs = [_eig_fn(cov(s), np.log) for s in subs]
        ref = _eig_fn(np.mean(logs, 0), np.exp)
        self.ref_isqrt = _eig_fn(ref, lambda e: 1 / np.sqrt(e))
        F = np.stack([self._feat(s) for s in subs])
        self.pipe = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        self.pipe.fit(F, y)
        self.classes_ = list(self.pipe.classes_)
        self.info = {"n_holds": len(windows), "n_subwindows": len(subs),
                     "per_gesture": {g: int(sum(1 for l in labels if l == g)) for g in GESTURES},
                     "train_s": round(time.time() - t0, 2), "created": time.strftime("%Y-%m-%d %H:%M")}
        self.info["cv_accuracy"] = self._cv(F, np.array(y), np.array(grp), labels)
        # signal-match reference: distance of 1.4 s crops of the holds to their nearest gesture centroid
        T = [self._tmat(self._crop(x)) for x in windows]
        self.centroids = [np.mean([t for t, l in zip(T, labels) if l == g], 0) for g in sorted(set(labels))]
        self.ref_dist = float(np.median([self._dmin(t) for t in T]))
        return self

    # ---- signal match (detects a moved band / changed contact)
    @staticmethod
    def _crop(x, n=350):
        x = np.asarray(x, float)
        if len(x) <= n:
            return x
        a = (len(x) - n) // 2
        return x[a:a + n]

    def _tmat(self, x):
        C = cov(prep(x))
        return _eig_fn(self.ref_isqrt @ C @ self.ref_isqrt, np.log)

    def _dmin(self, t):
        return min(np.linalg.norm(t - c) for c in self.centroids)

    def signal_ratio(self, x):
        """~1 when the signal looks like the calibration; above ~2 the band has probably moved (recalibrate).
        On the Aura challenge live data, sessions with ratio > 2 lost most of their accuracy."""
        if getattr(self, "centroids", None) is None:
            return None
        return self._dmin(self._tmat(self._crop(x))) / max(self.ref_dist, 1e-9)

    def _cv(self, F, y, grp, labels):
        """Hold-wise cross-validation on the calibration data (whole holds left out)."""
        hold_lab = np.array(labels)
        counts = [int((hold_lab == g).sum()) for g in set(labels)]
        k = min(5, min(counts))
        if k < 2:
            return None
        hits = []
        skf = StratifiedKFold(k, shuffle=True, random_state=0)
        holds = np.arange(len(labels))
        for tr_h, te_h in skf.split(holds, hold_lab):
            tr = np.isin(grp, tr_h)
            p = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(F[tr], y[tr])
            for h in te_h:
                P = p.predict_proba(F[grp == h]).mean(0)
                hits.append(p.classes_[np.argmax(P)] == hold_lab[h])
        return round(float(np.mean(hits)), 3)

    # ---- prediction
    def predict_proba(self, x):
        """x: (n, 8) EMG window -> dict gesture -> probability (mean over 0.8 s sub-windows)."""
        subs = self._subs(x)
        P = self.pipe.predict_proba(np.stack([self._feat(s) for s in subs])).mean(0)
        return {c: float(p) for c, p in zip(self.classes_, P)}

    def predict(self, x):
        P = self.predict_proba(x)
        return max(P, key=P.get)

    # ---- persistence
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"ref_isqrt": self.ref_isqrt, "pipe": self.pipe, "classes": self.classes_, "info": self.info,
                         "centroids": getattr(self, "centroids", None), "ref_dist": getattr(self, "ref_dist", None)}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        m = cls(); m.ref_isqrt, m.pipe, m.classes_, m.info = d["ref_isqrt"], d["pipe"], d["classes"], d["info"]
        m.centroids, m.ref_dist = d.get("centroids"), d.get("ref_dist")
        return m
