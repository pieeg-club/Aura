"""Simulated Aura for trying the app without the wristband.

Produces real 61-byte Aura packets at 250 Hz (parsed by the same code as live data). Each gesture has its own
pattern of muscle activity over the 8 channels plus noise, mains hum and slow drift, so calibration, training,
testing and free mode can all be tried. Scores in demo mode say nothing about real performance.
"""
import threading
import time

import numpy as np

from aura_core import ADS_UV_PER_COUNT, ACC_G_PER_LSB, FS, build_packet, parse_packets

_PATTERNS = {
    "rest":     [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
    "fist":     [1.0, 0.9, 0.8, 0.7, 0.8, 0.9, 1.0, 0.9],
    "open":     [0.2, 0.9, 1.0, 0.3, 0.2, 0.6, 0.2, 0.3],
    "point":    [0.7, 0.2, 0.3, 0.9, 0.4, 0.2, 0.5, 0.2],
    "pinch":    [0.3, 0.3, 0.6, 0.2, 0.9, 0.3, 0.2, 0.7],
    "thumb-up": [0.2, 0.6, 0.2, 0.2, 0.3, 0.9, 0.8, 0.2],
}


class SyntheticAura:
    def __init__(self, buffer, seed=None):
        self.buffer = buffer
        self.gesture = "rest"
        self.level = np.array(_PATTERNS["rest"], float)
        self.rng = np.random.default_rng(seed)
        self.running = False
        self.connected = False
        # fixed mixing (crosstalk between electrodes), like a real arm
        self.mix = np.eye(8) * 0.7 + self.rng.uniform(0, 0.15, (8, 8))
        self.t = 0.0

    def set_gesture(self, g):
        self.gesture = g if g in _PATTERNS else "rest"

    def start(self):
        self.running = True; self.connected = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self.running = False; self.connected = False

    def _sample(self):
        target = np.array(_PATTERNS[self.gesture], float)
        self.level += (target - self.level) * 0.02                   # ~0.2 s muscle onset
        src = self.rng.standard_normal(8) * self.level * 60.0        # uV
        x = self.mix @ src
        self.t += 1 / FS
        x += 8 * np.sin(2 * np.pi * 50 * self.t + np.arange(8))       # mains hum
        x += 200 * np.sin(2 * np.pi * 0.2 * self.t + np.arange(8))    # slow drift
        return x

    def _loop(self):
        t_next = time.monotonic()
        while self.running:
            s1, s2 = self._sample(), self._sample()
            imu = [0, 0, int(1.0 / ACC_G_PER_LSB), 0, 0, 0]
            pk = build_packet(imu, [v / ADS_UV_PER_COUNT for v in s1], [v / ADS_UV_PER_COUNT for v in s2])
            for imu_v, x1, x2 in parse_packets(pk):
                self.buffer.add_packet(imu_v, x1, x2)
            t_next += 2 / FS
            d = t_next - time.monotonic()
            if d > 0:
                time.sleep(d)
            elif d < -0.5:
                t_next = time.monotonic()
