"""Aura VR streaming core: BLE packet parser, sample buffer, BLE reader, demo source.

Protocol (from PiEEG-server-plus cloud/src/lib/auraVrBle.ts):
  name prefix   PiEEG_XR / PiEEG / Aura
  service       0000fe40-cc7a-482a-984a-7f2ed5b3e58f
  notify        0000fe42-8e22-4541-9d4c-21edae82ed19
  packet 61 B   [0] status | [1..12] accel xyz, gyro xyz int16 LE | [13..60] 2 x ADS1299 sample (8 x 24-bit BE)
EMG 250 Hz (2 samples per packet), IMU ~125 Hz (1 per packet).
Units match the Aura Dataset Lab that recorded the Kaggle data: EMG in uV (raw, no filters),
accel in g, gyro in deg/s with a 0.2 deg/s deadband.
"""
import asyncio
import threading
import time
from collections import deque

import numpy as np

SERVICE_UUID = "0000fe40-cc7a-482a-984a-7f2ed5b3e58f"
NOTIFY_UUID = "0000fe42-8e22-4541-9d4c-21edae82ed19"
NAME_PREFIXES = ("PiEEG", "PIEEG", "Aura", "AURA")
PACKET_SIZE = 61
FS = 250.0

ADS_UV_PER_COUNT = 4.5 * 1_000_000 / (1 * 2 ** 23)
ACC_G_PER_LSB = 0.061 / 1000
GYRO_DPS_PER_LSB = 8.75 / 1000
GYRO_DEADBAND = 0.2

# Column layout of one row (same as the v2 test files, plus host time at the end)
CH = [f"ch{i}" for i in range(1, 9)]
IMU = ["ax", "ay", "az", "gx", "gy", "gz"]
ROW_COLS = ["emg_new", "imu_new"] + CH + IMU          # 16 values per row
WINDOW_COLS = ["t"] + ROW_COLS                         # v2 test format (17 columns)


def _s24(b0, b1, b2):
    v = (b0 << 16) | (b1 << 8) | b2
    return v - 0x1000000 if v & 0x800000 else v


def _i16(lo, hi):
    v = lo | (hi << 8)
    return v - 65536 if v > 32767 else v


def parse_packets(data: bytes):
    """Return list of (imu[6], emg_sample1[8], emg_sample2[8]) for each 61-byte packet."""
    out = []
    for base in range(0, len(data) - PACKET_SIZE + 1, PACKET_SIZE):
        p = data[base:base + PACKET_SIZE]
        acc = [_i16(p[1 + 2 * i], p[2 + 2 * i]) * ACC_G_PER_LSB for i in range(3)]
        gyr = [_i16(p[7 + 2 * i], p[8 + 2 * i]) * GYRO_DPS_PER_LSB for i in range(3)]
        gyr = [0.0 if abs(g) < GYRO_DEADBAND else g for g in gyr]
        samples = []
        for s in range(2):
            o = 13 + s * 24
            samples.append([round(_s24(p[o + 3 * c], p[o + 3 * c + 1], p[o + 3 * c + 2]) * ADS_UV_PER_COUNT, 2)
                            for c in range(8)])
        out.append((acc + gyr, samples[0], samples[1]))
    return out


def build_packet(imu_raw, s1_counts, s2_counts, status=0):
    """Encode a packet (used by tests and the demo source). imu_raw = 6 int16, s = 8 int24 counts."""
    b = bytearray([status & 0xFF])
    for v in imu_raw:
        v = int(v) & 0xFFFF
        b += bytes([v & 0xFF, v >> 8])
    for s in (s1_counts, s2_counts):
        for v in s:
            v = int(v) & 0xFFFFFF
            b += bytes([(v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF])
    return bytes(b)


class SampleBuffer:
    """Thread-safe ring buffer of EMG rows with held IMU and a host timestamp per row."""

    def __init__(self, seconds=600):
        self.maxlen = int(seconds * FS)
        self.rows = deque(maxlen=self.maxlen)     # (host_time, [16 values])
        self.lock = threading.Lock()
        self.packets = 0
        self.samples = 0
        self._rate_t = deque(maxlen=2000)

    def clear(self):
        with self.lock:
            self.rows.clear(); self.packets = 0; self.samples = 0; self._rate_t.clear()

    def add_packet(self, imu, s1, s2, host_t=None):
        now = time.monotonic() if host_t is None else host_t
        with self.lock:
            # two EMG samples per packet: spread them 4 ms apart, ending at arrival time
            self.rows.append((now - 1 / FS, [1, 1] + list(s1) + list(imu)))
            self.rows.append((now, [1, 0] + list(s2) + list(imu)))
            self.packets += 1
            self.samples += 2
            self._rate_t.append(now)

    def rate(self):
        """Measured EMG sample rate over the last ~2 s."""
        now = time.monotonic()
        with self.lock:
            ts = [t for t in self._rate_t if t > now - 2.0]
        if len(ts) < 3:
            return 0.0
        return 2 * (len(ts) - 1) / max(1e-6, ts[-1] - ts[0])

    def segment(self, t0, t1):
        """Rows with host time in [t0, t1) as (times, values[n,16]).
        Walks back from the newest row and stops at t0, so it stays fast with a full buffer
        (a full scan of 150k rows 30x per second starved the Bluetooth thread on slower PCs)."""
        sel = []
        with self.lock:
            for t, v in reversed(self.rows):
                if t < t0:
                    break
                if t < t1:
                    sel.append((t, v))
        sel.reverse()
        if not sel:
            return np.zeros(0), np.zeros((0, 16))
        return np.array([t for t, _ in sel]), np.array([v for _, v in sel], dtype=float)

    def last(self, seconds):
        now = time.monotonic()
        return self.segment(now - seconds, now + 1)


KAGGLE_ROW_RATE = 215.0    # rows per second in the Kaggle recordings (~14 % of BLE packets were lost)


def thin_to_rate(times, values, target=KAGGLE_ROW_RATE, seed=0):
    """Drop whole packets (row pairs) at random so the row rate matches the Kaggle recordings.
    Keeps the 4 ms spacing inside each packet, like real packet loss. No-op if already at/below target + 15/s."""
    n = len(times)
    if n < 20:
        return times, values
    rate = n / max(1e-6, times[-1] - times[0] + 1 / FS)
    if rate <= target + 15:
        return times, values
    keep_p = target / rate
    rng = np.random.default_rng(seed)
    starts = np.where(values[:, 1] == 1)[0]          # imu_new == 1 marks the first row of each packet
    if len(starts) < 2:
        idx = np.sort(rng.choice(n, int(round(n * keep_p)), replace=False))
        return times[idx], values[idx]
    keep = rng.random(len(starts)) < keep_p
    mask = np.zeros(n, bool)
    bounds = list(starts) + [n]
    for k, s in enumerate(starts):
        if keep[k]:
            mask[s:bounds[k + 1]] = True
    mask[:starts[0]] = True
    return times[mask], values[mask]


def make_window(times, values):
    """Build one window in the v2 test format: t from 0, every signal channel mean-centred."""
    import pandas as pd
    if len(times) == 0:
        return None
    df = pd.DataFrame(values, columns=ROW_COLS)
    sig = CH + IMU
    df[sig] = (df[sig] - df[sig].mean()).round(3)
    df[["emg_new", "imu_new"]] = df[["emg_new", "imu_new"]].astype(int)
    df.insert(0, "t", np.round(np.arange(len(df)) / FS, 3))
    return df[WINDOW_COLS]


class AuraBLE:
    """Bleak-based Aura reader running its own asyncio loop in a background thread."""

    def __init__(self, buffer: SampleBuffer, on_status=None):
        self.buffer = buffer
        self.on_status = on_status or (lambda s: None)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.client = None
        self.connected = False
        self.bad_packets = 0

    def _run(self, coro, timeout=None):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def scan(self, timeout=6.0):
        from bleak import BleakScanner

        async def _scan():
            devs = await BleakScanner.discover(timeout=timeout, return_adv=True)
            out = []
            for d, adv in devs.values():
                name = d.name or adv.local_name or ""
                out.append({"name": name, "address": d.address, "rssi": adv.rssi,
                            "aura": name.startswith(NAME_PREFIXES)})
            out.sort(key=lambda x: (not x["aura"], -(x["rssi"] or -999)))
            return out
        return self._run(_scan(), timeout + 10)

    def connect(self, address):
        from bleak import BleakClient

        async def _connect():
            self.client = BleakClient(address, disconnected_callback=lambda c: self._lost())
            await self.client.connect(timeout=20)
            await self.client.start_notify(NOTIFY_UUID, self._on_notify)
            self.connected = True
        self.buffer.clear()
        self._run(_connect(), 40)
        self.on_status("connected")

    def _on_notify(self, _char, data: bytearray):
        pk = parse_packets(bytes(data))
        if not pk:
            self.bad_packets += 1
            return
        t = time.monotonic()
        n = len(pk)
        for i, (imu, s1, s2) in enumerate(pk):
            self.buffer.add_packet(imu, s1, s2, host_t=t - (n - 1 - i) * 2 / FS)

    def _lost(self):
        self.connected = False
        self.on_status("disconnected")

    def disconnect(self):
        async def _dc():
            if self.client is not None:
                try:
                    await self.client.stop_notify(NOTIFY_UUID)
                except Exception:
                    pass
                await self.client.disconnect()
        try:
            self._run(_dc(), 10)
        except Exception:
            pass
        self.connected = False
        self.on_status("disconnected")


class DemoSource:
    """Simulated Aura for testing without hardware. Replays recorded windows of the gesture that
    the app asks for (set_gesture), packed into real 61-byte packets and parsed like live data."""

    def __init__(self, buffer: SampleBuffer, pool: dict):
        self.buffer = buffer
        self.pool = pool            # label -> list of arrays [n, 14] (ch1..8, ax..gz)
        self.gesture = "rest"
        self.running = False
        self.connected = False
        self.rng = np.random.default_rng(0)

    def set_gesture(self, g):
        self.gesture = g if g in self.pool else "rest"

    def start(self):
        self.running = True; self.connected = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self.running = False; self.connected = False

    def _loop(self):
        cur, pos, label = None, 0, None
        t_next = time.monotonic()
        while self.running:
            if cur is None or pos + 2 > len(cur) or label != self.gesture:
                label = self.gesture
                choices = self.pool[label]
                cur = choices[self.rng.integers(len(choices))]
                pos = 0
            a, b = cur[pos], cur[pos + 1]
            pos += 2
            imu_raw = [a[8 + i] / ACC_G_PER_LSB for i in range(3)] + [a[11 + i] / GYRO_DPS_PER_LSB for i in range(3)]
            s1 = [a[i] / ADS_UV_PER_COUNT for i in range(8)]
            s2 = [b[i] / ADS_UV_PER_COUNT for i in range(8)]
            for imu, x1, x2 in parse_packets(build_packet(imu_raw, s1, s2)):
                self.buffer.add_packet(imu, x1, x2)
            t_next += 2 / FS
            d = t_next - time.monotonic()
            if d > 0:
                time.sleep(d)
            elif d < -0.5:
                t_next = time.monotonic()
