"""Soundtrack of a 3D race: glass marbles knocking and rolling on a wooden track, computed from the race JSON.

Usage: python real3d/audio3d.py RACE_JSON [OUT.wav]   (default: next to the JSON)

Nothing is sampled: knocks are short groups of damped modes, rolling is a rough surface read at the
marble's own speed, and the room is a handful of echoes. Everything is placed left and right and near and far
as the camera sees it. In slow motion rolling and knocks are lower and slower, like a tape that slows down.
The same JSON always gives the same bytes. 44.1 kHz, 16 bit, stereo.
"""
import json
import math
import os
import sys
import wave

import numpy as np

SR = 44100
TARGET_LUFS = -14.4
CEILING_DB = -2.5            # limiter ceiling for the oversampled peak; the AAC in the video adds up to 1.3 dB
ROLL_LEVEL = 0.0110          # one marble rolling at ROLL_SPEED, against a full-volume knock of about 0.5
ROLL_SPEED = 2.0             # m/s
JOINT_LEVEL = 0.50           # ticks from board to board, against a real hit of the same strength
KNOCK_ROOF = 0.42            # the loudest knocks round off here instead of cracking
CLEAR_DB = 11.0              # a hit is at least this far above the rolling around it
SLOW_POWER = 0.5             # how much lower things sound in slow motion, as a power of the pace. A tape that slows down has
                             # 1.0, but knocks as low as that are lost on a phone, and rolling sinks into silence
ROLL_FADE_S = 0.28           # rolling is gone this long after the race is over
GRAVITY = 9.81

# (frequency ratio, decay time in s, level, how much the level depends on the hit's volume)
KNOCK_MODES = {
    "wood": [(1.0, 0.020, 0.50, 0.0), (1.71, 0.018, 0.46, 0.2), (2.83, 0.0125, 0.62, 0.4), (4.37, 0.0085, 0.50, 0.7),
             (6.55, 0.0055, 0.36, 1.1)],
    "brass": [(1.0, 0.075, 0.42, 0.0), (2.76, 0.048, 0.34, 0.4), (5.40, 0.026, 0.20, 0.8), (0.31, 0.014, 0.40, 0.0)],
    "marble": [(1.0, 0.0085, 0.50, 0.1), (1.47, 0.0060, 0.36, 0.5), (0.24, 0.0100, 0.28, 0.0)],
}
KNOCK_PITCH = {"wood": 760.0, "brass": 2150.0, "marble": 3350.0}
KNOCK_NOISE = {"wood": 0.50, "brass": 0.16, "marble": 0.14}
KNOCK_LEVEL = {"wood": 0.50, "brass": 0.34, "marble": 0.30}
STAIR_NOTES = [1.35, 1.2, 1.08, 0.9, 0.8]      # a stair knocks lower and lower, like wooden bars


def rng_for(race, *key):
    """An independent random stream per sound, so that one more click does not change all the others."""
    return np.random.default_rng([int(race.get("seed", 0)) & 0xFFFFFFFF, *key])


def smooth(x, width):
    """Moving average over an odd number of samples, along the first axis, with the ends held."""
    width = max(1, int(width) | 1)
    if width == 1 or len(x) == 0:
        return x
    pad = width // 2
    padded = np.concatenate([np.repeat(x[:1], pad + 1, axis=0), x, np.repeat(x[-1:], pad, axis=0)])
    total = np.cumsum(padded, axis=0)
    return (total[width:] - total[:-width]) / width


def ramp(x, lo, hi):
    """Smooth step from 0 at lo to 1 at hi."""
    u = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def convolve(x, ir):
    """x convolved with ir, cut to the length of x."""
    n = 1 << math.ceil(math.log2(len(x) + len(ir)))
    return np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(ir, n), n)[: len(x)]


def band(x, lo, hi, order=2):
    """Zero-phase band limits with gentle slopes (Butterworth magnitudes); lo or hi may be None."""
    n = 1 << math.ceil(math.log2(len(x) + 4096))
    f = np.fft.rfftfreq(n, 1 / SR)
    h = np.ones(len(f))
    if lo:
        r = (f / lo) ** (2 * order)
        h *= np.sqrt(r / (1 + r))
    if hi:
        h *= 1 / np.sqrt(1 + (f / hi) ** (2 * order))
    return np.fft.irfft(np.fft.rfft(x, n) * h, n)[: len(x)]


def pan_gains(pan):
    """Left and right gain of a source; the middle is 1 in both, and a side is never quite silent."""
    a = (np.clip(pan, -1, 1) * 0.82 + 1) * math.pi / 4
    return np.cos(a) * math.sqrt(2), np.sin(a) * math.sqrt(2)


# ---------------------------------------------------------------- what the marbles do, frame by frame
class Motion:
    """Speed, contact, funnel pitch, pan and distance of every marble, per frame; speeds are those seen in the video.
    pace: how fast the race runs at every frame, 1 except in slow motion."""

    def __init__(self, race):
        frames = race["frames"]
        self.fps = race["fps"]
        self.n = len(frames)
        self.count = len(frames[0].get("p", [])) if frames else 0
        self.usable = self.n >= 3 and self.count > 0
        if not self.usable:
            return
        p = np.array([[m[:3] for m in f["p"]] for f in frames], dtype=float)
        v = np.gradient(p, axis=0) * self.fps
        a = np.zeros_like(p)
        a[1:-1] = (p[2:] - 2 * p[1:-1] + p[:-2]) * self.fps ** 2
        self.speed = np.linalg.norm(v, axis=2)
        t = np.array([f.get("t", i / self.fps) for i, f in enumerate(frames)], dtype=float)
        self.pace = np.round(np.gradient(t) * self.fps, 3)      # the times in the file are rounded, too
        # a marble in the air is one that falls as gravity has it, by the clock of the race
        rise, gap = np.diff(p[..., 2], axis=0), np.diff(t)[:, None]
        pull = np.zeros(self.speed.shape)
        pull[1:-1] = 2 * (rise[1:] / gap[1:] - rise[:-1] / gap[:-1]) / (gap[1:] + gap[:-1])
        falling = 1 - ramp(np.abs(pull + GRAVITY), 1.2, 5.0)
        self.contact = 1 - falling * ramp(self.speed, 0.05, 0.3)
        self._section(race, frames)
        pace = self.pace[:, None, None]
        self._funnel(p, v / pace, a / pace ** 2)
        self._listen(race, frames, p)

    def _section(self, race, frames):
        self.labels = [str(s.get("label", "")).upper() for s in race.get("sections", [])]
        self.spans = [(s.get("s0", 0.0), s.get("s1", 1.0)) for s in race.get("sections", [])]
        blank = [0] * self.count
        self.m = np.array([f.get("m", blank) for f in frames], dtype=int)
        self.s = np.array([f.get("s", blank) for f in frames], dtype=float)

    def is_in(self, *words):
        """Per frame and marble: is the marble in a section whose label has one of these words?"""
        hit = np.array([any(w in label for w in words) for label in self.labels] + [False])
        return hit[np.clip(self.m, -1, len(self.labels))]

    def _funnel(self, p, v, a):
        """How strongly the funnel sings for each marble, and its note: up with depth and with the rate of circling, down
        in slow motion. v, a: by the clock of the race."""
        inside = self.is_in("FUNNEL", "VORTEX").astype(float)
        flat = np.hypot(v[..., 0], v[..., 1])
        turning = np.abs(v[..., 0] * a[..., 1] - v[..., 1] * a[..., 0]) / np.maximum(flat, 0.25) ** 2
        turning = smooth(np.clip(turning, 0.3, 14.0), 11)
        self.sing = inside * self.contact * ramp(turning * flat, 0.4, 3.0)
        self.note = np.full(self.speed.shape, 260.0)
        for k in range(self.count):
            idx = np.flatnonzero(inside[:, k])
            if len(idx) < 3:
                self.sing[:, k] = 0
                continue
            z = p[idx, k, 2]
            depth = np.clip((z.max() - z) / max(z.max() - z.min(), 0.05), 0, 1)
            octaves = 1.0 * depth + 0.45 * np.log2(turning[idx, k] / 3.0)
            note = 270.0 * 2.0 ** np.clip(octaves, -0.6, 1.7)
            self.note[:, k] = np.interp(np.arange(self.n), idx, note)
        self.sing = smooth(self.sing, 5)
        self.note = smooth(self.note * self.pace[:, None] ** SLOW_POWER, 7)

    def _listen(self, race, frames, p):
        """Pan (-1 left .. 1 right) and level by distance, as seen from the camera."""
        self.pan = np.zeros(self.speed.shape)
        self.near = np.ones(self.speed.shape)
        if "cam" not in frames[0] or "camera" not in race:
            return
        cam = np.array([f["cam"] for f in frames], dtype=float)
        w, xyz = cam[:, None, 3:4], cam[:, None, 4:7]
        d = p - cam[:, None, :3]
        t = 2 * np.cross(-xyz, d)
        q = d + w * t + np.cross(-xyz, t)                   # into camera space: x right, y up, -z ahead
        depth = np.maximum(-q[..., 2], 0.3)
        lens = race["camera"]
        half = lens["width"] / 2 / lens["focal_px"]
        self.pan = smooth(np.clip(q[..., 0] / depth / half * 0.85, -1, 1), 3)
        dist = np.linalg.norm(d, axis=2)
        usual = np.median(dist.min(axis=1))
        self.near = smooth(np.clip(usual / dist, 0.3, 1.5), 3)

    def at(self, values, t, k):
        """A per-frame quantity of marble k at time t."""
        return float(np.interp(t * self.fps, np.arange(self.n), values[:, k]))

    def place(self, t, k):
        """Section index and course length of marble k at time t."""
        f = min(self.n - 1, max(0, int(round(t * self.fps))))
        return int(self.m[f, k]), float(self.s[f, k])


# ---------------------------------------------------------------- rolling
def plank(x, scale):
    """The noise of rolling as a wooden plank passes it on: broad humps, little below 200 Hz or above 5 kHz."""
    n = 1 << math.ceil(math.log2(len(x) + 4096))
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 1.0)
    h = np.full(len(f), 0.25)
    for center, width, level in ((330, 0.40, 0.6), (640, 0.28, 1.0), (1250, 0.30, 1.1), (2500, 0.40, 0.40)):
        h += level * np.exp(-0.5 * (np.log2(f / (center * scale)) / width) ** 2)
    h *= 1 / np.sqrt(1 + (230 / f) ** 6) / np.sqrt(1 + (f / 5500) ** 4)
    return np.fft.irfft(np.fft.rfft(x, n) * h, n)[: len(x)]


def joints(rng, way, speed, contact, pace):
    """Soft ticks where the marble passes from one board to the next: closer together the faster it goes."""
    out = np.zeros(len(way))
    places = np.cumsum(rng.uniform(0.45, 1.15, int(way[-1] / 0.45) + 2))
    for i in np.searchsorted(way, places[places < way[-1]]):
        v = min(1.5, speed[i] / ROLL_SPEED)
        if contact[i] < 0.6 or v < 0.15:
            continue
        s = knock(rng, "wood", 0.10 + 0.10 * v, rng.uniform(0.75, 1.3), pace[i])
        end = min(len(out), i + len(s))
        out[i:end] += s[: end - i] * v
    return out


def roll_marble(race, mo, k, n):
    """Mono sound of marble k rolling, its funnel tone added; n samples."""
    rng = rng_for(race, 1, k)
    x = np.arange(n) * mo.fps / SR
    frame = np.arange(mo.n)

    def audio_rate(values):
        return np.interp(x, frame, values)

    pace = audio_rate(mo.pace)
    real = audio_rate(smooth(mo.speed[:, k], 3)) / pace         # in the race: how loud it is does not depend on the pace
    speed = real * pace ** SLOW_POWER                           # how fast the bumps go by does
    contact = audio_rate(mo.contact[:, k])
    # the surface: bumps at fixed places along the way, so the pitch of the noise follows the speed by itself
    way = np.cumsum(speed) / SR
    sound = np.zeros(n)
    for per_m, level, share in ((800 * rng.uniform(0.9, 1.1), 1.0, 0.10), (2600 * rng.uniform(0.9, 1.1), 0.35, 0.5)):
        size = int(way[-1] * per_m) + 3
        # few and uneven bumps make a dry rattle; many even ones would only hiss
        bumps = rng.standard_normal(size) * (rng.random(size) < share) / math.sqrt(share)
        u = way * per_m
        i = u.astype(int)
        w = u - i
        w = w * w * (3 - 2 * w)
        sound += level * (bumps[i] * (1 - w) + bumps[i + 1] * w)
    sound = plank(sound, rng.uniform(0.92, 1.08))
    knots = rng.standard_normal(int(n / SR * 5) + 4)
    flutter = 10 ** (2.2 / 20 * np.interp(np.arange(n) / SR * 5, np.arange(len(knots)), knots))
    spin = 1 + 0.22 * np.sin(way / race.get("marble_radius_m", 0.15) + rng.uniform(0, 6.28))
    loud = np.minimum(real / ROLL_SPEED, 1.7) ** 1.25 * ramp(real, 0.04, 0.35)
    out = sound * loud * contact * flutter * spin * rng.uniform(0.88, 1.12)

    sing = audio_rate(mo.sing[:, k])
    if sing.max() > 0:
        phase = 2 * np.pi * np.cumsum(audio_rate(mo.note[:, k])) / SR * rng.uniform(0.985, 1.015)
        hollow = np.zeros(n)
        for ratio, level, width in ((1.0, 1.0, 9), (2.02, 0.30, 16), (3.01, 0.34, 24), (5.03, 0.05, 40)):
            # noise a few Hz wide around each partial: rubbed, not blown
            step = np.arange(n) / SR * width
            i_part = np.interp(step, np.arange(int(step[-1]) + 2), rng.standard_normal(int(step[-1]) + 2))
            q_part = np.interp(step, np.arange(int(step[-1]) + 2), rng.standard_normal(int(step[-1]) + 2))
            hollow += level * ((0.75 + 0.6 * i_part) * np.sin(ratio * phase) + 0.6 * q_part * np.cos(ratio * phase))
        out = out * (1 - 0.5 * sing) + 1.25 * hollow * sing * np.minimum(real / ROLL_SPEED, 1.4) ** 0.7
    return out * ROLL_LEVEL + JOINT_LEVEL * joints(rng, way, real, contact, pace)


def rolling(race, mo, n):
    """All marbles rolling, stereo, faded out when the race is over."""
    out = np.zeros((n, 2))
    if not mo.usable:
        return out
    x = np.arange(n) * mo.fps / SR
    for k in range(mo.count):
        if mo.speed[:, k].max() < 0.05:
            continue
        mono = roll_marble(race, mo, k, n) * np.interp(x, np.arange(mo.n), mo.near[:, k])
        left, right = pan_gains(np.interp(x, np.arange(mo.n), mo.pan[:, k]))
        out[:, 0] += mono * left
        out[:, 1] += mono * right
    over = race.get("race_over_t")
    if over is not None:
        out *= (1 - ramp(np.arange(n) / SR, over, over + ROLL_FADE_S))[:, None]
    return out


# ---------------------------------------------------------------- knocks
def knock(rng, material, volume, pitch, pace):
    """One hit, mono, peak close to its level; at a pace below 1 it is longer and lower."""
    modes = KNOCK_MODES[material]
    stretch = pace ** SLOW_POWER
    n = int(min(0.4, max(m[1] for m in modes) * 7) / stretch * SR)
    tt = np.arange(n) / SR * stretch
    f0 = KNOCK_PITCH[material] * pitch * rng.uniform(0.95, 1.05) * (0.94 + 0.12 * volume)
    s = np.zeros(n)
    for ratio, tau, level, bright in modes:
        f = f0 * ratio * rng.uniform(0.985, 1.015)
        if f < 15000:
            s += (level * volume ** bright * rng.uniform(0.8, 1.2) * np.exp(-tt / (tau * rng.uniform(0.9, 1.1)))
                  * np.sin(2 * np.pi * f * tt + rng.uniform(0.0, 0.5)))
    burst = rng.standard_normal(n) * np.exp(-tt / 0.0011)
    soft = 3 if volume > 0.5 else 5                 # a soft touch has a duller burst
    s += KNOCK_NOISE[material] * (0.4 + 0.6 * volume) * np.convolve(burst, np.ones(soft) / soft)[:n]
    s *= np.clip(tt / 0.0004, 0, 1) * np.clip((tt[-1] - tt) / 0.004, 0, 1)
    return s * KNOCK_LEVEL[material] * volume ** 0.7


def read_clicks(race, mo):
    """Click events as dicts, with pitch and distance filled in; repeats of one contact are dropped."""
    planks = rng_for(race, 2).uniform(-1, 1, 512)
    clicks = []
    for e in race["events"]:
        if e[1] != "click":
            continue
        t, volume = float(e[0]), min(1.0, max(0.0, float(e[2])))
        k = int(e[5]) if len(e) > 5 and e[5] is not None else None
        c = {"t": t, "volume": volume, "pan": float(e[3]) if len(e) > 3 else 0.0,
             "material": e[4] if len(e) > 4 and e[4] in KNOCK_MODES else "wood", "marble": k, "near": 1.0, "pitch": 1.0,
             "pace": 1.0}
        if volume < 0.01:
            continue
        if mo.usable and k is not None and 0 <= k < mo.count:
            c["near"] = mo.at(mo.near, t, k)
            c["pace"] = float(np.interp(t * mo.fps, np.arange(mo.n), mo.pace))
            m, s = mo.place(t, k)
            c["pitch"] = 1 + 0.24 * planks[int(s / 0.45) % 512]    # each plank has its own pitch
            if 0 <= m < len(mo.labels) and "STAIR" in mo.labels[m]:
                s0, s1 = mo.spans[m]
                step = int(np.clip((s - s0) / max(s1 - s0, 0.01), 0, 0.999) * 2 * len(STAIR_NOTES))
                c["pitch"] = STAIR_NOTES[step // 2] * (1.0 if step % 2 == 0 else 0.944)
        clicks.append(c)
    clicks.sort(key=lambda c: (c["t"], -c["volume"]))
    kept = []
    for c in clicks:
        same = [o for o in kept[-12:] if c["marble"] is not None and o["marble"] == c["marble"]
                and o["material"] == c["material"] and c["t"] - o["t"] < 0.012]
        if not same:
            kept.append(c)
    return kept


def knocks(race, mo, n, roll):
    """All clicks, stereo, each clear of the rolling around it; returns the sound and the clicks used."""
    out = np.zeros((n + SR, 2))
    clicks = read_clicks(race, mo)
    bed = np.concatenate([[0], np.cumsum((roll ** 2).mean(axis=1))])
    times = np.array([c["t"] for c in clicks])
    power = np.array([(c["volume"] * c["near"]) ** 2 for c in clicks])
    for i, c in enumerate(clicks):
        rng = rng_for(race, 3, i)
        s = knock(rng, c["material"], c["volume"], c["pitch"], c["pace"]) * c["near"]
        # hits that share an instant share the loudness of about one and a half hits
        crowd = power[np.abs(times - c["t"]) < 0.010].sum() / max(power[i], 1e-9)
        s /= max(1.0, crowd) ** 0.5 / min(1.5, max(1.0, crowd) ** 0.25)
        together = int(np.sum(np.abs(times[:i] - c["t"]) < 0.0005))
        start = int(round((c["t"] + min(0.003, 0.0011 * together)) * SR))       # and do not start on one sample
        a, b = max(0, start - SR // 7), min(n, start + SR // 7)
        around = math.sqrt(max(0.0, bed[b] - bed[a]) / max(1, b - a)) if b > a else 0.0
        s *= max(1.0, around * 10 ** (CLEAR_DB / 20) / math.sqrt(np.mean(s[: SR // 100] ** 2)))
        left, right = pan_gains(c["pan"])
        for side, gain, late in ((0, left, max(0.0, c["pan"])), (1, right, max(0.0, -c["pan"]))):
            a = start + int(late * 0.00028 * SR)                    # the far microphone hears it a moment later
            if 0 <= a < n:
                out[a:a + len(s), side] += s * gain
    return KNOCK_ROOF * np.tanh(out[:n] / KNOCK_ROOF), clicks


# ---------------------------------------------------------------- countdown and finish
def chime(freqs, length, decay, level, wood=0.0):
    """Mallet notes, stereo: the note, a soft octave and a short high partial; wood adds the stroke."""
    n = int(length * SR)
    tt = np.arange(n) / SR
    out = np.zeros((n, 2))
    for i, f in enumerate(freqs):
        width = 0.0 if len(freqs) == 1 else 0.24 * (i / (len(freqs) - 1) - 0.5)
        for side, detune in ((0, -0.0006), (1, 0.0006)):
            w = 2 * np.pi * f * (1 + detune) * tt
            s = (np.sin(w) * np.exp(-tt * decay) + 0.26 * np.sin(2 * w) * np.exp(-tt * decay * 1.8)
                 + (0.16 + wood) * np.sin(3.98 * w) * np.exp(-tt * (decay * 3 + 25)))
            out[:, side] += s * (1 + (width if side else -width))
    env = np.clip(tt / 0.003, 0, 1) * np.clip((length - tt) / (0.25 * length), 0, 1)
    return out * env[:, None] * level / len(freqs)


CUES = {
    "beep": dict(freqs=[740], length=0.32, decay=12, level=0.16, wood=0.12),
    "go": dict(freqs=[1110, 1480], length=0.6, decay=6.5, level=0.23, wood=0.10),
    "win": dict(freqs=[880, 1108.7, 1318.5], length=1.7, decay=2.5, level=0.27, wood=0.06),
    "ding": dict(freqs=[1318.5], length=0.8, decay=6.5, level=0.15, wood=0.05),
    "end": dict(freqs=[523.3, 659.3, 784.0, 1046.5], length=3.6, decay=1.35, level=0.18, wood=0.04),
    "row": dict(freqs=[1046.5], length=0.7, decay=9, level=0.10, wood=0.14),
    "ask": dict(freqs=[784.0, 1174.7], length=1.6, decay=3.2, level=0.17, wood=0.06),
}


def cues(race, n):
    """Countdown and finish notes, and the gain (below 1) that the marbles get while they sound."""
    out = np.zeros((n, 2))
    duck = np.ones(n)
    for e in race["events"]:
        if e[1] not in CUES:
            continue
        note = CUES[e[1]]
        pitch = e[3] if len(e) > 3 else 1.0
        s = chime(**{**note, "freqs": [f * pitch for f in note["freqs"]]})
        a = int(round(e[0] * SR))
        if not 0 <= a < n:
            continue
        b = min(n, a + len(s))
        out[a:b] += s[: b - a] * float(e[2])
        depth = {"win": 0.5, "end": 0.5, "ding": 0.3, "go": 0.2}.get(e[1], 0.0)
        tt = (np.arange(n) / SR) - e[0]
        duck = np.minimum(duck, 1 - depth * ramp(tt, -0.02, 0.02) * (1 - ramp(tt, 0.2, 0.9)))
    return out, duck


# ---------------------------------------------------------------- room and master
def room(x):
    """A small wooden room around x: eight early reflections and a quarter of a second of tail."""
    n = int(0.42 * SR)
    tt = np.arange(n) / SR
    rng = np.random.default_rng(71)
    out = np.zeros_like(x)
    mid = x.mean(axis=1)
    for side, taps in ((0, (0.0071, 0.0127, 0.0193, 0.0311)), (1, (0.0083, 0.0143, 0.0221, 0.0287))):
        ir = np.zeros(n)
        for i, t in enumerate(taps):
            ir[int(t * SR)] = (-1) ** i * 0.30 * math.exp(-t / 0.022)
        ir += 0.0105 * rng.standard_normal(n) * np.exp(-tt / 0.065) * ramp(tt, 0.008, 0.035)
        ir = band(ir, 220, 4200, 1)
        ir[: int(0.004 * SR)] = 0
        out[:, side] = convolve(0.65 * mid + 0.35 * x[:, side], ir)
    return out


def loudness(x):
    """Integrated loudness in LUFS (ITU-R BS.1770: K weighting, 400 ms blocks, two gates)."""
    n = 1 << math.ceil(math.log2(len(x) + SR // 2))
    z = np.exp(-2j * np.pi * np.fft.rfftfreq(n, 1))
    h = np.ones(len(z), dtype=complex)
    k = math.tan(math.pi * 1681.974450955533 / SR)          # the head: a shelf of +4 dB
    q, vh = 0.7071752369554196, 10 ** (3.999843853973347 / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    b = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
    a = [1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    h *= (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)
    k, q = math.tan(math.pi * 38.13547087602444 / SR), 0.5003270373238773
    a0 = 1 + k / q + k * k
    h *= (1 - 2 * z + z * z) / (1 + 2 * (k * k - 1) / a0 * z + (1 - k / q + k * k) / a0 * z * z)
    weighted = np.fft.irfft(np.fft.rfft(x, n, axis=0) * h[:, None], n, axis=0)[: len(x)]
    total = np.concatenate([[0], np.cumsum((weighted ** 2).sum(axis=1))])
    size, hop = int(0.4 * SR), int(0.1 * SR)
    starts = np.arange(0, max(1, len(x) - size + 1), hop)
    blocks = (total[np.minimum(starts + size, len(x))] - total[starts]) / size
    loud = blocks[blocks > 10 ** ((-70 + 0.691) / 10)]
    if len(loud) == 0:
        return -math.inf
    loud = loud[loud > loud.mean() * 0.1]
    return -0.691 + 10 * math.log10(loud.mean())


def oversampled_peak(x):
    """Per sample: the largest magnitude of both channels between this sample and the next, at 4x the rate."""
    n = 1 << math.ceil(math.log2(len(x) + 64))
    spectrum = np.fft.rfft(x, n, axis=0)
    fine = np.zeros((4 * n // 2 + 1, 2), dtype=complex)
    fine[: len(spectrum)] = spectrum
    y = np.abs(np.fft.irfft(fine, 4 * n, axis=0) * 4)[: 4 * len(x)].max(axis=1)
    return y.reshape(-1, 4).max(axis=1)


def limit(x, ceiling):
    """Turn the level down smoothly around peaks above the ceiling, starting about 5 ms ahead of them."""
    need = np.minimum(1.0, ceiling / np.maximum(oversampled_peak(x), 1e-9))
    ahead = int(0.0015 * SR)
    held = need.copy()
    reach = 1
    while reach <= 2 * ahead:                           # running minimum by doubling
        held[:-reach] = np.minimum(held[:-reach], held[reach:])
        reach *= 2
    held = np.concatenate([np.full(ahead, held[0]), held[:-ahead]])
    gain = np.empty_like(held)
    back = math.exp(-1 / (0.045 * SR))
    level = 1.0
    for i, g in enumerate(held.tolist()):               # quick down, slow back up
        level = min(g, 1 - (1 - level) * back)
        gain[i] = level
    return x * smooth(gain, ahead)[:, None]


def master(x):
    """Bring the mix to the target loudness under the peak ceiling."""
    ceiling = 10 ** (CEILING_DB / 20)
    gain = 1.0
    y = x
    for _ in range(6):
        level = loudness(y)
        if not math.isfinite(level):
            return x
        if abs(level - TARGET_LUFS) < 0.1 and y is not x:
            break
        gain *= 10 ** ((TARGET_LUFS - level) / 20)
        y = limit(x * gain, ceiling)
    top = oversampled_peak(y).max()
    return y * min(1.0, ceiling / top)


def soundtrack(race):
    """The finished stereo mix of a race, and its parts by name."""
    n = int(round(len(race["frames"]) / race["fps"] * SR))
    mo = Motion(race)
    roll = rolling(race, mo, n)
    hits, clicks = knocks(race, mo, n, roll)
    notes, duck = cues(race, n)
    marbles = (roll + hits) * duck[:, None]
    mix = marbles + notes + room(marbles + 0.5 * notes)
    mix = np.column_stack([band(mix[:, 0], 60, None), band(mix[:, 1], 60, None)])
    edge = np.minimum(np.arange(n) / (0.005 * SR), (n - 1 - np.arange(n)) / (0.12 * SR))
    mix = master(mix * np.clip(edge, 0, 1)[:, None])
    return mix, {"rolling": roll, "knocks": hits, "notes": notes, "clicks": clicks, "motion": mo}


def write_wav(path, x):
    pcm = np.round(np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path + ".part", "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    os.replace(path + ".part", path)


def main():
    sys.stdout.reconfigure(errors="backslashreplace")   # a redirected console may not be able to encode the path
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    path = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) == 3 else os.path.splitext(path)[0] + ".wav"
    with open(path, encoding="utf-8") as fh:
        race = json.load(fh)
    mix, parts = soundtrack(race)
    write_wav(out, mix)
    print(f"wrote {out} ({len(mix) / SR:.2f} s, {len(parts['clicks'])} knocks, {loudness(mix):.1f} LUFS)")


if __name__ == "__main__":
    main()
