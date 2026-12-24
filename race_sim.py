"""Seeded marble race physics -> race_<seed>.json + race_<seed>.wav
(race_<seed>_classic.* with --classic, race_<seed>_countries.* with --countries,
race_<seed>_songs.* with --songs).

Usage: python race_sim.py [seed] [out_dir] [--classic] [--countries] [--songs]
By default every seed builds its own track: a mixer under the start gate,
sections drawn from a library (shuffled, randomized, mirrored) until the
course is long enough, then the finish funnel. The race is simulated and the
first layout that passes the health check (video length, finishers, no stuck
or escaped marbles) is kept, so a seed always gives the same race.
--classic rebuilds race.py's original track and reproduces race.py exactly;
checks/sim_matches_race.py proves that.
--countries makes each marble a country: the seed also picks 6 countries from COUNTRY_POOL
(from a random stream of its own, so the race itself is the same as without --countries), and the
JSON gives each marble a country name and a flag code (flags/<code>.png). The files get their own
names, so the plain race with the same number is left alone.
--songs races 5 marbles instead of 6 (orange sits out), each standing for a song: the seed also picks
5 songs from SONG_POOL (from a random stream of its own), and the JSON gives each marble the song's
title as its name, and its artist. The track is built the same way, but with one marble fewer the race
is not the plain one with the same number, and the health check may keep a different layout.
Frames after race_over_frame keep the final positions: the physics stops when the race ends.
"""
import json
import math
import os
import random
import sys
import wave

import numpy as np
import pymunk

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OPTIONS = [a for a in sys.argv[1:] if a.startswith("--")]
if any(a not in ("--classic", "--countries", "--songs") for a in OPTIONS):
    sys.exit(f"unknown option in {OPTIONS}: the options are --classic, --countries and --songs")
CLASSIC = "--classic" in OPTIONS
COUNTRIES = "--countries" in OPTIONS
SONGS = "--songs" in OPTIONS
if CLASSIC + COUNTRIES + SONGS > 1:
    sys.exit("--classic, --countries and --songs can't be used together: country and song races use "
             "the generated tracks, and a race is either countries or songs")
SEED = int(ARGS[0]) if ARGS else 7
OUT_DIR = ARGS[1] if len(ARGS) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
NAME = f"race_{SEED}" + ("_classic" if CLASSIC else "_countries" if COUNTRIES else "_songs" if SONGS else "")

W, H, FPS = 720, 1280, 30
SUB = 8
DT = 1.0 / (FPS * SUB)
GRAVITY = 1400
R = 17
START_Y = 238
GO_T = 2.8
SR = 44100
TARGET_TIME = 11.0      # keep adding sections until their estimated leader time reaches this (s)
MAX_SECTIONS = 9
MAX_ATTEMPTS = 60

MARBLES = [
    ("RED", (255, 71, 87)),
    ("BLUE", (61, 139, 255)),
    ("GREEN", (46, 213, 115)),
    ("YELLOW", (255, 211, 42)),
    ("PURPLE", (165, 94, 234)),
    ("ORANGE", (255, 159, 67)),
]
if SONGS:   # song races have five marbles: orange, the colour nearest to red and yellow, sits out
    MARBLES = MARBLES[:5]

# --countries: (flag code, name on screen); the flag images are flags/<code>.png, sources in flags/SOURCES.md
COUNTRY_POOL = [
    ("TW", "TAIWAN"), ("ID", "INDONESIA"), ("PH", "PHILIPPINES"), ("VN", "VIETNAM"), ("MY", "MALAYSIA"),
    ("TH", "THAILAND"), ("SG", "SINGAPORE"), ("JP", "JAPAN"), ("KR", "SOUTH KOREA"), ("CN", "CHINA"),
    ("IN", "INDIA"), ("US", "USA"), ("CA", "CANADA"), ("MX", "MEXICO"), ("BR", "BRAZIL"),
    ("GB", "UK"), ("FR", "FRANCE"), ("DE", "GERMANY"), ("IT", "ITALY"), ("AU", "AUSTRALIA"),
]
NEVER_TOGETHER = {"TW", "CN"}   # never in the same race


def pick_countries(seed):
    """The seed's 6 countries, in marble order. A random stream of their own, so adding or dropping
    --countries leaves the track and the race exactly as they were."""
    rng = random.Random(f"countries:{seed}")
    while True:
        pick = rng.sample(COUNTRY_POOL, len(MARBLES))
        if not NEVER_TOGETHER <= {code for code, _ in pick}:
            return pick


# --songs: (title, artist) as shown on screen; the top 20 of the Billboard Global 200, week of 2026-12-12
SONG_POOL = [
    ("Last Christmas", "Wham!"),
    ("All I Want For Christmas Is You", "Mariah Carey"),
    ("Rockin' Around The Christmas Tree", "Brenda Lee"),
    ("Jingle Bell Rock", "Bobby Helms"),
    ("Santa Tell Me", "Ariana Grande"),
    ("Flower In A Hurricane", "Justice, Tame Impala, SZA & King Gizzard & The Lizard Wizard"),
    ("Underneath The Tree", "Kelly Clarkson"),
    ("Let It Snow! Let It Snow! Let It Snow!", "Dean Martin"),
    ("Snowman", "Sia"),
    ("It's Beginning To Look A Lot Like Christmas", "Michael Buble"),
    ("Feliz Navidad", "Jose Feliciano"),
    ("It's The Most Wonderful Time Of The Year", "Andy Williams"),
    ("Stop The Wedding!", "Ashe"),
    ("BbY WOW", "Karol G With Judeline & rusowsky"),
    ("Sleigh Ride", "The Ronettes"),
    ("Babydoll", "Jamie Miller"),
    ("Housewife", "Tate McRae"),
    ("The Christmas Song (Merry Christmas To You)", 'Nat "King" Cole'),
    ("Christmas (Baby Please Come Home)", "Darlene Love"),
    ("Nicole Kidman", "ADELA"),
]


def pick_songs(seed):
    """The seed's 5 songs, in marble order, from a random stream of their own like pick_countries."""
    return random.Random(f"songs:{seed}").sample(SONG_POOL, len(MARBLES))


# ---------------------------------------------------------------- track
class Track:
    """Static geometry and spinning paddles, added to one pymunk space in call order."""

    def __init__(self, space):
        self.space = space
        self.segments = []   # (a, b, width)
        self.pegs = []       # (x, y, r)
        self.bumpers = []    # (x, y, r)
        self.paddles = []    # (body, half_len, width)
        self.labels = []     # (y, text)
        self.layout = []
        self.sections = []   # (name, top y, bottom y)
        self.gate = None
        self.finish_y = None
        self.course_h = None

    def seg(self, a, b, w=10, elast=0.3, fric=0.6):
        s = pymunk.Segment(self.space.static_body, a, b, w / 2)
        s.elasticity, s.friction = elast, fric
        self.space.add(s)
        self.segments.append((a, b, w))

    def circle(self, x, y, r, elast, store):
        c = pymunk.Circle(self.space.static_body, r, (x, y))
        c.elasticity, c.friction = elast, 0.4
        self.space.add(c)
        store.append((x, y, r))

    def peg(self, x, y, r=8):
        self.circle(x, y, r, 0.5, self.pegs)

    def bumper(self, x, y, r=38):
        self.circle(x, y, r, 1.05, self.bumpers)

    def paddle(self, cx, cy, spin, angle, half_len=130, width=14):
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        body.position = (cx, cy)
        body.angular_velocity = spin
        body.angle = angle
        shape = pymunk.Segment(body, (-half_len, 0), (half_len, 0), width / 2)
        shape.elasticity, shape.friction = 0.6, 0.5
        self.space.add(body, shape)
        self.paddles.append((body, half_len, width))

    def add_gate(self):
        self.gate = pymunk.Segment(self.space.static_body, (40, 262), (680, 262), 5)
        self.gate.elasticity, self.gate.friction = 0.1, 0.8
        self.space.add(self.gate)

    def walls(self):
        self.seg((20, 0), (20, self.course_h), 12)
        self.seg((700, 0), (700, self.course_h), 12)
        self.seg((20, 120), (700, 120), 10)


def build_classic(t):
    """race.py's track, built in race.py's order (the order changes the physics)."""
    t.finish_y, t.course_h = 4700, 5100
    t.walls()
    t.add_gate()
    for k in range(5):
        y0 = 400 + k * 230
        if k % 2 == 0:
            t.seg((20, y0), (590, y0 + 110))
        else:
            t.seg((700, y0), (130, y0 + 110))
    for r in range(13):
        y = 1560 + 80 * r
        xs = [80 + 88 * j for j in range(7)] if r % 2 == 0 else [124 + 88 * j for j in range(7)]
        for x in xs:
            t.peg(x, y)
    for (cx, cy, spin) in [(230, 2780, 2.0), (490, 3020, -2.4), (260, 3270, 2.2)]:
        t.paddle(cx, cy, spin, random.uniform(0, math.pi))
    t.seg((20, 2660), (120, 2700))
    t.seg((700, 2660), (600, 2700))
    t.seg((20, 3000), (110, 3040))
    t.seg((700, 3140), (600, 3180))
    for (x, y) in [(170, 3640), (450, 3690), (310, 3880), (570, 3930), (160, 4100), (440, 4170)]:
        t.bumper(x, y)
    t.seg((20, 4380), (300, 4620))
    t.seg((700, 4380), (420, 4620))
    t.seg((20, 4950), (360, 5080))
    t.seg((360, 5080), (700, 4950))
    t.labels = [(360, "ZIGZAG"), (1490, "PEG STORM"), (2600, "SPINNERS"), (3480, "BUMPERS"), (4300, "FINAL DROP")]
    t.layout = ["classic"]
    t.sections = [("zigzag", 400, 1430), ("pegs", 1560, 2520), ("spinners", 2660, 3410),
                  ("bumpers", 3600, 4210), ("finish", 4300, 4700)]


# ---------------------------------------------------------------- generated sections
class Mirror:
    """Reflects x across the track centre when on, so a section can face either way."""

    def __init__(self, on):
        self.on = on

    def __call__(self, x, y):
        return (W - x, y) if self.on else (x, y)

    def spin(self, s):
        return -s if self.on else s


def mixer(t, rng, y):
    """A peg under every start slot, then a row in the gaps, so the start slot stops deciding the race."""
    for x in range(130, 600, 92):
        t.peg(x + rng.uniform(-6, 6), y)
    for x in range(84, 650, 92):
        t.peg(x, y + 72)
    return y + 72


# Builders return (bottom y, estimated leader seconds, exit side before mirroring). Ramp
# sections start their first ramp at the left wall, so the generator can line that ramp up
# under the side the previous ramp section lets the marbles out.
def zigzag(t, rng, y, m):
    n = rng.randint(3, 4)
    step = rng.randint(210, 250)
    drop = rng.randint(95, 130)
    for k in range(n):
        y0 = y + k * step
        if k % 2 == 0:
            t.seg(m(20, y0), m(590, y0 + drop))
        else:
            t.seg(m(700, y0), m(130, y0 + drop))
    return y + (n - 1) * step + drop, 2.18 * n, "right" if n % 2 else "left"


def switchbacks(t, rng, y, m):
    """Short ledges from alternating walls that overlap past the middle, so marbles keep doubling back."""
    n = rng.randint(3, 4)
    step = rng.randint(130, 150)
    reach = rng.randint(430, 470)
    drop = rng.randint(70, 90)
    for k in range(n):
        y0 = y + k * step
        if k % 2 == 0:
            t.seg(m(20, y0), m(20 + reach, y0 + drop))
        else:
            t.seg(m(700, y0), m(700 - reach, y0 + drop))
    return y + (n - 1) * step + drop, 2.46 * n, "middle"


def hills(t, rng, y, m):
    """Zigzag ramps with a wavy surface; every piece still runs downhill, so there is no pocket to stop in."""
    n = rng.randint(3, 4)
    step = rng.randint(260, 300)
    bump = rng.randint(10, 15)
    for k in range(n):
        y0 = y + k * step
        x_from, x_to = (20, 590) if k % 2 == 0 else (700, 130)
        pts = []
        for j in range(6):
            off = 0 if j in (0, 5) else (bump if j % 2 else -bump)
            pts.append((x_from + (x_to - x_from) * j / 5, y0 + 200 * j / 5 + off))
        for a, b in zip(pts, pts[1:]):
            t.seg(m(*a), m(*b))
    return y + (n - 1) * step + 200, 1.6 * n, "right" if n % 2 else "left"


def peg_storm(t, rng, y, m):
    rows = rng.randint(8, 12)
    dx = rng.choice([84, 88, 92])
    dy = rng.randint(72, 86)
    r = rng.choice([7, 8, 9])
    x0 = W / 2 - 3 * dx
    for row in range(rows):
        if row % 2 == 0:
            xs = [x0 + j * dx for j in range(7)]
        else:
            # pegs tucked against both walls: no straight drop down the side, and too
            # tight a gap for a marble to wedge into
            xs = [28 + r] + [x0 + dx / 2 + j * dx for j in range(6)] + [W - 28 - r]
        for x in xs:
            t.peg(*m(x, y + row * dy), r)
    return y + (rows - 1) * dy, 0.167 * rows, "wide"


def spinners(t, rng, y, m):
    n = rng.randint(2, 3)
    step = rng.randint(230, 260)
    t.seg(m(20, y), m(80, y + 25))
    t.seg(m(700, y), m(640, y + 25))
    for k in range(n):
        # jitter only towards the middle, so a paddle's sweep stays clear of the wall deflectors
        cx = 230 + rng.randint(0, 25) if k % 2 == 0 else 490 - rng.randint(0, 25)
        spin = rng.uniform(1.8, 2.6) * rng.choice([-1, 1])
        t.paddle(*m(cx, y + 150 + k * step), m.spin(spin), rng.uniform(0, math.pi))
        if k:
            yy = y + 150 + k * step - step // 2
            if k % 2:
                t.seg(m(20, yy), m(90, yy + 30))
            else:
                t.seg(m(700, yy), m(630, yy + 30))
    return y + 150 + (n - 1) * step + 140, 0.33 * n, "wide"


def bumper_field(t, rng, y, m):
    n = rng.randint(5, 7)
    depth = rng.randint(480, 580)
    pts = []
    for _ in range(400):
        if len(pts) == n:
            break
        x, yy = rng.uniform(110, 610), y + rng.uniform(40, depth)
        if all((x - px) ** 2 + (yy - py) ** 2 >= 125 ** 2 for px, py in pts):
            pts.append((x, yy))
    for x, yy in pts:
        t.bumper(*m(x, yy))
    return y + depth + 40, 0.55, "wide"


def funnels(t, rng, y, m):
    n = rng.randint(2, 3)
    step = rng.randint(220, 260)
    for k in range(n):
        y0 = y + k * step
        gx = rng.uniform(250, 470)
        half = rng.uniform(50, 56)   # exit about three marbles wide, too wide for three to arch across
        drop = rng.uniform(110, 150)
        t.seg(m(20, y0), m(gx - half, y0 + drop))
        t.seg(m(700, y0), m(gx + half, y0 + drop))
    return y + (n - 1) * step + 150, 0.62 * n, "middle"


def lanes(t, rng, y, m):
    n = rng.randint(3, 4)
    length = rng.randint(420, 560)
    edges = [20 + 680 * k / n for k in range(n + 1)]
    for x in edges[1:-1]:
        t.seg(m(x, y), m(x, y + length), 8)
    for i in range(n):
        cx = (edges[i] + edges[i + 1]) / 2
        for j, yy in enumerate(range(int(y) + 90, int(y + length) - 40, 110)):
            t.peg(*m(cx + (22 if (i + j) % 2 else -22), yy))
    return y + length + 60, 0.56, "wide"


def windmills(t, rng, y, m):
    rows = rng.randint(1, 2)
    for row in range(rows):
        cy = y + 110 + row * 240
        xs = [150, 360, 570] if row % 2 == 0 else [255, 465]   # sweeps 38 px apart: room for a marble
        base = rng.uniform(2.2, 3.2)
        for i, x in enumerate(xs):
            spin = base if (i + row) % 2 == 0 else -base
            t.paddle(*m(x, cy), m.spin(spin), rng.uniform(0, math.pi), half_len=80, width=12)
    return y + 110 + (rows - 1) * 240 + 130, 0.23 * rows, "wide"


# name: (builder, label, typical leader seconds)
SECTIONS = {
    "zigzag": (zigzag, "ZIGZAG", 7.6),
    "switchbacks": (switchbacks, "SWITCHBACKS", 8.6),
    "hills": (hills, "ROLLING HILLS", 5.6),
    "funnels": (funnels, "FUNNELS", 1.6),
    "spinners": (spinners, "SPINNERS", 0.8),
    "pegs": (peg_storm, "PEG STORM", 1.7),
    "bumpers": (bumper_field, "BUMPERS", 0.53),
    "lanes": (lanes, "LANES", 0.54),
    "windmills": (windmills, "WINDMILLS", 0.36),
}


def finish(t, y):
    t.labels.append((y, "FINAL DROP"))
    t.seg((20, y + 80), (300, y + 320))
    t.seg((700, y + 80), (420, y + 320))
    t.finish_y = y + 400
    t.seg((20, y + 650), (360, y + 780))
    t.seg((360, y + 780), (700, y + 650))
    t.course_h = y + 800


RAMP_CATCH = {"zigzag": 500, "hills": 500, "switchbacks": 430}   # how far in the catch deflector reaches


def catch(t, y, m, reach_to):
    """Deflector over the low end of a ramp section's first ramp: marbles arriving on that side
    are steered onto the ramp instead of dropping past it."""
    t.seg(m(700, y - 90), m(reach_to, y - 10))


def build_generated(t, rng):
    t.add_gate()
    y = mixer(t, rng, 320)
    t.sections.append(("mixer", 320, y))
    est, prev, used, side = 0.0, None, [], "wide"
    while est < TARGET_TIME and len(used) < MAX_SECTIONS:
        left = TARGET_TIME - est
        # the two big ramp sections may not open the course, so every race gets at least three
        cap = left + 1.0 if len(used) >= 2 else min(left + 1.0, 0.55 * TARGET_TIME)
        fits = [n for n in sorted(SECTIONS)
                if n != prev and used.count(n) < 2 and SECTIONS[n][2] <= cap]
        fits = fits or [n for n in sorted(SECTIONS) if n != prev and used.count(n) < 2]
        if not fits:
            break
        if len(t.layout) >= 6:   # wrap up with one of the sections that cover most of what is left
            most = max(SECTIONS[n][2] for n in fits)
            fits = [n for n in fits if SECTIONS[n][2] >= most - 1.0]
        name = rng.choice(fits)
        build, label, _ = SECTIONS[name]
        if name in RAMP_CATCH and side in ("left", "right"):
            mirror = side == "right"   # first ramp starts under the side the marbles come out
        else:
            mirror = rng.random() < 0.5
        m = Mirror(mirror)
        t.labels.append((y + 60, label))
        top = y + 130
        if name in RAMP_CATCH and side == "wide":
            catch(t, top, m, RAMP_CATCH[name])
        y, seconds, side = build(t, rng, top, m)
        if mirror:
            side = {"left": "right", "right": "left"}.get(side, side)
        est += seconds
        prev = name
        used.append(name)
        t.layout.append(name + ("/mirrored" if mirror else ""))
        t.sections.append((name, top, y))
    finish(t, y + 140)
    t.sections.append(("finish", y + 140, t.finish_y))
    t.walls()


# ---------------------------------------------------------------- race
def add_marbles(space):
    start_xs = [130, 222, 314, 406, 498, 590]
    random.shuffle(start_xs)
    marbles = []
    for i in range(len(MARBLES)):
        mass = 1.0
        body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0, R))
        body.position = (start_xs[i] + random.uniform(-4, 4), START_Y)
        shape = pymunk.Circle(body, R)
        shape.elasticity, shape.friction = 0.55, 0.6
        space.add(body, shape)
        marbles.append({"body": body, "prev_v": pymunk.Vec2d(0, 0), "slow": 0.0, "last_click": -1.0})
    return marbles


def race(space, track, marbles):
    def standings(now_finished):
        fin = list(now_finished)
        rest = [i for i in range(len(marbles)) if i not in fin]
        rest.sort(key=lambda i: -marbles[i]["body"].position.y)
        return fin + rest

    events = []  # (time, kind, vol)
    frames = []  # state shown on each video frame, after that frame's physics step
    gate_on = True
    gate_open_frame = None
    finished = []
    winner_t = None
    race_over_t = None
    race_over_frame = None
    final_order = None
    cam = 0.0
    frame = 0
    beeps_done = set()
    g_frame = pymunk.Vec2d(0, GRAVITY / FPS)

    while True:
        t = frame / FPS
        for (t0, kind) in [(1.0, "beep"), (1.6, "beep"), (2.2, "beep"), (GO_T, "go")]:
            if t >= t0 and t0 not in beeps_done:
                beeps_done.add(t0)
                events.append((t0, kind, 1.0))
        if gate_on and t >= GO_T:
            space.remove(track.gate)
            gate_on = False
            gate_open_frame = frame

        if race_over_t is None:
            for _ in range(SUB):
                space.step(DT)

            for idx, m in enumerate(marbles):
                b = m["body"]
                v = b.velocity
                dv = (v - m["prev_v"] - g_frame).length
                if dv > 140 and t - m["last_click"] > 0.035:
                    events.append((t, "click", min(1.0, dv / 900)))
                    m["last_click"] = t
                m["prev_v"] = v
                if idx not in finished and b.position.y > track.finish_y:
                    finished.append(idx)
                    events.append((t, "win" if len(finished) == 1 else "ding", 1.0))
                    if winner_t is None:
                        winner_t = t
                if not gate_on and idx not in finished:
                    if v.length < 20:
                        m["slow"] += 1 / FPS
                        if m["slow"] > 1.0:
                            b.apply_impulse_at_local_point((random.uniform(-160, 160), -260))
                            m["slow"] = 0
                    else:
                        m["slow"] = 0

            done_all = len(finished) == len(marbles)
            timeout = (winner_t is not None and t - winner_t > 5.0) or (t - GO_T > 70)
            if done_all or timeout:
                race_over_t = t
                race_over_frame = frame
                final_order = standings(finished)
                events.append((t, "end", 1.0))

        # camera
        if not gate_on:
            live = [m["body"].position.y for i, m in enumerate(marbles) if i not in finished]
            lead = max(live) if live else track.finish_y
            target = lead - H * 0.42
            cam += (target - cam) * 0.10
            cam = max(0.0, min(cam, track.course_h - H))

        frames.append({
            "marbles": [[m["body"].position.x, m["body"].position.y, m["body"].angle] for m in marbles],
            "paddles": [pb.angle for (pb, _, _) in track.paddles],
            "paddle_ends": [[*pb.local_to_world((-hl, 0)), *pb.local_to_world((hl, 0))]
                            for (pb, hl, _) in track.paddles],
            "cam": cam,
            "order": standings(finished),
            "finished": len(finished),
        })
        frame += 1
        if race_over_t is not None and t - race_over_t > 4.0:
            break

    return {"frames": frames, "events": events, "finished": finished, "winner_t": winner_t,
            "race_over_t": race_over_t, "race_over_frame": race_over_frame,
            "final_order": final_order, "gate_open_frame": gate_open_frame}


# ---------------------------------------------------------------- health check
def max_stall(res):
    """Longest time (s) any racing marble went without getting 40 px lower."""
    frames = res["frames"]
    start, end = res["gate_open_frame"], res["race_over_frame"]
    done_at = {}
    for f in range(1, len(frames)):
        for i in frames[f]["order"][frames[f - 1]["finished"]:frames[f]["finished"]]:
            done_at[i] = f
    worst = 0
    for i in range(len(MARBLES)):
        best, last = frames[start]["marbles"][i][1], start
        for f in range(start, done_at.get(i, end) + 1):
            y = frames[f]["marbles"][i][1]
            if y > best + 40:
                best, last = y, f
            worst = max(worst, f - last)
    return worst / FPS


def health(res):
    """Why a generated race is not fit to publish, or None if it is."""
    frames = res["frames"]
    if res["winner_t"] is None:
        return "no winner"
    duration = len(frames) / FPS
    if not 25.0 <= duration <= 35.0:
        return f"duration {duration:.1f}s"
    if res["winner_t"] - GO_T < 12.0:
        return "winner too fast"
    if len(res["finished"]) < 4:
        return f"only {len(res['finished'])} finished"
    for fr in frames:
        for x, y, _ in fr["marbles"]:
            if not (20 < x < 700 and y > 100):
                return "marble escaped"
    stall = max_stall(res)
    if stall > 6.0:
        return f"stall {stall:.1f}s"
    return None


def dispose(space):
    """Empty a space by hand before dropping it. Letting pymunk free a full space can
    abort the process when the garbage collector runs mid-teardown (seed 301 did)."""
    space.remove(*space.shapes, *space.bodies)


# ---------------------------------------------------------------- main
rejected = []
for attempt in range(1 if CLASSIC else MAX_ATTEMPTS):
    random.seed(SEED)
    space = pymunk.Space()
    space.gravity = (0, GRAVITY)
    track = Track(space)
    if CLASSIC:
        build_classic(track)
    else:
        build_generated(track, random.Random(f"track:{SEED}:{attempt}"))
    res = race(space, track, add_marbles(space))
    problem = None if CLASSIC else health(res)
    if problem is None:
        break
    rejected.append({"layout": track.layout, "reason": problem})
    dispose(space)
else:
    sys.exit(f"seed {SEED}: no healthy track in {MAX_ATTEMPTS} attempts: {rejected}")

events = res["events"]
duration = len(res["frames"]) / FPS

# ---------------------------------------------------------------- audio synth
n_total = int(duration * SR) + SR
audio = np.zeros(n_total, dtype=np.float64)
rng = np.random.default_rng(SEED)


def add(sig, t0):
    i = int(t0 * SR)
    j = min(n_total, i + len(sig))
    audio[i:j] += sig[: j - i]


def tone(freqs, dur, decay, amp):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    s = sum(np.sin(2 * np.pi * f * tt) for f in freqs) / len(freqs)
    env = np.exp(-tt * decay) * np.clip(tt / 0.004, 0, 1)
    return s * env * amp


for (t0, kind, vol) in events:
    if kind == "click":
        n = int(0.05 * SR)
        tt = np.arange(n) / SR
        f = rng.uniform(2300, 4200)
        s = 0.55 * np.sin(2 * np.pi * f * tt) * np.exp(-tt * 170)
        s += 0.45 * np.sin(2 * np.pi * rng.uniform(800, 1100) * tt) * np.exp(-tt * 80)
        s += 0.25 * rng.standard_normal(n) * np.exp(-tt * 450)
        add(s * 0.22 * vol, t0)
    elif kind == "beep":
        add(tone([740], 0.18, 14, 0.35), t0)
    elif kind == "go":
        add(tone([1110, 1480], 0.35, 8, 0.4), t0)
    elif kind == "win":
        add(tone([880, 1108.7, 1318.5], 1.4, 2.5, 0.45), t0)
    elif kind == "ding":
        add(tone([1318.5], 0.5, 7, 0.22), t0)
    elif kind == "end":
        add(tone([523.3, 659.3, 784.0, 1046.5], 1.6, 2.2, 0.4), t0)

audio = audio[: int(duration * SR)]
peak = np.max(np.abs(audio)) or 1.0
audio = np.tanh(audio / peak * 1.2) * 0.85
pcm = (audio * 32767).astype(np.int16)
stereo = np.repeat(pcm[:, None], 2, axis=1)

# ---------------------------------------------------------------- output
os.makedirs(OUT_DIR, exist_ok=True)
with wave.open(os.path.join(OUT_DIR, NAME + ".wav"), "wb") as wf:
    wf.setnchannels(2)
    wf.setsampwidth(2)
    wf.setframerate(SR)
    wf.writeframes(stereo.tobytes())

# walls first, so a renderer drawing in list order puts them underneath, as race.py does
segments = track.segments if CLASSIC else track.segments[-3:] + track.segments[:-3]
data = {
    "seed": SEED,
    "mode": "classic" if CLASSIC else "generated",
    "track_attempt": attempt,
    "rejected_attempts": rejected,
    "layout": track.layout,
    "sections": [list(s) for s in track.sections],
    "fps": FPS,
    "canvas": [W, H],
    "go_t": GO_T,
    "start_y": START_Y,
    "gate_open_frame": res["gate_open_frame"],
    "race_over_frame": res["race_over_frame"],
    "finish_y": track.finish_y,
    "course_h": track.course_h,
    "marble_radius": R,
    "marbles": ([{"name": name, "color": list(col), "flag": code}
                 for (_, col), (code, name) in zip(MARBLES, pick_countries(SEED))] if COUNTRIES
                else [{"name": title, "artist": artist, "color": list(col)}
                      for (_, col), (title, artist) in zip(MARBLES, pick_songs(SEED))] if SONGS
                else [{"name": name, "color": list(col)} for (name, col) in MARBLES]),
    "track": {
        "segments": [[a[0], a[1], b[0], b[1], w] for (a, b, w) in segments],
        "pegs": [list(p) for p in track.pegs],
        "bumpers": [list(p) for p in track.bumpers],
        "paddles": [[pb.position.x, pb.position.y, hl, w] for (pb, hl, w) in track.paddles],
        "gate": [40, 262, 680, 262, 10],
        "section_labels": [[y, label] for (y, label) in track.labels],
    },
    "winner_t": res["winner_t"],
    "race_over_t": res["race_over_t"],
    "final_order": res["final_order"],
    "events": [list(e) for e in events],
    "frames": res["frames"],
}
with open(os.path.join(OUT_DIR, NAME + ".json"), "w", encoding="utf-8") as f:
    json.dump(data, f, separators=(",", ":"))
dispose(space)

fo = res["final_order"]
wt = f"{res['winner_t'] - GO_T:.1f}s" if res["winner_t"] else "none"
names = [m["name"] for m in data["marbles"]]
print(f"seed={SEED} duration={duration:.1f}s winner={names[fo[0]]} "
      f"order={[names[i] for i in fo]} finished={len(res['finished'])} "
      f"winner_after_go={wt} track={'+'.join(track.layout)} attempt={attempt}")
