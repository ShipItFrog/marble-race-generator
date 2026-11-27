"""Seeded 2D physics marble race -> vertical MP4 with collision audio.

Usage: python race.py [seed] [out.mp4]
Same seed = same race. Change the seed to get a new race.
"""
import math
import os
import random
import subprocess
import sys
import wave

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import numpy as np
import pygame
import pygame.gfxdraw
import pymunk

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7
OUT = sys.argv[2] if len(sys.argv) > 2 else "marble_race.mp4"
WORK = os.path.dirname(os.path.abspath(OUT))
random.seed(SEED)
np.random.seed(SEED)

W, H, FPS = 720, 1280, 30
SUB = 8
DT = 1.0 / (FPS * SUB)
GRAVITY = 1400
R = 17
FINISH_Y = 4700
COURSE_H = 5100
GO_T = 2.8
SR = 44100

def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("none of these fonts exist: " + ", ".join(paths))


FONT_XB = first_existing("/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
                         r"C:\Windows\Fonts\seguibl.ttf")
FONT_B = first_existing("/usr/share/fonts/opentype/inter/Inter-Bold.otf",
                        r"C:\Windows\Fonts\segoeuib.ttf")

MARBLES = [
    ("RED", (255, 71, 87)),
    ("BLUE", (61, 139, 255)),
    ("GREEN", (46, 213, 115)),
    ("YELLOW", (255, 211, 42)),
    ("PURPLE", (165, 94, 234)),
    ("ORANGE", (255, 159, 67)),
]

LINE = (205, 214, 235)
LINE_SHADOW = (8, 10, 18)
PEG = (150, 165, 205)
PADDLE = (255, 200, 80)
GRID = (22, 28, 46)
LABEL = (44, 54, 84)

# ---------------------------------------------------------------- physics
space = pymunk.Space()
space.gravity = (0, GRAVITY)
static = space.static_body

segments = []   # (a, b, width) for drawing
pegs = []       # (x, y, r)
bumpers = []    # (x, y, r)
paddles = []    # (body, half_len, width)


def seg(a, b, w=10, elast=0.3, fric=0.6):
    s = pymunk.Segment(static, a, b, w / 2)
    s.elasticity, s.friction = elast, fric
    space.add(s)
    segments.append((a, b, w))
    return s


def circle_static(x, y, r, elast, store):
    c = pymunk.Circle(static, r, (x, y))
    c.elasticity, c.friction = elast, 0.4
    space.add(c)
    store.append((x, y, r))


# walls
seg((20, 0), (20, COURSE_H), 12)
seg((700, 0), (700, COURSE_H), 12)
seg((20, 120), (700, 120), 10)

# start gate (removed at GO)
gate = pymunk.Segment(static, (40, 262), (680, 262), 5)
gate.elasticity, gate.friction = 0.1, 0.8
space.add(gate)
GATE_DRAW = ((40, 262), (680, 262), 10)

# section A: zigzag ramps
for k in range(5):
    y0 = 400 + k * 230
    if k % 2 == 0:
        seg((20, y0), (590, y0 + 110))
    else:
        seg((700, y0), (130, y0 + 110))

# section B: peg storm
for r in range(13):
    y = 1560 + 80 * r
    xs = [80 + 88 * j for j in range(7)] if r % 2 == 0 else [124 + 88 * j for j in range(7)]
    for x in xs:
        circle_static(x, y, 8, 0.5, pegs)

# section C: spinners + deflectors
for (cx, cy, w_ang) in [(230, 2780, 2.0), (490, 3020, -2.4), (260, 3270, 2.2)]:
    body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
    body.position = (cx, cy)
    body.angular_velocity = w_ang
    body.angle = random.uniform(0, math.pi)
    shape = pymunk.Segment(body, (-130, 0), (130, 0), 7)
    shape.elasticity, shape.friction = 0.6, 0.5
    space.add(body, shape)
    paddles.append((body, 130, 14))
seg((20, 2660), (120, 2700))
seg((700, 2660), (600, 2700))
seg((20, 3000), (110, 3040))
seg((700, 3140), (600, 3180))

# section D: bumpers
for (x, y) in [(170, 3640), (450, 3690), (310, 3880), (570, 3930), (160, 4100), (440, 4170)]:
    circle_static(x, y, 38, 1.05, bumpers)

# finish funnel + collection floor
seg((20, 4380), (300, 4620))
seg((700, 4380), (420, 4620))
seg((20, 4950), (360, 5080))
seg((360, 5080), (700, 4950))

SECTION_LABELS = [(360, "ZIGZAG"), (1490, "PEG STORM"), (2600, "SPINNERS"),
                  (3480, "BUMPERS"), (4300, "FINAL DROP")]

# marbles
start_xs = [130, 222, 314, 406, 498, 590]
random.shuffle(start_xs)
marbles = []
for i, (name, col) in enumerate(MARBLES):
    mass = 1.0
    body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0, R))
    body.position = (start_xs[i] + random.uniform(-4, 4), 238)
    shape = pymunk.Circle(body, R)
    shape.elasticity, shape.friction = 0.55, 0.6
    space.add(body, shape)
    marbles.append({"name": name, "col": col, "body": body, "trail": [],
                    "prev_v": pymunk.Vec2d(0, 0), "slow": 0.0, "last_click": -1.0})

# ---------------------------------------------------------------- drawing
pygame.init()
screen = pygame.Surface((W, H))
_fonts = {}
_text_cache = {}


def font(size, bold=True):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = pygame.font.Font(FONT_XB if bold else FONT_B, size)
    return _fonts[key]


def text(s, size, color, bold=True):
    key = (s, size, color, bold)
    if key not in _text_cache:
        _text_cache[key] = font(size, bold).render(s, True, color)
    return _text_cache[key]


def blit_center(surf, img, cx, cy, shadow=True):
    if shadow:
        sh = img.copy()
        sh.fill((0, 0, 0, 255), special_flags=pygame.BLEND_RGBA_MIN)
        sh.set_alpha(150)
        surf.blit(sh, sh.get_rect(center=(cx + 3, cy + 4)))
    surf.blit(img, img.get_rect(center=(cx, cy)))


def aa_circle(surf, x, y, r, c):
    x, y, r = int(round(x)), int(round(y)), max(1, int(round(r)))
    pygame.gfxdraw.aacircle(surf, x, y, r, c)
    pygame.gfxdraw.filled_circle(surf, x, y, r, c)


def thick_line(surf, a, b, w, c):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy) or 1
    nx, ny = -dy / L * w / 2, dx / L * w / 2
    pts = [(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny), (ax - nx, ay - ny)]
    pts = [(int(round(px)), int(round(py))) for px, py in pts]
    pygame.gfxdraw.aapolygon(surf, pts, c)
    pygame.gfxdraw.filled_polygon(surf, pts, c)
    aa_circle(surf, ax, ay, w / 2, c)
    aa_circle(surf, bx, by, w / 2, c)


def make_marble_sprite(col, r):
    S = 4
    size = (2 * r + 4) * S
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size / 2
    yy, xx = np.mgrid[0:size, 0:size]
    nx = (xx - c + 0.5) / (r * S)
    ny = (yy - c + 0.5) / (r * S)
    d2 = nx * nx + ny * ny
    inside = d2 <= 1.0
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    lx, ly, lz = -0.45, -0.55, 0.70
    ln = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx / ln, ly / ln, lz / ln
    diff = np.clip(nx * lx + ny * ly + nz * lz, 0, 1)
    hx, hy, hz = lx, ly, lz + 1
    hn = math.sqrt(hx * hx + hy * hy + hz * hz)
    spec = np.clip((nx * hx + ny * hy + nz * hz) / hn, 0, 1) ** 60
    rim = np.clip((d2 - 0.75) / 0.25, 0, 1) * 0.25
    base = np.array(col, dtype=float)
    rgb = base[None, None, :] * (0.30 + 0.80 * diff[..., None]) * (1 - rim[..., None])
    rgb += 255 * 0.85 * spec[..., None]
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    px = pygame.surfarray.pixels3d(surf)
    px[...] = np.transpose(rgb, (1, 0, 2))
    del px
    al = pygame.surfarray.pixels_alpha(surf)
    al[...] = np.transpose(np.where(inside, 255, 0).astype(np.uint8))
    del al
    return pygame.transform.smoothscale(surf, (size // S, size // S))


def make_glow(col, r):
    size = int(r * 6)
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size / 2
    yy, xx = np.mgrid[0:size, 0:size]
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (size / 2)
    a = np.clip(np.exp(-(d ** 2) * 4.5) * 110, 0, 255).astype(np.uint8)
    px = pygame.surfarray.pixels3d(surf)
    px[...] = np.array(col, dtype=np.uint8)
    del px
    al = pygame.surfarray.pixels_alpha(surf)
    al[...] = a.T
    del al
    return surf


for m in marbles:
    m["sprite"] = make_marble_sprite(m["col"], R)
    m["glow"] = make_glow(m["col"], R)
    m["dot"] = make_marble_sprite(m["col"], 8)
    m["trail_sprites"] = []
    for k in range(8):
        rr = max(2, int(R * (0.25 + 0.45 * k / 7)))
        s = make_marble_sprite(m["col"], rr)
        s.set_alpha(int(25 + 70 * k / 7))
        m["trail_sprites"].append(s)

# background gradient
BG = pygame.Surface((W, H))
for y in range(H):
    t = y / H
    c = (int(16 - 6 * t), int(20 - 8 * t), int(36 - 14 * t))
    pygame.draw.line(BG, c, (0, y), (W, y))

PANEL = pygame.Surface((216, 6 * 38 + 20), pygame.SRCALPHA)
pygame.draw.rect(PANEL, (0, 0, 0, 150), PANEL.get_rect(), border_radius=16)

DIM = pygame.Surface((W, H), pygame.SRCALPHA)
DIM.fill((5, 7, 14, 238))


def checker(surf, y, x0=26, x1=694, sq=16):
    cols = [(240, 240, 240), (20, 20, 24)]
    for row in range(2):
        for i, x in enumerate(range(x0, x1, sq)):
            c = cols[(i + row) % 2]
            pygame.draw.rect(surf, c, (x, int(y) - sq + row * sq, min(sq, x1 - x), sq))


def standings(now_finished):
    """Return marble indices in current race order."""
    fin = list(now_finished)
    rest = [i for i in range(len(marbles)) if i not in fin]
    rest.sort(key=lambda i: -marbles[i]["body"].position.y)
    return fin + rest


def draw_world(cam):
    screen.blit(BG, (0, 0))
    off = -(cam % 120)
    y = off
    while y < H:
        pygame.draw.line(screen, GRID, (0, int(y)), (W, int(y)), 1)
        y += 120
    for (ly, label) in SECTION_LABELS:
        sy = ly - cam
        if -60 < sy < H + 60:
            blit_center(screen, text(label, 46, LABEL), W // 2, sy, shadow=False)
    # finish line
    fy = FINISH_Y - cam
    if -40 < fy < H + 40:
        checker(screen, fy)
        blit_center(screen, text("FINISH", 30, (240, 240, 240)), W // 2, fy - 40)
    # static segments
    for (a, b, w) in segments:
        if max(a[1], b[1]) < cam - 20 or min(a[1], b[1]) > cam + H + 20:
            continue
        thick_line(screen, (a[0] + 3, a[1] - cam + 5), (b[0] + 3, b[1] - cam + 5), w, LINE_SHADOW)
        thick_line(screen, (a[0], a[1] - cam), (b[0], b[1] - cam), w, LINE)
    if gate_on:
        a, b, w = GATE_DRAW
        thick_line(screen, (a[0], a[1] - cam), (b[0], b[1] - cam), w, (255, 120, 120))
    for (x, y, r) in pegs:
        sy = y - cam
        if -20 < sy < H + 20:
            aa_circle(screen, x + 2, sy + 3, r, LINE_SHADOW)
            aa_circle(screen, x, sy, r, PEG)
            aa_circle(screen, x - 2, sy - 2, r * 0.4, (205, 215, 240))
    for (x, y, r) in bumpers:
        sy = y - cam
        if -60 < sy < H + 60:
            aa_circle(screen, x + 3, sy + 5, r, LINE_SHADOW)
            aa_circle(screen, x, sy, r, (255, 90, 170))
            aa_circle(screen, x, sy, r - 7, (40, 30, 70))
            aa_circle(screen, x, sy, r - 16, (255, 90, 170))
    for (body, hl, w) in paddles:
        a = body.local_to_world((-hl, 0))
        b = body.local_to_world((hl, 0))
        if max(a.y, b.y) < cam - 20 or min(a.y, b.y) > cam + H + 20:
            continue
        thick_line(screen, (a.x + 3, a.y - cam + 5), (b.x + 3, b.y - cam + 5), w, LINE_SHADOW)
        thick_line(screen, (a.x, a.y - cam), (b.x, b.y - cam), w, PADDLE)
        p = body.position
        aa_circle(screen, p.x, p.y - cam, 9, (60, 45, 20))
    # marbles
    for m in marbles:
        for k, (tx, ty) in enumerate(m["trail"]):
            s = m["trail_sprites"][k]
            screen.blit(s, s.get_rect(center=(tx, ty - cam)))
    for m in marbles:
        p = m["body"].position
        g = m["glow"]
        screen.blit(g, g.get_rect(center=(p.x, p.y - cam)))
    for m in marbles:
        p = m["body"].position
        s = m["sprite"]
        screen.blit(s, s.get_rect(center=(p.x, p.y - cam)))


def draw_hud(order, finished, t, winner_t):
    # header
    blit_center(screen, text("Pick a color.  DON'T switch.", 30, (255, 255, 255)), W // 2, 52)
    # standings panel
    screen.blit(PANEL, (16, 86))
    for rank, i in enumerate(order):
        m = marbles[i]
        y = 86 + 22 + rank * 38
        is_fin = i in finished
        num = text(str(rank + 1), 24, (255, 255, 255) if is_fin else (170, 178, 200))
        screen.blit(num, (34, y - num.get_height() // 2))
        d = m["dot"]
        screen.blit(d, d.get_rect(center=(76, y)))
        nm = text(m["name"], 22, m["col"] if is_fin else (225, 230, 245))
        screen.blit(nm, (96, y - nm.get_height() // 2))
        if is_fin:
            checker_small(screen, 206, y)
    # progress rail
    pygame.draw.line(screen, (60, 70, 100), (709, 150), (709, 1150), 3)
    for m in marbles:
        frac = min(1.0, max(0.0, (m["body"].position.y - 238) / (FINISH_Y - 238)))
        d = m["dot"]
        screen.blit(d, d.get_rect(center=(709, 150 + frac * 1000)))
    # winner pop
    if winner_t is not None and finished:
        m = marbles[finished[0]]
        age = t - winner_t
        scale = 1.0 + 0.35 * math.exp(-age * 7) * math.cos(age * 18)
        img = text(f"{m['name']} WINS!", 50, m["col"])
        img = pygame.transform.smoothscale_by(img, scale)
        blit_center(screen, img, 470, 150)


def checker_small(surf, x, y, sq=5):
    for r in range(3):
        for c in range(3):
            col = (240, 240, 240) if (r + c) % 2 == 0 else (20, 20, 24)
            pygame.draw.rect(surf, col, (x - 7 + c * sq, y - 7 + r * sq, sq, sq))


def draw_intro(t, show_title=True):
    if show_title:
        band = pygame.Surface((W, 250), pygame.SRCALPHA)
        band.fill((5, 7, 14, 170))
        screen.blit(band, (0, 420))
        blit_center(screen, text("Pick a color", 80, (255, 255, 255)), W // 2, 490)
        blit_center(screen, text("and DON'T switch", 56, (255, 211, 42)), W // 2, 580)
        for m in marbles:
            p = m["body"].position
            blit_center(screen, text(m["name"], 18, m["col"]), p.x, p.y - 34, shadow=True)
    for (t0, label) in [(1.0, "3"), (1.6, "2"), (2.2, "1"), (2.8, "GO!")]:
        dur = 0.6
        if t0 <= t < t0 + dur:
            age = t - t0
            scale = 1.6 - 0.6 * min(1, age / 0.15)
            img = text(label, 200, (255, 255, 255) if label != "GO!" else (46, 213, 115))
            img = pygame.transform.smoothscale_by(img, scale * 0.8)
            img.set_alpha(int(255 * (1 - max(0, age - 0.4) / 0.2)))
            blit_center(screen, img, W // 2, 820)


def draw_results(final_order, age):
    a = min(1.0, age / 0.4)
    DIM.set_alpha(int(255 * a))
    screen.blit(DIM, (0, 0))
    win = marbles[final_order[0]]
    scale = 1.0 + 0.25 * math.exp(-age * 6) * math.cos(age * 16)
    img = pygame.transform.smoothscale_by(text(f"{win['name']} WINS!", 80, win["col"]), scale)
    blit_center(screen, img, W // 2, 330)
    s = win["sprite"]
    big = pygame.transform.smoothscale_by(s, 3.0)
    screen.blit(win["glow"], win["glow"].get_rect(center=(W // 2, 500)))
    screen.blit(big, big.get_rect(center=(W // 2, 500)))
    for rank, i in enumerate(final_order):
        m = marbles[i]
        y = 640 + rank * 60
        if age < 0.3 + rank * 0.12:
            continue
        screen.blit(text(f"{rank + 1}.", 40, (230, 235, 250)), (200, y - 24))
        d = m["sprite"]
        screen.blit(d, d.get_rect(center=(285, y)))
        screen.blit(text(m["name"], 40, m["col"]), (320, y - 24))
    if age > 1.2:
        blit_center(screen, text("Did you pick right?", 52, (255, 255, 255)), W // 2, 1070)
        blit_center(screen, text("Comment your color", 34, (255, 211, 42)), W // 2, 1135)


# ---------------------------------------------------------------- audio events
events = []  # (time, kind, vol)

# ---------------------------------------------------------------- main loop
tmp_video = os.path.join(WORK, f"_video_{SEED}.mp4")
ff = subprocess.Popen(
    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
     "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
     "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", tmp_video],
    stdin=subprocess.PIPE)

gate_on = True
finished = []
winner_t = None
race_over_t = None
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
        space.remove(gate)
        gate_on = False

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
            m["trail"].append((b.position.x, b.position.y))
            m["trail"] = m["trail"][-8:]
            if idx not in finished and b.position.y > FINISH_Y:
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
            final_order = standings(finished)
            events.append((t, "end", 1.0))

    # camera
    if not gate_on:
        live = [m["body"].position.y for i, m in enumerate(marbles) if i not in finished]
        lead = max(live) if live else FINISH_Y
        target = lead - H * 0.42
        cam += (target - cam) * 0.10
        cam = max(0.0, min(cam, COURSE_H - H))

    draw_world(cam)
    order = standings(finished)
    if gate_on:
        draw_intro(t)
    elif race_over_t is None:
        draw_hud(order, finished, t, winner_t)
        if t < GO_T + 0.6:
            draw_intro(t, show_title=False)
    else:
        draw_results(final_order, t - race_over_t)

    ff.stdin.write(pygame.image.tobytes(screen, "RGB"))
    frame += 1
    if race_over_t is not None and t - race_over_t > 4.0:
        break

ff.stdin.close()
ff.wait()
duration = frame / FPS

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
tmp_wav = os.path.join(WORK, f"_audio_{SEED}.wav")
with wave.open(tmp_wav, "wb") as wf:
    wf.setnchannels(2)
    wf.setsampwidth(2)
    wf.setframerate(SR)
    wf.writeframes(stereo.tobytes())

subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp_video, "-i", tmp_wav,
                "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest",
                "-movflags", "+faststart", OUT], check=True)
os.remove(tmp_video)
os.remove(tmp_wav)

wt = f"{winner_t - GO_T:.1f}s" if winner_t else "none"
print(f"seed={SEED} duration={duration:.1f}s winner={marbles[final_order[0]]['name']} "
      f"order={[marbles[i]['name'] for i in final_order]} finished={len(finished)} "
      f"winner_after_go={wt}")
