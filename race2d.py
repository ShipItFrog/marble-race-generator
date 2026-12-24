"""Draw a race_sim.py race as the 2D vertical video (race.py's look, any track).

Usage: python race2d.py [seed] [out.mp4] [--classic]
Runs race_sim.py for the seed, draws every frame from data/race_<seed>.json and
muxes the race WAV. With --classic the frames match race.py pixel for pixel;
checks/render2d_matches_race.py proves that.
"""
import json
import math
import os
import subprocess
import sys

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import numpy as np
import pygame
import pygame.gfxdraw

ROOT = os.path.dirname(os.path.abspath(__file__))
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
if any(a.startswith("--") and a != "--classic" for a in sys.argv[1:]):   # e.g. --countries is 3D only
    sys.exit(f"unknown option in {sys.argv[1:]}: the only option is --classic "
             "(country and song races are 3D only, see make3d.py)")
CLASSIC = "--classic" in sys.argv[1:]
SEED = int(ARGS[0]) if ARGS else 7
NAME = f"race_{SEED}_classic" if CLASSIC else f"race_{SEED}"
OUT = ARGS[1] if len(ARGS) > 1 else os.path.join(ROOT, "renders", NAME + ".mp4")
DATA = os.path.join(ROOT, "data")

subprocess.run([sys.executable, os.path.join(ROOT, "race_sim.py"), str(SEED), DATA]
               + (["--classic"] if CLASSIC else []), check=True)
with open(os.path.join(DATA, NAME + ".json"), encoding="utf-8") as f:
    RACE = json.load(f)

W, H = RACE["canvas"]
FPS = RACE["fps"]
R = RACE["marble_radius"]
GO_T = RACE["go_t"]
START_Y = RACE["start_y"]
FINISH_Y = RACE["finish_y"]
FRAMES = RACE["frames"]
GATE_OPEN = RACE["gate_open_frame"]
RACE_OVER = RACE["race_over_frame"]
TRACK = RACE["track"]
SEGMENTS = [((ax, ay), (bx, by), w) for ax, ay, bx, by, w in TRACK["segments"]]
PEGS = [tuple(p) for p in TRACK["pegs"]]
BUMPERS = [tuple(p) for p in TRACK["bumpers"]]
PADDLES = [(cx, cy, w) for cx, cy, _, w in TRACK["paddles"]]
GATE_DRAW = (tuple(TRACK["gate"][0:2]), tuple(TRACK["gate"][2:4]), TRACK["gate"][4])
SECTION_LABELS = [tuple(s) for s in TRACK["section_labels"]]


def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("none of these fonts exist: " + ", ".join(paths))


FONT_XB = first_existing("/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
                         r"C:\Windows\Fonts\seguibl.ttf")
FONT_B = first_existing("/usr/share/fonts/opentype/inter/Inter-Bold.otf",
                        r"C:\Windows\Fonts\segoeuib.ttf")

LINE = (205, 214, 235)
LINE_SHADOW = (8, 10, 18)
PEG = (150, 165, 205)
PADDLE = (255, 200, 80)
GRID = (22, 28, 46)
LABEL = (44, 54, 84)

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


MARBLES = []
for mm in RACE["marbles"]:
    col = tuple(mm["color"])
    m = {"name": mm["name"], "col": col}
    m["sprite"] = make_marble_sprite(col, R)
    m["glow"] = make_glow(col, R)
    m["dot"] = make_marble_sprite(col, 8)
    m["trail_sprites"] = []
    for k in range(8):
        rr = max(2, int(R * (0.25 + 0.45 * k / 7)))
        s = make_marble_sprite(col, rr)
        s.set_alpha(int(25 + 70 * k / 7))
        m["trail_sprites"].append(s)
    MARBLES.append(m)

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


def draw_world(f, cam):
    fr = FRAMES[f]
    screen.blit(BG, (0, 0))
    off = -(cam % 120)
    y = off
    while y < H:
        pygame.draw.line(screen, GRID, (0, int(y)), (W, int(y)), 1)
        y += 120
    for (ly, label) in SECTION_LABELS:
        sy = ly - cam
        if f < GATE_OPEN and 400 < sy < 690:   # would sit under the intro's title band
            continue
        if -60 < sy < H + 60:
            blit_center(screen, text(label, 46, LABEL), W // 2, sy, shadow=False)
    # finish line
    fy = FINISH_Y - cam
    if -40 < fy < H + 40:
        checker(screen, fy)
        blit_center(screen, text("FINISH", 30, (240, 240, 240)), W // 2, fy - 40)
    # static segments
    for (a, b, w) in SEGMENTS:
        if max(a[1], b[1]) < cam - 20 or min(a[1], b[1]) > cam + H + 20:
            continue
        thick_line(screen, (a[0] + 3, a[1] - cam + 5), (b[0] + 3, b[1] - cam + 5), w, LINE_SHADOW)
        thick_line(screen, (a[0], a[1] - cam), (b[0], b[1] - cam), w, LINE)
    if f < GATE_OPEN:
        a, b, w = GATE_DRAW
        thick_line(screen, (a[0], a[1] - cam), (b[0], b[1] - cam), w, (255, 120, 120))
    for (x, y, r) in PEGS:
        sy = y - cam
        if -20 < sy < H + 20:
            aa_circle(screen, x + 2, sy + 3, r, LINE_SHADOW)
            aa_circle(screen, x, sy, r, PEG)
            aa_circle(screen, x - 2, sy - 2, r * 0.4, (205, 215, 240))
    for (x, y, r) in BUMPERS:
        sy = y - cam
        if -60 < sy < H + 60:
            aa_circle(screen, x + 3, sy + 5, r, LINE_SHADOW)
            aa_circle(screen, x, sy, r, (255, 90, 170))
            aa_circle(screen, x, sy, r - 7, (40, 30, 70))
            aa_circle(screen, x, sy, r - 16, (255, 90, 170))
    for (cx, cy, w), ends in zip(PADDLES, fr["paddle_ends"]):
        a, b = (ends[0], ends[1]), (ends[2], ends[3])
        if max(a[1], b[1]) < cam - 20 or min(a[1], b[1]) > cam + H + 20:
            continue
        thick_line(screen, (a[0] + 3, a[1] - cam + 5), (b[0] + 3, b[1] - cam + 5), w, LINE_SHADOW)
        thick_line(screen, (a[0], a[1] - cam), (b[0], b[1] - cam), w, PADDLE)
        aa_circle(screen, cx, cy - cam, 9, (60, 45, 20))
    # marbles: the trail only grows on frames where the physics stepped
    last = min(f, RACE_OVER)
    for i, m in enumerate(MARBLES):
        for k, kf in enumerate(range(max(0, last - 7), last + 1)):
            tx, ty = FRAMES[kf]["marbles"][i][0], FRAMES[kf]["marbles"][i][1]
            s = m["trail_sprites"][k]
            screen.blit(s, s.get_rect(center=(tx, ty - cam)))
    for i, m in enumerate(MARBLES):
        x, y = fr["marbles"][i][0], fr["marbles"][i][1]
        g = m["glow"]
        screen.blit(g, g.get_rect(center=(x, y - cam)))
    for i, m in enumerate(MARBLES):
        x, y = fr["marbles"][i][0], fr["marbles"][i][1]
        s = m["sprite"]
        screen.blit(s, s.get_rect(center=(x, y - cam)))


def checker_small(surf, x, y, sq=5):
    for r in range(3):
        for c in range(3):
            col = (240, 240, 240) if (r + c) % 2 == 0 else (20, 20, 24)
            pygame.draw.rect(surf, col, (x - 7 + c * sq, y - 7 + r * sq, sq, sq))


def draw_hud(f, t):
    fr = FRAMES[f]
    order, n_fin = fr["order"], fr["finished"]
    # header
    blit_center(screen, text("Pick a color.  DON'T switch.", 30, (255, 255, 255)), W // 2, 52)
    # standings panel
    screen.blit(PANEL, (16, 86))
    for rank, i in enumerate(order):
        m = MARBLES[i]
        y = 86 + 22 + rank * 38
        is_fin = rank < n_fin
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
    for i, m in enumerate(MARBLES):
        frac = min(1.0, max(0.0, (fr["marbles"][i][1] - START_Y) / (FINISH_Y - START_Y)))
        d = m["dot"]
        screen.blit(d, d.get_rect(center=(709, 150 + frac * 1000)))
    # winner pop
    if n_fin:
        m = MARBLES[order[0]]
        age = t - RACE["winner_t"]
        scale = 1.0 + 0.35 * math.exp(-age * 7) * math.cos(age * 18)
        img = text(f"{m['name']} WINS!", 50, m["col"])
        img = pygame.transform.smoothscale_by(img, scale)
        blit_center(screen, img, 470, 150)


def draw_intro(f, t, show_title=True):
    if show_title:
        band = pygame.Surface((W, 250), pygame.SRCALPHA)
        band.fill((5, 7, 14, 170))
        screen.blit(band, (0, 420))
        blit_center(screen, text("Pick a color", 80, (255, 255, 255)), W // 2, 490)
        blit_center(screen, text("and DON'T switch", 56, (255, 211, 42)), W // 2, 580)
        for i, m in enumerate(MARBLES):
            x, y = FRAMES[f]["marbles"][i][0], FRAMES[f]["marbles"][i][1]
            blit_center(screen, text(m["name"], 18, m["col"]), x, y - 34, shadow=True)
    for (t0, label) in [(1.0, "3"), (1.6, "2"), (2.2, "1"), (2.8, "GO!")]:
        dur = 0.6
        if t0 <= t < t0 + dur:
            age = t - t0
            scale = 1.6 - 0.6 * min(1, age / 0.15)
            img = text(label, 200, (255, 255, 255) if label != "GO!" else (46, 213, 115))
            img = pygame.transform.smoothscale_by(img, scale * 0.8)
            img.set_alpha(int(255 * (1 - max(0, age - 0.4) / 0.2)))
            blit_center(screen, img, W // 2, 820)


def draw_results(age):
    final_order = RACE["final_order"]
    a = min(1.0, age / 0.4)
    DIM.set_alpha(int(255 * a))
    screen.blit(DIM, (0, 0))
    win = MARBLES[final_order[0]]
    scale = 1.0 + 0.25 * math.exp(-age * 6) * math.cos(age * 16)
    img = pygame.transform.smoothscale_by(text(f"{win['name']} WINS!", 80, win["col"]), scale)
    blit_center(screen, img, W // 2, 330)
    s = win["sprite"]
    big = pygame.transform.smoothscale_by(s, 3.0)
    screen.blit(win["glow"], win["glow"].get_rect(center=(W // 2, 500)))
    screen.blit(big, big.get_rect(center=(W // 2, 500)))
    for rank, i in enumerate(final_order):
        m = MARBLES[i]
        y = 640 + rank * 60
        if age < 0.3 + rank * 0.12:
            continue
        # generated races may end with marbles still on the course; race.py never marked them
        dnf = RACE["mode"] != "classic" and rank >= FRAMES[-1]["finished"]
        screen.blit(text(f"{rank + 1}.", 40, (230, 235, 250)), (200, y - 24))
        d = m["sprite"]
        screen.blit(d, d.get_rect(center=(285, y)))
        screen.blit(text(m["name"], 40, (120, 126, 145) if dnf else m["col"]), (320, y - 24))
        if dnf:
            screen.blit(text("DNF", 28, (120, 126, 145)), (520, y - 16))
    if age > 1.2:
        blit_center(screen, text("Did you pick right?", 52, (255, 255, 255)), W // 2, 1070)
        blit_center(screen, text("Comment your color", 34, (255, 211, 42)), W // 2, 1135)


# ---------------------------------------------------------------- main loop
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
ff = subprocess.Popen(
    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
     "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", os.path.join(DATA, NAME + ".wav"),
     "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
     "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", OUT],
    stdin=subprocess.PIPE)

try:
    for f in range(len(FRAMES)):
        t = f / FPS
        cam = FRAMES[f]["cam"]
        draw_world(f, cam)
        if f < GATE_OPEN:
            draw_intro(f, t)
        elif f < RACE_OVER:
            draw_hud(f, t)
            if t < GO_T + 0.6:
                draw_intro(f, t, show_title=False)
        else:
            draw_results(t - RACE["race_over_t"])
        ff.stdin.write(pygame.image.tobytes(screen, "RGB"))
    ff.stdin.close()
except BrokenPipeError:
    pass   # ffmpeg died early; its exit code below says so
if ff.wait():
    sys.exit(f"ffmpeg failed (exit {ff.returncode}) writing {OUT}")
print(f"wrote {OUT} ({len(FRAMES)} frames, track={'+'.join(RACE['layout'])})")
