"""Draw the on-screen graphics over the rendered 3D frames and add the race sound -> final MP4.

Usage: python real3d/compose3d.py RACE_JSON FRAMES_DIR OUT.mp4
       python real3d/compose3d.py RACE_JSON FRAMES_DIR --stills 1,60,300 --png-dir DIR
RACE_JSON is a "real3d-2" race; the .wav with the same name must lie next to it. FRAMES_DIR holds
0001.png ..., a picture of each marble alone (marble_0.png ...) and a manifest.json that names exactly this
JSON at full size. The look is that of compose.py's color race. Everything drawn is a function of the frame
number alone, so --stills (1-based frame numbers) writes the same pictures the video gets.
Text stays out of the parts of the screen that YouTube Shorts covers: the top 120 px, the bottom
330 px, and the right 170 px where the buttons are. Only the thin progress line sits at the right edge,
above the buttons.
The MP4 is written under a temporary name and renamed when complete. If the first encode is bigger
than 9 MB, the picture is encoded again in two passes so that the file stays under 9.5 MB.
"""
import argparse
import glob
import hashlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
import wave

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import numpy as np   # noqa: E402
import pygame   # noqa: E402
import pygame.gfxdraw   # noqa: E402

W, H = 1080, 1920
K = 1.5                                    # text sizes are in the 720-wide points of compose.py
SAFE_TOP, SAFE_BOTTOM = 120, H - 330       # what the app leaves uncovered
BUTTONS = pygame.Rect(W - 170, 900, 170, 700)
SIZE_CAP, SIZE_GOAL = 9_500_000, 9_000_000   # bytes: a file must fit a 10 MB browser upload
SOUND_RATE = 320_000                       # bits/s
# at lower rates, and with noise substitution and intensity stereo, which are meant for low rates, ffmpeg's encoder made
# up loud ticks before some knocks: up to 4 dB above the loudest sound there is. Like this it adds 1.3 dB at the most
# (in 84 sounds; without mid/side stereo, too, it was 5.9 dB)
SOUND_CODEC = ["-c:a", "aac", "-b:a", str(SOUND_RATE), "-aac_pns", "0", "-aac_is", "0"]

WHITE, GOLD, GO_GREEN, INK = (255, 255, 255), (255, 211, 42), (46, 213, 115), (8, 10, 18)
TITLE_HUD, TITLE_1, TITLE_2 = "Pick a color.  DON'T switch.", "Pick a color", "and DON'T switch"
MID_LINE = "Still happy with your pick?"
COUNTDOWN = [(-1.8, "3"), (-1.2, "2"), (-0.6, "1"), (0.0, "GO!")]   # seconds from the start of the race

NAME_SIZE, NAME_SIZE_MIN = 30, 22          # names at the marbles before the start
TITLE_Y, TITLE_FOR = 162, 3.7              # the line above the standings, and how long after the start of the race it stays (s)
MID_Y, MID_SIZE = 154, 44                 # the line that comes there when the first marble has reached the funnel,
MID_AFTER, MID_FOR = 0.25, 2.4            # no sooner than this after it, and for how long (s)
PANEL_X, PANEL_Y, PANEL_W, ROW_H, N_ROWS_PAD = 24, 204, 324, 57, 30
LINE_X, LINE_TOP, LINE_BOTTOM = 1063, 230, 860
WIN_X, WIN_Y, WIN_W = 700, 300, 660
LEAVE = 0.35                               # seconds in which the race's graphics leave when the results come
GLIDE = 0.25                               # seconds a standings row takes to its new place
LEAD = 0.05                                # meters: less than that does not count as being ahead


def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("none of these fonts exist: " + ", ".join(paths))


FONT_XB = first_existing("/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf", r"C:\Windows\Fonts\seguibl.ttf")
_cache = {}


def k(v):
    return int(round(v * K))


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- text and sprites

def font(size):
    if ("font", size) not in _cache:
        _cache["font", size] = pygame.font.Font(FONT_XB, k(size))
    return _cache["font", size]


def text(s, size, color, outline=0):
    """A line of text; outline adds a dark edge that many px wide, for text over a busy picture."""
    key = ("text", s, size, color, outline)
    if key not in _cache:
        img = font(size).render(s, True, color)
        if outline:
            dark = font(size).render(s, True, INK)
            out = pygame.Surface((img.get_width() + 2 * outline, img.get_height() + 2 * outline), pygame.SRCALPHA)
            for a in range(16):
                dx, dy = outline * math.cos(a * math.pi / 8), outline * math.sin(a * math.pi / 8)
                out.blit(dark, (outline + round(dx), outline + round(dy)))
            out.blit(img, (outline, outline))
            img = out
        _cache[key] = img
    return _cache[key]


def ink_box(s, size):
    """Width and height of the visible part of a line of capitals or digits, in px."""
    rect = text(s, size, WHITE).get_bounding_rect()
    return rect.width, rect.height


def blit_center(surf, img, cx, cy, shadow=True):
    if shadow:
        sh = img.copy()
        sh.fill((0, 0, 0, 255), special_flags=pygame.BLEND_RGBA_MIN)
        alpha = img.get_alpha()
        sh.set_alpha(150 if alpha is None else 150 * alpha // 255)   # the shadow fades out with the text
        surf.blit(sh, sh.get_rect(center=(cx + k(3), cy + k(4))))
    surf.blit(img, img.get_rect(center=(cx, cy)))


def winner_plate(surf, cx, cy, level):
    """What the winner line stands on, so that it can be read over the picture; level 0..1 is how much of it shows."""
    plate = pygame.Surface((WIN_W + 16, 124), pygame.SRCALPHA)
    pygame.draw.rect(plate, (0, 0, 0, int(150 * level)), plate.get_rect(), border_radius=k(16))
    surf.blit(plate, plate.get_rect(center=(cx, cy)))


def fit(img, max_w):
    return img if img.get_width() <= max_w else pygame.transform.smoothscale_by(img, max_w / img.get_width())


def marble_sprite(col, r):
    key = ("marble", col, r)
    if key in _cache:
        return _cache[key]
    over = 4
    size = (2 * r + 4) * over
    yy, xx = np.mgrid[0:size, 0:size]
    nx, ny = (xx - size / 2 + 0.5) / (r * over), (yy - size / 2 + 0.5) / (r * over)
    d2 = nx * nx + ny * ny
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    light = np.array([-0.45, -0.55, 0.70]) / math.sqrt(0.45 ** 2 + 0.55 ** 2 + 0.70 ** 2)
    half = (light + [0, 0, 1]) / np.linalg.norm(light + [0, 0, 1])
    diff = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0, 1)
    spec = np.clip(nx * half[0] + ny * half[1] + nz * half[2], 0, 1) ** 60
    rim = np.clip((d2 - 0.75) / 0.25, 0, 1) * 0.25
    rgb = np.array(col, dtype=float) * ((0.30 + 0.80 * diff) * (1 - rim))[..., None] + 255 * 0.85 * spec[..., None]
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.surfarray.pixels3d(surf)[...] = np.transpose(np.clip(rgb, 0, 255).astype(np.uint8), (1, 0, 2))
    pygame.surfarray.pixels_alpha(surf)[...] = np.where(d2 <= 1, 255, 0).astype(np.uint8).T
    _cache[key] = pygame.transform.smoothscale(surf, (size // over, size // over))
    return _cache[key]


def light_sprite(col, radius, strength, hole=0.0):
    """Soft light for BLEND_ADD. With a hole (px) it is a halo that leaves the marble itself untouched."""
    radius, hole, strength = max(4, int(radius) // 2 * 2), int(hole) // 2 * 2, round(strength, 2)
    key = ("light", col, radius, hole, strength)
    if key not in _cache:
        yy, xx = np.mgrid[0:2 * radius + 2, 0:2 * radius + 2]
        r = np.hypot(xx - radius - 1, yy - radius - 1)
        d = np.clip(r - hole, 0, None) / max(radius - hole, 1)
        edge = r >= hole - 4 if hole else 1.0   # reaches a little under the disc that draw_lights cuts out
        fall = np.clip(np.exp(-3.0 * d ** 2) - math.exp(-3.0), 0, 1) * strength * edge   # reaches 0 at the radius
        rgb = (np.array(col, dtype=float) * fall[..., None]).clip(0, 255).astype(np.uint8)
        surf = pygame.Surface(r.shape)
        pygame.surfarray.pixels3d(surf)[...] = rgb
        _cache[key] = surf
    return _cache[key]


def rim_sprite(col, r, strength):
    """The inner side of a halo: fades from the marble's edge inwards. Without it the disc cut out of the lights
    would show as a dark circle on a rail that covers part of the marble."""
    r, strength = int(r) // 2 * 2, round(strength, 2)
    key = ("rim", col, r, strength)
    if key not in _cache:
        yy, xx = np.mgrid[0:2 * r + 2, 0:2 * r + 2]
        d = np.hypot(xx - r - 1, yy - r - 1) / max(r, 1)
        fall = np.where(d > 1, 0.0, np.exp(-3.0 * ((1 - d) / 0.45) ** 2)) * strength
        surf = pygame.Surface(d.shape)
        pygame.surfarray.pixels3d(surf)[...] = (np.array(col, dtype=float) * fall[..., None]).astype(np.uint8)
        _cache[key] = surf
    return _cache[key]


def crown_sprite(col, width):
    """A gold crown with a dark edge; its jewels have the leading marble's color."""
    width = max(16, int(width) // 2 * 2)
    if ("crown", col, width) in _cache:
        return _cache["crown", col, width]
    if ("crown", col) not in _cache:
        big = pygame.Surface((480, 400), pygame.SRCALPHA)
        shape = [(70, 350), (40, 130), (150, 225), (240, 70), (330, 225), (440, 130), (410, 350)]
        tips = [(40, 118, 26), (240, 56, 30), (440, 118, 26)]
        for grow, gold in ((26, INK), (0, GOLD)):
            if grow:
                pygame.draw.lines(big, gold, True, shape, 2 * grow)
                for p in shape:
                    pygame.draw.circle(big, gold, p, grow)
            pygame.draw.polygon(big, gold, shape)
            for x, y, r in tips:
                pygame.draw.circle(big, gold, (x, y + 10), min(r + grow, 40 if x != 240 else 56))
        pygame.draw.polygon(big, (255, 236, 140), [(150, 225), (240, 70), (240, 285), (62, 285), (48, 190)])
        pygame.draw.polygon(big, (224, 160, 20), [(63, 290), (417, 290), (410, 350), (70, 350)])
        for x in (140, 240, 340):
            pygame.draw.circle(big, INK, (x, 320), 25)
            pygame.draw.circle(big, col, (x, 320), 19)
        _cache["crown", col] = big
    big = _cache["crown", col]
    height = width * big.get_height() // big.get_width()
    _cache["crown", col, width] = pygame.transform.smoothscale(big, (width, height))
    return _cache["crown", col, width]


def soft_band(height, alpha):
    """A dark full-width band with soft upper and lower edges, behind the title."""
    key = ("band", height, alpha)
    if key not in _cache:
        band = pygame.Surface((W, height), pygame.SRCALPHA)
        for y in range(height):
            a = alpha * smooth(min(y, height - 1 - y) / 70)
            band.fill((5, 7, 14, int(a)), (0, y, W, 1))
        _cache[key] = band
    return _cache[key]


def checker(surf, cx, cy, sq=7):
    for r in range(3):
        for c in range(3):
            col = (240, 240, 240) if (r + c) % 2 == 0 else (20, 20, 24)
            pygame.draw.rect(surf, col, (cx - 10 + c * sq, cy - 10 + r * sq, sq, sq))


def make_vignette():
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)) / math.sqrt(2)
    shade = (255 * (1 - 0.38 * np.clip((dist - 0.45) / 0.55, 0, 1) ** 1.6)).astype(np.uint8)
    surf = pygame.Surface((W, H))
    pygame.surfarray.pixels3d(surf)[...] = np.repeat(shade.T[..., None], 3, axis=2)
    return surf


def project(point, cam, focal):
    """Screen position of a world point seen by cam, and the px one metre takes there; None behind the camera."""
    x, y, z = (point[i] - cam[i] for i in range(3))
    qw, qx, qy, qz = cam[3], -cam[4], -cam[5], -cam[6]
    tx, ty, tz = 2 * (qy * z - qz * y), 2 * (qz * x - qx * z), 2 * (qx * y - qy * x)
    cx = x + qw * tx + qy * tz - qz * ty
    cy = y + qw * ty + qz * tx - qx * tz
    cz = z + qw * tz + qx * ty - qy * tx
    if cz > -0.05:
        return None
    return W / 2 + focal * cx / -cz, H / 2 - focal * cy / -cz, focal / -cz


# ---------------------------------------------------------------- what every frame shows

def shown_orders(frames):
    """The order to show at each frame. It stays as it is until a marble is more than LEAD ahead of one shown before
    it (the race file counts smaller leads, which nobody can see); and the first place goes only to a marble that
    keeps it for 5 frames. Those that are in stay in the order in which they came in."""
    shown = []
    for fr in frames:
        order, s = fr["order"][:fr["finished"]], fr["s"]
        racing = [i for i in (shown[-1] if shown else fr["order"]) if i not in order]
        while racing:                       # next comes the first one that no other is LEAD ahead of
            best = max(s[i] for i in racing)
            order.append(next(i for i in racing if s[i] >= best - LEAD))
            racing.remove(order[-1])
        shown.append(order)
    for f in range(1, len(shown)):
        if not frames[f]["finished"] and shown[f][0] != shown[f - 1][0] and any(o[0] != shown[f][0] for o in shown[f + 1:f + 5]):
            shown[f] = shown[f - 1]
    return shown


def gliding_rows(shown, fps):
    """rows[f][i]: the row (0 = top, fractional while it glides) of marble i at frame f."""
    n, steps = len(shown[0]), GLIDE * fps
    target = [shown[0].index(i) for i in range(n)]
    origin, begun, rows = list(target), [-99] * n, []
    for f, order in enumerate(shown):
        now = []
        for i in range(n):
            place = order.index(i)
            if place != target[i]:
                origin[i], target[i], begun[i] = rows[-1][i], place, f - 1
            now.append(origin[i] + (target[i] - origin[i]) * smooth((f - begun[i]) / steps))
        rows.append(now)
    return rows


def fades(levels, steps):
    """Follow levels 0..1 that jump, but take `steps` frames for a change from 0 to 1. A fall starts early and ends
    in time: the light of a marble has to be gone when a rail hides it."""
    level, out = levels[0], []
    for f in range(len(levels)):
        goal = min(levels[f:f + steps])
        level += max(-1 / steps, min(1 / steps, goal - level))
        out.append(level)
    return out


def crown_path(frames, shown, first, calm):
    """path[f] = (x, y of the leading marble's top, marble radius, leader, opacity, how far it has come down: 0..1) of
    the crown, from frame `first` on.
    It does not travel from the old leader to the new one: it comes down on the new one within 0.1 s. It turns faint
    before its marble is hidden for a moment, or the marble next to it would seem to wear it. From frame `calm` on, when
    the winner is known, it goes for good once another marble comes to be where it is."""
    path = []
    for i, reign in itertools.groupby(range(len(frames)), key=lambda f: shown[f][0]):
        reign = list(reign)
        spots = [frames[f]["scr"][i] for f in reign]
        on = [0.0]
        for seen, run in itertools.groupby(spots, key=lambda c: c[3] > 0.4 and 30 < c[0] < W - 30 and 60 < c[1] < H - 20):
            run = len(list(run))            # a post hides a marble for a frame or two: that does not count
            on += [1.0 if seen or run < 3 else 0.35 if run < 10 else 0.0] * run
        gone = len(frames)
        for f, (u, v, r, _) in zip(reign, spots):
            others = [c for j, c in enumerate(frames[f]["scr"]) if j != i and c[3]]
            if f >= calm and any(math.hypot(c[0] - u, c[1] - v + 1.5 * r) < c[2] for c in others):
                gone = f
                break
        on[1:] = [level if first <= f < gone else 0.0 for f, level in zip(reign, on[1:])]
        shown_for = 0
        for (u, v, r, _), level in zip(spots, fades(on, 3)[1:]):
            shown_for += level > 0 or shown_for > 0
            path.append((u, v - r, r, i, level, min(1.0, shown_for / 3)))
    return path


def hits_circle(rect, c, margin):
    dx = max(rect.left - c[0], 0, c[0] - rect.right)
    dy = max(rect.top - c[1], 0, c[1] - rect.bottom)
    return math.hypot(dx, dy) < c[2] + margin


def side_by_side(wanted, widths, left, right):
    """Centers as close as possible to the wanted ones (sorted) for things of these widths that must not
    overlap and stay between left and right: neighbors that would overlap move apart evenly."""
    offs = [sum(widths[:i]) + widths[i] / 2 for i in range(len(widths))]
    groups = []                              # [mean of (wanted - offset), how many]
    for w, o in zip(wanted, offs):
        groups.append([w - o, 1])
        while len(groups) > 1 and groups[-2][0] >= groups[-1][0]:
            m, c = groups.pop()
            groups[-1] = [(groups[-1][0] * groups[-1][1] + m * c) / (groups[-1][1] + c), groups[-1][1] + c]
    starts = [m for m, c in groups for _ in range(c)]
    lo, hi = left, right - sum(widths)
    return [min(max(s, lo), hi) + o for s, o in zip(starts, offs)]


def name_row(views, names, top, gap):
    """The calm layout, for marbles that stand in a row: every name right above its own marble, in the
    largest size at which none has to move aside by more than half a marble's radius. None if even small names do
    not fit that way."""
    order = sorted(range(len(names)), key=lambda i: views[0][i][0])
    for size in range(NAME_SIZE, NAME_SIZE_MIN - 1, -1):
        boxes = [text(names[i], size, WHITE, 4).get_bounding_rect().size for i in order]
        spots = side_by_side([views[0][i][0] for i in order], [w + 12 for w, _ in boxes], 14, W - 14)
        dx = {i: x - views[0][i][0] for i, x in zip(order, spots)}
        if any(abs(dx[i]) > 0.5 * views[0][i][2] for i in order):
            continue
        rects = [[pygame.Rect(0, 0, w, h).move(round(v[i][0] + dx[i] - w / 2), round(v[i][1] - v[i][2] - gap - h))
                  for i, (w, h) in zip(order, boxes)] for v in views]
        if all(r.top >= top and r.left >= 4 and r.right <= W - 4 and r.collidelist(row[k + 1:]) < 0
               and not any(hits_circle(r, view[j], 1) for j in order)
               for view, row in zip(views, rects) for k, r in enumerate(row)):
            return size, [(dx[i], gap, -1) for i in range(len(names))]
    return None


def place_names(frames, names, top, gap=10):
    """Size of the names, and where each one stands during the intro, as (dx, distance from the marble's edge,
    -1 above / 1 below), chosen once for the whole intro: in a row if that works. Otherwise every name is
    as close to its marble as it can be without touching a marble or another name, below `top` and off the
    app's buttons."""
    views = [fr["scr"] for fr in frames[::6]] + [frames[-1]["scr"]]
    row = name_row([fr["scr"] for fr in frames[10::6]], names, top, gap)     # not while the marbles drop in
    size = row[0] if row else NAME_SIZE
    boxes = [text(n, size, WHITE, 4).get_bounding_rect().size for n in names]
    n = len(names)

    def rect_at(i, c, view):
        u, v, r = view[i][:3]
        w, h = boxes[i]
        return pygame.Rect(0, 0, w, h).move(round(u + c[0] - w / 2), round(v + c[2] * (r + c[1] + h / 2) - h / 2))

    if row:
        return size, row[1], rect_at
    options = []
    for i in range(n):
        found = []
        for side in (-1, 1):
            for far in range(gap, 330, 20):
                for dx in range(-140, 141, 20):
                    c = (dx, far, side)
                    cost = 1.5 * (far - gap) + 0.8 * abs(dx) + (0 if side < 0 else 12) + (25 if far > 30 else 0)
                    cost += 2.5 * max(0.0, abs(dx) - 0.7 * views[0][i][2])   # clearly at its own marble
                    rects = [rect_at(i, c, view) for view in views]
                    for view, rect in zip(views, rects):
                        if any(hits_circle(rect, view[j], 6) for j in range(n)):
                            cost += 5000
                        if rect.top < top or rect.bottom > SAFE_BOTTOM or rect.left < 14 or rect.right > W - 14:
                            cost += 3000
                        cost += 160 * rect.clip(BUTTONS).width / rect.width
                        if far > 30:   # its leader line must not run over another marble
                            u, v, r = view[i][:3]
                            for step in range(1, 9):
                                p = pygame.Rect(u + dx * step / 8, v + side * (r + (far - 4) * step / 8), 1, 1)
                                if any(j != i and hits_circle(p, view[j], 4) for j in range(n)):
                                    cost += 300
                    found.append((cost, c, rects))
        found.sort(key=lambda o: o[0])
        options.append(found[:160])
    at_least = [sum(o[0][0] for o in options[i:]) for i in range(n + 1)]
    best, tries = [float("inf"), [o[0][1] for o in options]], [0]

    def search(i, cost, taken):
        if i == n:
            best[0], best[1] = cost, [c for c, _ in taken]
            return
        for own, c, rects in options[i]:
            tries[0] += 1
            if cost + own + at_least[i + 1] >= best[0] or tries[0] > 400_000:
                return
            if all(not a.inflate(18, 10).colliderect(b) for _, other in taken for a, b in zip(rects, other)):
                search(i + 1, cost + own, taken + [(c, rects)])

    search(0, 0, [])
    return size, best[1], rect_at


class Overlay:
    """All graphics of one race; draw(surface, f) adds them to the picture of 0-based frame f."""

    def __init__(self, race, frames_dir):
        self.race, self.frames, self.fps = race, race["frames"], race["fps"]
        self.gate, self.over = race["gate_open_frame"], race["race_over_frame"]
        self.go_t, self.focal = race["go_t"], race["camera"]["focal_px"]
        self.names = [m["name"] for m in race["marbles"]]
        self.cols = [tuple(m["color"]) for m in race["marbles"]]
        # light added to a surface pales it, and orange turns yellow: the lights are purer than the marbles
        self.glows = [tuple(int(255 * (c / 255) ** 2) for c in col) for col in self.cols]
        self.n = len(self.names)
        self.shown = shown_orders(self.frames)
        # a marble that has not come in when the race is over goes to the place that the results give it, and does so
        # in time: the standings leave as they are at that moment
        if self.frames[self.over]["finished"] < self.n:
            for f in range(self.over - math.ceil(GLIDE * self.fps), len(self.frames)):
                done = self.shown[f][:self.frames[f]["finished"]]
                self.shown[f] = done + [i for i in race["final_order"] if i not in done]
        # how much of its light a marble gets: none when a rail hides half of its outline, because the disc cut out of
        # the light would show on the rail; a thin peg in front of it makes no difference. None either while the
        # gate slides up in front of the row, which the race file does not count as hidden
        lift = next(p["anim"]["frames"] for p in race["track"]["parts"] if "anim" in p)
        self.seen = [fades([0.0 if self.gate < f < self.gate + lift else min(1.0, max(0.0, (fr["scr"][i][3] - 0.5) / 0.25))
                            for f, fr in enumerate(self.frames)], 5) for i in range(self.n)]
        self.whole = [fades([max(0.0, (fr["scr"][i][3] - 0.6) / 0.4) for fr in self.frames], 5) for i in range(self.n)]
        self.along = self.dots_on_the_line()
        self.win_frame = next(f for f, fr in enumerate(self.frames) if fr["finished"])
        funnel = next(i for i, m in enumerate(race["track"]["modules"]) if m["type"] == "funnel")
        slow = next((f for f, fr in enumerate(self.frames) if fr["t"] < f / self.fps - 0.001), self.win_frame)
        # the short line comes as soon as no marble passes behind it while it is there, or else when the fewest do; it
        # does not reach into the slow motion
        soonest = next(f for f, fr in enumerate(self.frames) if funnel in fr["m"]) + round(MID_AFTER * self.fps)
        span, latest = round(MID_FOR * self.fps), slow - round(0.2 * self.fps)
        line = text(MID_LINE, MID_SIZE, GOLD, 5).get_bounding_rect()
        line.center = (W // 2, MID_Y)
        behind = [sum(m[3] > 0 and hits_circle(line, m, -0.2 * m[2]) for m in fr["scr"]) for fr in self.frames]
        start = min(range(soonest, max(soonest, latest - span) + 1), key=lambda f: (sum(behind[f:f + span]), f))
        self.mid_from, self.mid_until = start / self.fps, min(start + span, latest) / self.fps
        # they start side by side: no standings and no crown before somebody leads
        self.sorted_out = next(f for f, (fr, order) in enumerate(zip(self.frames, self.shown)) if fr["finished"] or all(
            fr["s"][order[0]] > fr["s"][i] + LEAD for i in order[1:]))
        self.crown = crown_path(self.frames, self.shown, self.sorted_out, self.win_frame + self.fps)
        self.rows = gliding_rows([self.shown[max(f, self.sorted_out)] for f in range(len(self.frames))], self.fps)
        self.faces = [pygame.image.load(marble_path(frames_dir, i)) for i in range(self.n)]
        # (a hair early: the times in the race file are rounded, and one just after a frame would show a frame late)
        self.row_at = [e[0] - race["race_over_t"] - 0.001 for e in race["events"] if e[1] == "row"]
        self.ask_at = next(e[0] - race["race_over_t"] - 0.001 for e in race["events"] if e[1] == "ask")
        self.vignette = make_vignette()
        self.panel = pygame.Surface((PANEL_W, self.n * ROW_H + N_ROWS_PAD), pygame.SRCALPHA)
        pygame.draw.rect(self.panel, (0, 0, 0, 150), self.panel.get_rect(), border_radius=k(16))
        # the standings let a marble that passes behind them shine through, not one that only touches the edge. They can
        # still be read then: it may take seconds, and that is when the places change most
        spot = self.panel.get_rect(topleft=(PANEL_X, PANEL_Y))
        self.panel_level = fades([0.65 if any(m[3] and hits_circle(spot, m, -0.5 * m[2]) for m in fr["scr"]) else 1.0
                                  for fr in self.frames], 8)
        self.panel_layer = pygame.Surface((PANEL_X + PANEL_W, PANEL_Y + self.panel.get_height()), pygame.SRCALPHA)
        self.dim = pygame.Surface((W, H), pygame.SRCALPHA)
        self.dim.fill((5, 7, 14, 238))
        self.light_layer = pygame.Surface((W, H))
        in_row = sorted(range(self.n), key=lambda i: self.frames[0]["scr"][i][0])
        self.slot = [in_row.index(i) for i in range(self.n)]   # left to right at the gate
        self.plan_intro()
        self.confetti = self.make_confetti()

    # ------------------------------------------------------------ layout of the intro

    def plan_intro(self):
        """Title above the marbles, names at them, countdown below them, for the whole intro."""
        intro = self.frames[:self.gate]
        top = min(s[1] - s[2] for fr in intro for s in fr["scr"])
        natural = 285   # px the two title lines and their air take at the usual size
        room = top - 60 - (SAFE_TOP + 5)
        self.title_scale = min(1.3, max(0.6, room / natural))
        height = natural * self.title_scale
        # not glued to the top edge when there is a lot of room, but clearly nearer to the marbles
        self.title_top = SAFE_TOP + 5 + max(0.0, room - height) * 0.55
        title_bottom = self.title_top + height
        self.name_size, self.name_at, self.name_rect = place_names(intro, self.names, title_bottom + 6)
        rects = [self.name_rect(i, self.name_at[i], fr["scr"]) for fr in intro[::6] for i in range(self.n)]
        low_name = max(r.bottom for r in rects)

        def below(frames):
            return max([low_name] + [s[1] + s[2] for fr in frames for s in fr["scr"]]) + 30

        go_end = self.gate + int(0.6 * self.fps)
        floor = below(self.frames[:go_end])
        if SAFE_BOTTOM - floor < 260:   # the marbles already roll through here while GO! fades
            floor = below(intro)
        room = max(120, SAFE_BOTTOM - floor)
        full = ink_box("3", 160)[1] * 1.6   # the digits start 1.6 times as big as they end
        self.count_scale = min(1.0, room / full)
        self.count_y = floor + min(room, full * self.count_scale + 60) / 2

    # ------------------------------------------------------------ parts of the picture

    def draw_lights(self, surf, f):
        """A halo around every marble that is in plain view, and a short light trail behind a fast one. The lights
        are collected on a layer of their own, where these marbles are cut out: none is tinted by its neighbor's
        light, and lights that overlap do not add up to white. A marble that is half hidden, or peeps out for a
        few frames only, has no light of its own and is not cut out."""
        fr, back = self.frames[f], 7            # the trail is the way of the last 7 frames of the race
        ago = {past: (fr["t"] - self.frames[past]["t"]) * self.fps for past in range(max(self.gate, f - 4 * back), f + 1)}
        near = [i for i in range(self.n) if self.seen[i][f] > 0 and self.on_screen(fr["scr"][i])]
        if not near:
            return
        layer, strengths = self.light_layer, {}
        layer.fill((0, 0, 0))
        for i in near:
            u, v, r, _ = fr["scr"][i]
            for past in ago:
                if past == f or ago[past] > back + 0.01 or not self.frames[past]["scr"][i][3]:
                    continue
                a, b = self.frames[past]["p"][i], self.frames[past + 1]["p"][i]
                for part in (0.0, 0.25, 0.5, 0.75):
                    spot = project([a[j] + (b[j] - a[j]) * part for j in range(3)], fr["cam"], self.focal)
                    if spot is None or math.hypot(spot[0] - u, spot[1] - v) < r * 0.9:
                        continue
                    young = 1 - (ago[past] + (ago[past + 1] - ago[past]) * part) / (back + 1)
                    size = spot[2] * self.race["marble_radius_m"] * (0.5 + 0.5 * young)
                    sp = light_sprite(self.glows[i], size, 0.42 * young * self.seen[i][f])
                    layer.blit(sp, sp.get_rect(center=(spot[0], spot[1])), special_flags=pygame.BLEND_MAX)
            lift = self.intro_beat(i, f)
            base = 0.42 - 0.17 * smooth((r - 30) / 50)   # a big marble needs less help to be seen
            reach, strength = 24 + 0.36 * r + 25 * lift, (base + 0.6 * lift) * self.seen[i][f]
            strengths[i] = strength
            halo = light_sprite(self.glows[i], r + reach, strength, hole=r)
            layer.blit(halo, halo.get_rect(center=(round(u), round(v))), special_flags=pygame.BLEND_MAX)
        for i in sorted(near, key=lambda i: fr["scr"][i][2]):   # the nearest marble last
            u, v, r, visible = fr["scr"][i]
            if visible:
                pygame.draw.circle(layer, (0, 0, 0), (round(u), round(v)), int(r) // 2 * 2)
                # the inner side is dimmer than the halo, but not where something hides a part of the marble (the
                # closed gate, a rail): there the disc would show
                rim = rim_sprite(self.glows[i], r, (1.0 if f < self.gate else 1 - 0.4 * self.whole[i][f]) * strengths[i])
                layer.blit(rim, rim.get_rect(center=(round(u), round(v))), special_flags=pygame.BLEND_MAX)
        surf.blit(layer, (0, 0), special_flags=pygame.BLEND_ADD)

    @staticmethod
    def on_screen(spot):
        u, v, r = spot[:3]
        return -2 * r < u < W + 2 * r and -2 * r < v < H + 2 * r

    def intro_beat(self, i, f):
        """0..1: twice in the two seconds before the start a light runs along the row, one marble after the other:
        which one is yours?"""
        beat = f / self.fps - 0.13 * self.slot[i]
        if beat < -0.13 or f >= self.fps * 1.9:
            return 0.0
        return max(0.0, 1 - abs(beat % 0.95 - 0.12) / 0.12)

    def draw_crown(self, surf, f, alpha):
        x, y, r, leader, level, down = self.crown[f]
        if level * alpha <= 0:
            return
        width = min(130, max(60, 1.35 * r)) * (1.6 - 0.6 * down)
        if f >= self.win_frame:   # the winner's crown lands with a bounce
            age = (f - self.win_frame) / self.fps
            width *= 1 + 0.5 * math.exp(-age * 5) * abs(math.cos(age * 12))
        img = crown_sprite(self.cols[leader], width)
        img.set_alpha(int(255 * level * alpha))
        bob = 3 * math.sin(f * 2 * math.pi / self.fps)
        surf.blit(img, img.get_rect(midbottom=(x, y - 5 + bob)))

    def draw_names(self, surf, f, alpha=1.0):
        """Every marble's name in its color; a short line joins them where the name could not stand close."""
        view = self.frames[f]["scr"]
        for i in range(self.n):
            u, v, r, _ = view[i]
            dx, far, side = self.name_at[i]
            rect = self.name_rect(i, self.name_at[i], view)
            if far > 30:
                a = (u + dx * 0.15, v + side * (r + 5))
                b = (rect.centerx, rect.bottom + 3 if side < 0 else rect.top - 3)
                line = pygame.Surface((W, H), pygame.SRCALPHA) if alpha < 1 else surf
                pygame.draw.line(line, INK, a, b, 9)
                pygame.draw.line(line, self.cols[i], a, b, 5)
                if alpha < 1:
                    line.set_alpha(int(255 * alpha))
                    surf.blit(line, (0, 0))
            img = text(self.names[i], self.name_size, self.cols[i], 4)
            img.set_alpha(int(255 * alpha))
            surf.blit(img, img.get_rect(center=rect.center))
            img.set_alpha(255)

    def draw_title(self, surf, alpha=1.0):
        z = self.title_scale
        layer = surf if alpha >= 1 else pygame.Surface((W, H), pygame.SRCALPHA)
        band = soft_band(int(285 * z + 90), 170)
        layer.blit(band, (0, self.title_top - 40))
        for s, size, col, y in ((TITLE_1, 80, WHITE, 82), (TITLE_2, 56, GOLD, 212)):
            blit_center(layer, fit(text(s, round(size * z), col), W - 60), W // 2, self.title_top + y * z)
        if layer is not surf:
            layer.set_alpha(int(255 * alpha))
            surf.blit(layer, (0, 0))

    def draw_countdown(self, surf, t):
        for start, label in COUNTDOWN:
            age = t - self.go_t - start
            if -1e-6 <= age < 0.6:              # 1.4 - 2.0 + 0.6 is a hair below 0
                scale = 1.6 - 0.6 * min(1, age / 0.15)
                img = text(label, 160, WHITE if label != "GO!" else GO_GREEN, 5)
                img = pygame.transform.smoothscale_by(img, scale * self.count_scale)
                img.set_alpha(int(255 * (1 - max(0, age - 0.4) / 0.2)))
                blit_center(surf, img, W // 2, self.count_y)

    def draw_standings(self, surf, f, slide):
        """The panel top left. Places stay, the marbles' rows glide; a row on its way up is drawn on top."""
        if self.panel_level[f] < 1:
            screen, surf = surf, self.panel_layer
            surf.fill((0, 0, 0, 0))
        x0 = PANEL_X - round(slide * (PANEL_X + PANEL_W + 20))
        surf.blit(self.panel, (x0, PANEL_Y))
        order, n_fin = self.shown[f], self.frames[f]["finished"]
        first_y = PANEL_Y + N_ROWS_PAD // 2 + ROW_H // 2
        for rank in range(self.n):
            num = text(str(rank + 1), 24, WHITE if rank < n_fin else (170, 178, 200))
            surf.blit(num, (x0 + 27, first_y + rank * ROW_H - num.get_height() // 2))
        for i in sorted(range(self.n), key=lambda i: order.index(i) - self.rows[f][i], reverse=True):
            y = first_y + round(self.rows[f][i] * ROW_H)
            away = self.rows[f][i] - order.index(i)
            fin = order.index(i) < n_fin
            if away > 0.02:   # moving up: a plate in its color covers the row it passes
                plate = pygame.Surface((PANEL_W - 62, ROW_H - 6), pygame.SRCALPHA)
                shade = tuple(int(14 + 0.42 * c) for c in self.cols[i])
                pygame.draw.rect(plate, shade + (int(255 * min(1, 4 * away)),), plate.get_rect(), border_radius=14)
                surf.blit(plate, (x0 + 54, y - ROW_H // 2 + 3))
            dot = marble_sprite(self.cols[i], 17)
            surf.blit(dot, dot.get_rect(center=(x0 + 88, y)))
            name = fit(text(self.names[i], 22, WHITE if away > 0.02 else self.cols[i]), 155)   # up to the flag
            if away < -0.02:
                name = name.copy()
                name.set_alpha(120)
            surf.blit(name, (x0 + 120, y - name.get_height() // 2))
            if fin:
                checker(surf, x0 + 291, y)
        if self.panel_level[f] < 1:
            surf.set_alpha(round(255 * self.panel_level[f]))
            screen.blit(surf, (0, 0))

    def dots_on_the_line(self):
        """[f][i] = how far along the progress line marble i's dot is, 0..1. Averaged over 11 frames: the way counts
        on by up to a meter at once where a marble drops from one part of the course to the next."""
        start, half = self.frames[0]["s"], 5
        way = [[min(1.0, max(0.0, (s - s0) / (self.race["s_finish"] - s0))) for s, s0 in zip(fr["s"], start)]
               for fr in self.frames]
        spans = [way[max(0, f - half):f + half + 1] for f in range(len(way))]
        return [[sum(row[i] for row in span) / len(span) for i in range(self.n)] for span in spans]

    def draw_progress(self, surf, f, slide):
        x = LINE_X + round(40 * slide)
        pygame.draw.line(surf, (60, 70, 100), (x, LINE_TOP), (x, LINE_BOTTOM), 4)
        checker(surf, x, LINE_BOTTOM + 14)
        for i in reversed(self.shown[f]):
            dot = marble_sprite(self.cols[i], 12)
            surf.blit(dot, dot.get_rect(center=(x, LINE_TOP + self.along[f][i] * (LINE_BOTTOM - LINE_TOP))))

    def make_confetti(self):
        """Pieces of the winner's burst: they leave the winning marble, or the winner line if it is off screen."""
        rnd = random.Random(self.race["seed"] * 7919 + 17)
        winner = self.race["final_order"][0]
        u, v, r, visible = self.frames[self.win_frame]["scr"][winner]
        if not (0 < u < W and 0 < v < H):
            u, v, r = WIN_X, WIN_Y, 60
        light = tuple(int(c + (255 - c) * 0.45) for c in self.cols[winner])
        paints = [self.cols[winner]] * 5 + [light] * 2 + [WHITE] * 4 + [GOLD]
        pieces = []
        for _ in range(115):
            angle, speed = rnd.gauss(-math.pi / 2, 0.7), rnd.uniform(900, 3300)
            pieces.append({"x": u + rnd.uniform(-0.5, 0.5) * r, "y": v - 0.6 * r, "vx": speed * math.cos(angle),
                           "vy": speed * math.sin(angle), "w": rnd.uniform(9, 15), "h": rnd.uniform(6, 9),
                           "turn": rnd.uniform(0, 6.3), "spin": rnd.uniform(-9, 9), "flip": rnd.uniform(5, 14),
                           "phase": rnd.uniform(0, 6.3), "col": rnd.choice(paints), "life": rnd.uniform(1.0, 1.5)})
        return pieces

    def draw_confetti(self, surf, f):
        age = (f - self.win_frame) / self.fps
        if not 0 <= age < 1.5:
            return
        keep_clear = [s for s in self.frames[f]["scr"] if s[3]]
        drag = 3.2
        gone = (1 - math.exp(-drag * age)) / drag
        for p in self.confetti:
            left = (p["life"] - age) / 0.3
            if left <= 0.4:   # shrunk to a speck
                continue
            x = p["x"] + p["vx"] * gone
            y = p["y"] + p["vy"] * gone + 420 * (age - gone)   # paper soon falls at a steady speed
            if any(math.hypot(x - s[0], y - s[1]) < s[2] + 14 for s in keep_clear):
                continue
            size = min(1.0, left)
            tilt = math.cos(p["phase"] + p["flip"] * age)
            a, w, h = p["turn"] + p["spin"] * age, p["w"] * size, p["h"] * size * max(0.15, abs(tilt))
            ca, sa = math.cos(a), math.sin(a)
            quad = [(int(x + dx * w * ca - dy * h * sa), int(y + dx * w * sa + dy * h * ca))
                    for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            col = tuple(int(c * (0.72 + 0.28 * abs(tilt))) for c in p["col"])
            pygame.gfxdraw.filled_polygon(surf, quad, col)
            pygame.gfxdraw.aapolygon(surf, quad, col)

    def draw_winner_line(self, surf, t):
        age = t - self.race["winner_t"]
        winner = self.race["final_order"][0]
        scale = 1.0 + 0.35 * math.exp(-age * 7) * math.cos(age * 18)
        img = fit(text(f"{self.names[winner]} WINS!", 56, self.cols[winner], 5), WIN_W / 1.12)
        winner_plate(surf, WIN_X, WIN_Y, smooth(age / 0.15))
        blit_center(surf, fit(pygame.transform.smoothscale_by(img, scale), WIN_W), WIN_X, WIN_Y)

    def draw_race(self, surf, f, t, gone):
        """The graphics of the race itself; gone (0..1) takes them off when the results come."""
        slide = max(gone, 1 - smooth((f - self.sorted_out) / 8))   # they come in from the sides
        self.draw_confetti(surf, f)
        self.draw_crown(surf, f, 1 - gone)
        if f < self.gate + 8:
            fade = 1 - (f - self.gate + 1) / 9
            self.draw_title(surf, fade)
            self.draw_names(surf, f, fade)
        elif t < self.go_t + TITLE_FOR:
            line = text(TITLE_HUD, 30, WHITE, 3).copy()
            line.set_alpha(round(255 * min(1.0, 2 * (self.go_t + TITLE_FOR - t))))
            blit_center(surf, line, W // 2, TITLE_Y)
        elif self.mid_from <= t < self.mid_until:
            age, left = t - self.mid_from, self.mid_until - t
            pop = 1 + 0.25 * math.exp(-age * 8) * math.cos(age * 18)
            line = pygame.transform.smoothscale_by(text(MID_LINE, MID_SIZE, GOLD, 5), pop)
            line.set_alpha(round(255 * min(1.0, age / 0.1, left / 0.3)))
            blit_center(surf, line, W // 2, MID_Y)
        self.draw_standings(surf, f, slide)
        self.draw_progress(surf, f, slide)
        if self.win_frame <= f < self.over:
            self.draw_winner_line(surf, t)
        self.draw_countdown(surf, t)

    def draw_results(self, surf, age):
        """Winner, all places and the question for the comments, all above what the app covers. The winner's name
        is the one that came up at the finish: it grows and moves in from the right at the pace at which draw()
        takes the standings away to the left, so that the two never meet."""
        final, finished = self.race["final_order"], self.frames[-1]["finished"]
        self.dim.set_alpha(int(255 * min(1.0, age / 0.4)))
        surf.blit(self.dim, (0, 0))
        win = self.cols[final[0]]
        come, rest = smooth(age / LEAVE), max(0.0, age - LEAVE)
        x, y = round(WIN_X + (W / 2 - WIN_X) * come), round(WIN_Y + (235 - WIN_Y) * come)
        winner_plate(surf, x, y, 1 - come)                    # it is needed until the picture is dark
        img = text(f"{self.names[final[0]]} WINS!", 80, win, 7)
        small = min(0.7, WIN_W / 1.12 / img.get_width())      # as large as draw_winner_line() left it
        scale = (small + (1 - small) * come) * (1 + 0.1 * math.exp(-rest * 6) * math.sin(rest * 16))
        img = pygame.transform.smoothscale_by(img, scale)
        blit_center(surf, fit(img, W - 60), x, y)
        pop = smooth(age / 0.25)
        if pop > 0.1:
            glow = light_sprite(win, 230, 0.5 * pop)
            surf.blit(glow, glow.get_rect(center=(W // 2, 470)), special_flags=pygame.BLEND_ADD)
            ball = pygame.transform.smoothscale(self.faces[final[0]], [round(180 * pop)] * 2)
            surf.blit(ball, ball.get_rect(center=(W // 2, 480)))
            crown = crown_sprite(win, 120 * pop)
            crown.set_alpha(255)
            surf.blit(crown, crown.get_rect(midbottom=(W // 2, 492 - round(90 * pop))))
        for rank, i in enumerate(final):
            if age < self.row_at[rank]:
                continue
            y = 660 + rank * 88
            dnf = rank >= finished
            grey = (120, 126, 145)
            num = text(f"{rank + 1}.", 40, (230, 235, 250))
            surf.blit(num, (300, y - num.get_height() // 2))
            ball = pygame.transform.smoothscale(self.faces[i], (60, 60))
            surf.blit(ball, ball.get_rect(center=(426, y)))
            name = fit(text(self.names[i], 40, grey if dnf else self.cols[i]), W - 510 - (110 if dnf else 0))
            surf.blit(name, (480, y - name.get_height() // 2))
            if dnf:
                tag = text("DNF", 28, grey)
                surf.blit(tag, (500 + name.get_width(), y - tag.get_height() // 2 + 5))
        if age > self.ask_at:
            blit_center(surf, fit(text("Did you pick right?", 52, WHITE), 730), W // 2, 1250)
            blit_center(surf, text("Comment your color", 40, GOLD), W // 2, 1350)

    def draw(self, surf, f):
        t = f / self.fps
        self.draw_lights(surf, f)
        surf.blit(self.vignette, (0, 0), special_flags=pygame.BLEND_MULT)   # before the text, which stays crisp
        if f < self.gate:
            self.draw_title(surf)
            self.draw_names(surf, f)
            self.draw_countdown(surf, t)
        else:
            age = t - self.race["race_over_t"]
            self.draw_race(surf, min(f, self.over), min(t, self.race["race_over_t"]), smooth(age / LEAVE))
            if f >= self.over:
                self.draw_results(surf, max(0.0, age))


# ---------------------------------------------------------------- files

def load_race(path, frames_dir):
    """The race, after checking that the pictures in frames_dir are complete and were made from it."""
    with open(path, "rb") as fh:
        raw = fh.read()
    race = json.loads(raw)
    if race["version"] != "real3d-2":
        sys.exit(f"{path} is from another version of sim3d.py ({race['version']}); simulate and render it again")
    if race["winner_t"] is None or not race["frames"][-1]["finished"]:
        sys.exit("no marble finished this race; there is nobody to crown")
    if (race["camera"]["width"], race["camera"]["height"]) != (W, H):
        sys.exit(f"this race was filmed at another picture size than {W}x{H}")
    manifest = os.path.join(frames_dir, "manifest.json")
    if not os.path.exists(manifest):
        sys.exit(f"{frames_dir} has no manifest.json; render it again")
    with open(manifest, encoding="utf-8") as fh:
        made = json.load(fh)
    if made["json_sha256"] != hashlib.sha256(raw).hexdigest() or made["scale"] != 100:
        sys.exit(f"{frames_dir} was not rendered at full size from the current {path}")
    wanted = [frame_path(frames_dir, f) for f in range(len(race["frames"]))]
    wanted += [marble_path(frames_dir, i) for i in range(len(race["marbles"]))]
    missing = [os.path.basename(p) for p in wanted if not os.path.exists(p)]
    if missing:
        sys.exit(f"{len(missing)} pictures missing in {frames_dir} (first: {missing[0]}); finish the render first")
    return race


def frame_path(frames_dir, f):
    return os.path.join(frames_dir, f"{f + 1:04d}.png")


def marble_path(frames_dir, i):
    return os.path.join(frames_dir, f"marble_{i}.png")


def paint(overlay, frames_dir, f):
    picture = pygame.image.load(frame_path(frames_dir, f))
    if picture.get_size() != (W, H):
        sys.exit(f"frame {f + 1} in {frames_dir} is {picture.get_size()}, expected {(W, H)}")
    screen = pygame.Surface((W, H))
    screen.blit(picture, (0, 0))
    overlay.draw(screen, f)
    return screen


def remove_files(paths):
    for p in paths:
        if os.path.exists(p):
            os.remove(p)


def shrink_to_goal(part, out, seconds):
    """Encode the picture of the finished file again in two passes, at the bitrate that fills SIZE_GOAL
    together with the copied sound; 10% lower again if the result is still over SIZE_CAP."""
    big, log = os.path.splitext(out)[0] + ".big.mp4", os.path.splitext(out)[0] + ".2pass"
    os.replace(part, big)
    try:
        bps = SIZE_GOAL * 8 * 0.97 / seconds - SOUND_RATE   # 3% for the container, then what the sound takes
        for _ in range(3):
            common = ["ffmpeg", "-y", "-loglevel", "error", "-i", big, "-c:v", "libx264", "-preset", "slow",
                      "-b:v", str(int(bps)), "-pix_fmt", "yuv420p", "-passlogfile", log]
            subprocess.run(common + ["-pass", "1", "-an", "-f", "null", "-"], check=True)
            subprocess.run(common + ["-pass", "2", "-c:a", "copy", "-movflags", "+faststart", part], check=True)
            if os.path.getsize(part) <= SIZE_CAP:
                return
            bps *= 0.9
        remove_files([part])
        sys.exit(f"could not bring {out} under {SIZE_CAP:,} bytes")
    except subprocess.CalledProcessError as exc:
        remove_files([part])
        sys.exit(f"ffmpeg failed (exit {exc.returncode}) bringing {out} under {SIZE_CAP:,} bytes")
    finally:
        remove_files([big] + glob.glob(glob.escape(log) + "*"))


def write_video(race, overlay, frames_dir, wav, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    part = os.path.splitext(out)[0] + ".part.mp4"
    n, fps = len(race["frames"]), race["fps"]
    # players take HD video for BT.709; left alone, ffmpeg converts with BT.601 and labels nothing: dull greens
    color = "scale=out_color_matrix=bt709:out_range=tv,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709"
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-i", wav, "-vf", color, "-af", "apad", "-t", f"{n / fps:.6f}",
         "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
         *SOUND_CODEC, "-movflags", "+faststart", part], stdin=subprocess.PIPE)
    try:
        for f in range(n):
            ff.stdin.write(pygame.image.tobytes(paint(overlay, frames_dir, f), "RGB"))
        ff.stdin.close()
    except BrokenPipeError:
        pass   # ffmpeg died early; its exit code below says so
    except BaseException:
        # never leave a shortened but playable video behind: stop ffmpeg and drop its partial file
        ff.kill()
        ff.wait()
        remove_files([part])
        raise
    if ff.wait():
        remove_files([part])
        sys.exit(f"ffmpeg failed (exit {ff.returncode}) writing {out}")
    first_size = os.path.getsize(part)
    if first_size > SIZE_GOAL:
        shrink_to_goal(part, out, n / fps)
    os.replace(part, out)
    print(f"wrote {out} ({n} frames, winner={overlay.names[race['final_order'][0]]}, "
          f"{os.path.getsize(out):,} bytes, first encode {first_size:,})")


def main():
    sys.stdout.reconfigure(errors="backslashreplace")   # a redirected console may not be able to encode the path
    ap = argparse.ArgumentParser(description="Draw the graphics over the 3D frames and write the final video.")
    ap.add_argument("race_json")
    ap.add_argument("frames_dir")
    ap.add_argument("out", nargs="?", help="the MP4 to write")
    ap.add_argument("--stills", help="1-based frame numbers such as 1,60,300: write these as PNG, no video")
    ap.add_argument("--png-dir", help="folder for --stills")
    args = ap.parse_args()
    if bool(args.stills) != bool(args.png_dir) or bool(args.stills) == bool(args.out):
        ap.error("give either OUT.mp4, or --stills together with --png-dir")
    pygame.init()
    race = load_race(args.race_json, args.frames_dir)
    if args.stills:
        numbers = [int(s) for s in args.stills.split(",")]
        if not all(1 <= n <= len(race["frames"]) for n in numbers):
            sys.exit(f"--stills: the frames of this race are 1 to {len(race['frames'])}")
        overlay = Overlay(race, args.frames_dir)
        os.makedirs(args.png_dir, exist_ok=True)
        for n in numbers:
            path = os.path.join(args.png_dir, f"still_{n:04d}.png")
            pygame.image.save(paint(overlay, args.frames_dir, n - 1), path)
            print("wrote", path)
        return
    wav = os.path.splitext(args.race_json)[0] + ".wav"
    if not os.path.exists(wav):
        sys.exit(f"no sound file {wav}")
    with wave.open(wav) as sound:
        if sound.getnframes() != round(len(race["frames"]) / race["fps"] * sound.getframerate()):
            sys.exit(f"{wav} is not as long as this race: it is from another one; run audio3d.py again")
    write_video(race, Overlay(race, args.frames_dir), args.frames_dir, wav, args.out)


if __name__ == "__main__":
    main()
