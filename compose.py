"""Overlay the HUD on the rendered 3D frames and mux the race audio -> final MP4.

Usage: python compose.py SEED [frames_dir] [out.mp4] [--teaser] [--countries] [--songs]
Reads data/race_<seed>.json and data/race_<seed>.wav (from race_sim.py) and PNG frames that
build_and_render.py rendered from exactly that JSON at full size: by default the newest such
folder under frames/<seed>/, recognised by its manifest.json. The camera used to place trails
and labels comes from that manifest, so it always matches the render. Draws race2d.py's HUD
at 1080x1920 (every 2D size and position x1.5) plus what the 3D frames lack on a phone: a
halo around each marble, a short light trail behind it, and a gentle vignette. The MP4 is
written under a temporary name and takes its final name only once ffmpeg has finished.
--teaser: the first second shows the race's busiest second under
"WHO WINS?" instead of the start line, then cuts to the start line and the countdown as before.
Picture only: the sound, the race, the ending and the length are unchanged. Without the flag
the video opens on the start line.
--countries: the country race made with race_sim.py --countries, read from
data/race_<seed>_countries.json and .wav and written to renders/final_<seed>_countries.mp4.
The marbles keep their colours, a small flag rides above each one, the start line shows flags and
country names, the standings, winner screen and results show flags and country names, and the
on-screen lines say "country" instead of "color". Flags come from flags/<code>.png.
--songs: the song race made with race_sim.py --songs (5 marbles), read from data/race_<seed>_songs.json
and .wav and written to renders/final_<seed>_songs.mp4. Text only, no pictures: before the start the five
songs are listed above the start line (one line each: the title in big letters, then the artist in small,
top to bottom as their marbles stand left to right), the standings, winner screen and results show title and artist, any
title or artist too long for its place ends in "…", and the on-screen lines say "song" instead of "color".
A song race is kept under 9.5 MB (a 10 MB browser upload limit): if the usual encode is bigger than 9 MB,
the picture is encoded again in two passes at the bitrate that fills 9 MB, with the sound copied as it is.
"""
import glob
import hashlib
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
OPTIONS = [a for a in sys.argv[1:] if a.startswith("--")]
if any(a not in ("--teaser", "--countries", "--songs") for a in OPTIONS):
    sys.exit(f"unknown option in {OPTIONS}: the options are --teaser, --countries and --songs")
TEASER = "--teaser" in OPTIONS
COUNTRIES = "--countries" in OPTIONS
SONGS = "--songs" in OPTIONS
if COUNTRIES and SONGS:
    sys.exit("--countries and --songs can't be used together: a race is either countries or songs")
SEED = int(ARGS[0])
MODE = "_countries" if COUNTRIES else "_songs" if SONGS else ""
AGAIN = f"make3d.py {SEED}" + (" --countries" if COUNTRIES else " --songs" if SONGS else "")   # makes this race's files
NAME = f"race_{SEED}{MODE}"
OUT = ARGS[2] if len(ARGS) > 2 else os.path.join(ROOT, "renders", f"final_{SEED}{MODE}.mp4")
DATA = os.path.join(ROOT, "data")
SIZE_CAP = 9_500_000 if SONGS else None   # bytes: a song race must fit a 10 MB browser upload
SIZE_GOAL = 9_000_000                     # what a re-encode aims at, so the cap holds with room to spare

if not os.path.exists(os.path.join(DATA, NAME + ".json")):
    sys.exit(f"no data/{NAME}.json: run {AGAIN}")
with open(os.path.join(DATA, NAME + ".json"), "rb") as f:
    RACE_BYTES = f.read()
RACE = json.loads(RACE_BYTES)
RACE_SHA = hashlib.sha256(RACE_BYTES).hexdigest()
HAS_FLAGS = ["flag" in mm for mm in RACE["marbles"]]
HAS_ARTISTS = ["artist" in mm for mm in RACE["marbles"]]
if all(HAS_FLAGS) and not any(HAS_ARTISTS):
    KIND = "a country race"
elif all(HAS_ARTISTS) and not any(HAS_FLAGS):
    KIND = "a song race"
elif not any(HAS_FLAGS) and not any(HAS_ARTISTS):
    KIND = "a color race"
else:
    KIND = "no race this version makes"
WANT = "a country race" if COUNTRIES else "a song race" if SONGS else "a color race"
if KIND != WANT:   # a file from another mode or an older version
    sys.exit(f"data/{NAME}.json is {KIND}, not {WANT}: run {AGAIN}")
if COUNTRIES:
    missing = sorted({mm["flag"] for mm in RACE["marbles"]
                      if not os.path.exists(os.path.join(ROOT, "flags", mm["flag"] + ".png"))})
    if missing:
        sys.exit("flag images missing: " + ", ".join(f"flags/{c}.png" for c in missing))
    TITLE_HUD, TITLE_BIG, END_CARD = "Pick a country.  DON'T switch.", "Pick a country", "Comment your country"
elif SONGS:
    TITLE_HUD, TITLE_BIG, END_CARD = "Pick a song.  DON'T switch.", "Pick a song", "Comment your song"
else:
    TITLE_HUD, TITLE_BIG, END_CARD = "Pick a color.  DON'T switch.", "Pick a color", "Comment your color"


def frames_for_this_race():
    """Full-size frame folders rendered from this exact JSON, newest first."""
    found = []
    for path in glob.glob(os.path.join(ROOT, "frames", str(SEED), "*", "manifest.json")):
        with open(path, encoding="utf-8") as fh:
            m = json.load(fh)
        if m["json_sha256"] == RACE_SHA and m["scale"] == 100:
            found.append((os.path.getmtime(path), os.path.dirname(path)))
    return [d for _, d in sorted(found, reverse=True)]


if len(ARGS) > 1:
    FRAMES_DIR = ARGS[1]
else:
    candidates = frames_for_this_race()
    if not candidates:
        sys.exit(f"no full-size render of the current data/{NAME}.json under frames/{SEED}; run {AGAIN}")
    FRAMES_DIR = candidates[0]
if not os.path.exists(os.path.join(FRAMES_DIR, "manifest.json")):
    sys.exit(f"{FRAMES_DIR} has no manifest.json (rendered before manifests existed); render it again with make3d.py")
with open(os.path.join(FRAMES_DIR, "manifest.json"), encoding="utf-8") as f:
    MANIFEST = json.load(f)
if MANIFEST["json_sha256"] != RACE_SHA or MANIFEST["scale"] != 100:
    sys.exit(f"{FRAMES_DIR} was not rendered at full size from the current data/{NAME}.json")
if RACE["winner_t"] is None:
    sys.exit("no marble finished this race; there is nobody to crown")

CAM = MANIFEST["camera"]
W, H = CAM["width"], CAM["height"]
K = W / RACE["canvas"][0]            # this video's scale over the 720x1280 2D layout
FPS = RACE["fps"]
R = RACE["marble_radius"]
GO_T = RACE["go_t"]
START_Y = RACE["start_y"]
FINISH_Y = RACE["finish_y"]
FRAMES = RACE["frames"]
GATE_OPEN = RACE["gate_open_frame"]
RACE_OVER = RACE["race_over_frame"]
N_FINISHED = FRAMES[-1]["finished"]

S, CAM_DIST, VIEW_H = CAM["metres_per_px"], CAM["distance"], CAM["view_h_px"]
FOCAL_PX = H / (VIEW_H * S / CAM_DIST)
MARBLE_DEPTH = CAM_DIST + CAM["marble_y"]   # marble centres sit one radius in front of the board
MARBLE_PX = R * S * FOCAL_PX / MARBLE_DEPTH


def project(x, y, cam):
    """Screen position of a marble centre at simulation (x, y) while the camera follows cam."""
    s = S * FOCAL_PX / MARBLE_DEPTH
    return W / 2 + (x - RACE["canvas"][0] / 2) * s, H / 2 + (y - cam - VIEW_H / 2) * s


def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("none of these fonts exist: " + ", ".join(paths))


FONT_XB = first_existing("/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
                         r"C:\Windows\Fonts\seguibl.ttf")
FONT_B = first_existing("/usr/share/fonts/opentype/inter/Inter-Bold.otf",
                        r"C:\Windows\Fonts\segoeuib.ttf")

pygame.init()
screen = pygame.Surface((W, H))
_fonts = {}
_text_cache = {}


def k(v):
    return int(round(v * K))


def font(size, bold=True):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = pygame.font.Font(FONT_XB if bold else FONT_B, size)
    return _fonts[key]


def text(s, size, color, bold=True):
    """size is in 2D (720-wide) points; it is scaled up here."""
    key = (s, size, color, bold)
    if key not in _text_cache:
        _text_cache[key] = font(k(size), bold).render(s, True, color)
    return _text_cache[key]


def blit_center(surf, img, cx, cy, shadow=True):
    if shadow:
        sh = img.copy()
        sh.fill((0, 0, 0, 255), special_flags=pygame.BLEND_RGBA_MIN)
        alpha = img.get_alpha()
        sh.set_alpha(150 if alpha is None else 150 * alpha // 255)   # the shadow fades out with the text
        surf.blit(sh, sh.get_rect(center=(cx + k(3), cy + k(4))))
    surf.blit(img, img.get_rect(center=(cx, cy)))


def make_marble_sprite(col, r):
    S4 = 4
    size = (2 * r + 4) * S4
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size / 2
    yy, xx = np.mgrid[0:size, 0:size]
    nx = (xx - c + 0.5) / (r * S4)
    ny = (yy - c + 0.5) / (r * S4)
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
    return pygame.transform.smoothscale(surf, (size // S4, size // S4))


def make_light(col, radius, strength, hole=0.0):
    """Soft additive light: blitted with BLEND_ADD it brightens, it never darkens or covers.
    With a hole (in px) it is a halo that leaves the marble itself untouched, because in a
    finished 3D frame the glow cannot go behind the marble the way the 2D renderer draws it."""
    size = int(radius * 2) + 2
    c = size / 2
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    d = np.clip(r - hole, 0, None) / max(radius - hole, 1)
    fall = np.where(r < hole, 0.0, np.exp(-(d ** 2) * 3.0) * strength)
    rgb = (np.array(col, dtype=float)[None, None, :] * fall[..., None]).clip(0, 255).astype(np.uint8)
    surf = pygame.Surface((size, size))
    px = pygame.surfarray.pixels3d(surf)
    px[...] = np.transpose(rgb, (1, 0, 2))
    del px
    return surf


_flag_cache = {}


def flag_image(code, height):
    """flags/<code>.png scaled to a height in px, inside a thin dark frame so white edges stay visible."""
    key = (code, height)
    if key not in _flag_cache:
        raw = pygame.image.load(os.path.join(ROOT, "flags", f"{code}.png"))
        rgba = pygame.Surface(raw.get_size(), pygame.SRCALPHA)   # smoothscale needs 32-bit, a PNG may load as 8-bit
        rgba.blit(raw, (0, 0))
        w = max(1, round(raw.get_width() * height / raw.get_height()))
        img = pygame.transform.smoothscale(rgba, (w, height))
        framed = pygame.Surface((w + 2, height + 2), pygame.SRCALPHA)
        framed.fill((10, 12, 20, 220))
        framed.blit(img, (1, 1))
        _flag_cache[key] = framed
    return _flag_cache[key]


def fit(img, max_w):
    """Shrink a rendered line so it is at most max_w wide (long country names)."""
    return img if img.get_width() <= max_w else pygame.transform.smoothscale_by(img, max_w / img.get_width())


def clip(s, size, max_w, bold=True):
    """s as it fits in max_w px at this size (2D points): whole, or cut short and ended with "…".
    Song titles and artists are cut rather than shrunk, so they stay readable on a phone."""
    f = font(k(size), bold)
    if f.size(s)[0] <= max_w:
        return s
    for n in range(len(s) - 1, 0, -1):
        cut = s[:n].rstrip(" ,&(-") + "…"
        if f.size(cut)[0] <= max_w:
            return cut
    return "…"


def ink(f):
    """How far a font's letters reach above and below the baseline, in px: capitals, ascenders, brackets,
    quotes and !, then g, j, p, q, y, brackets and commas. Lines stacked by these never touch."""
    ms = [m for m in f.metrics("Hbdfhkl()!'\"&gjpqy,;") if m]
    return max(m[3] for m in ms), -min(m[2] for m in ms)


def stack(top, bottom, gap):
    """Baselines, relative to a row's centre, for a line in font top over a line in font bottom, with gap px
    between the lowest ink of the first and the highest ink of the second, the pair centred on the row."""
    tu, td = ink(top)
    bu, bd = ink(bottom)
    first = tu - (tu + td + gap + bu + bd) // 2
    return first, first + td + gap + bu


def blit_on_baseline(surf, img, f, x, baseline):
    """A line of text rendered with font f, its baseline at y = baseline (pygame puts it get_ascent() below the top)."""
    surf.blit(img, (x, baseline - f.get_ascent()))


MARBLES = []
for mm in RACE["marbles"]:
    col = tuple(mm["color"])
    m = {"name": mm["name"], "col": col, "flag": mm.get("flag"), "artist": mm.get("artist")}
    m["sprite"] = make_marble_sprite(col, k(R))
    m["dot"] = make_marble_sprite(col, k(8))
    m["glow"] = make_light(col, MARBLE_PX * 3.0, 0.45, hole=MARBLE_PX * 1.05)
    m["trail"] = [make_light(col, MARBLE_PX * (0.45 + 0.4 * i / 8), 0.12 + 0.38 * i / 8) for i in range(9)]
    MARBLES.append(m)

# gentle vignette, multiplied in before the HUD so the text stays crisp
yy, xx = np.mgrid[0:H, 0:W]
dist = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / math.sqrt(2)
shade = (255 * (1 - 0.38 * np.clip((dist - 0.45) / 0.55, 0, 1) ** 1.6)).astype(np.uint8)
VIGNETTE = pygame.Surface((W, H))
vpx = pygame.surfarray.pixels3d(VIGNETTE)
vpx[...] = np.repeat(shade.T[..., None], 3, axis=2)
del vpx

PANEL = pygame.Surface((k(216), k(6 * 38 + 20)), pygame.SRCALPHA)
if COUNTRIES:   # rank, dot, flag, name, checker: as wide as the longest name needs
    NAME_X = k(128)
    PANEL = pygame.Surface((NAME_X - k(16) + max(text(m["name"], 22, (255, 255, 255)).get_width() for m in MARBLES)
                            + k(36), k(6 * 38 + 20)), pygame.SRCALPHA)
    PANEL_RIGHT = k(16) + PANEL.get_width()
    # a name much longer than the pool's longest (SOUTH KOREA) would squeeze the winner line between
    # the panel and the progress line, or push a results row with DNF off screen: stop before rendering
    longest_row = k(304) + max(font(k(40)).size(m["name"])[0] for m in MARBLES) + k(14) + font(k(28)).size("DNF")[0]
    if k(695) - (PANEL_RIGHT + k(12)) < k(200) or longest_row > W - k(10):
        sys.exit("a country name is too long for this layout; shorten it in COUNTRY_POOL in race_sim.py")
if SONGS:   # every title and artist is cut to its place once, here
    ROW_H = 48                     # standings: rank, dot, then the title over the artist
    hud_w = k(236)
    for m in MARBLES:
        m["hud_title"] = clip(m["name"], 20, hud_w)
        m["hud_artist"] = clip(m["artist"], 16, hud_w, bold=False)
    text_w = max(max(text(m["hud_title"], 20, (255, 255, 255)).get_width(),
                     text(m["hud_artist"], 16, (255, 255, 255), bold=False).get_width()) for m in MARBLES)
    PANEL = pygame.Surface((k(80) + text_w + k(36), k(len(MARBLES) * ROW_H + 20)), pygame.SRCALPHA)
    PANEL_RIGHT = k(16) + PANEL.get_width()
    WIN_LEFT, WIN_RIGHT = PANEL_RIGHT + k(12), k(695)   # WINNER and the title, right of the standings
    WIN_PAD = k(10)                # the title stays this far inside the dark box behind the WINNER corner
    WIN_BOX = pygame.Surface((WIN_RIGHT - WIN_LEFT, k(96)), pygame.SRCALPHA)
    pygame.draw.rect(WIN_BOX, (0, 0, 0, 210), WIN_BOX.get_rect(), border_radius=k(16))
    # results: rank, marble, then the text column, which ends clear of the like / comment / share buttons
    # that YouTube Shorts lays over the right edge of the lower half
    RES_RANK_X, RES_MARBLE_X, RES_X, RES_RIGHT = k(40), k(104), k(140), W - k(116)
    dnf_w = font(k(24)).size("DNF")[0]
    # the title over the artist in the standings and in the results, a little air between the two lines
    HUD_T, HUD_A = stack(font(k(20)), font(k(16), False), k(4))
    RES_T, RES_A = stack(font(k(30)), font(k(18), False), k(5))
    # the list before the start: one line per song (dot, title, then the artist in small), centred, just above
    # the marbles at the gate. Two lines per song do not fit there; the artist keeps some room before the title
    # is cut, then takes what is left.
    LEG_TITLE, LEG_ARTIST = 22, 15
    leg_ft, leg_fa = font(k(LEG_TITLE)), font(k(LEG_ARTIST), False)
    LEG_SPACE = leg_fa.size("   ")[0]
    leg_max = W - k(32) - k(50) - k(18)            # the widest the text may be inside the box
    for m in MARBLES:
        m["win_title"] = clip(m["name"], 34, WIN_RIGHT - WIN_LEFT - 2 * WIN_PAD)
        m["res_title"] = clip(m["name"], 64, W - k(40))
        m["res_artist"] = clip(m["artist"], 30, W - k(40), bold=False)
        m["row_title"] = clip(m["name"], 30, RES_RIGHT - RES_X)
        m["row_title_dnf"] = clip(m["name"], 30, RES_RIGHT - RES_X - k(12) - dnf_w)
        m["row_artist"] = clip(m["artist"], 18, RES_RIGHT - RES_X, bold=False)
        keep = min(leg_fa.size(m["artist"])[0], k(130))
        m["leg_title"] = clip(m["name"], LEG_TITLE, leg_max - LEG_SPACE - keep)
        m["leg_artist"] = clip(m["artist"], LEG_ARTIST, leg_max - leg_ft.size(m["leg_title"])[0] - LEG_SPACE, bold=False)
        m["dot_big"] = make_marble_sprite(m["col"], k(11))
    leg_up, leg_down = ink(leg_ft)
    LEG_ROW, LEG_PAD = leg_up + leg_down + k(10), k(8)    # px
    leg_w = max(leg_ft.size(m["leg_title"])[0] + LEG_SPACE + leg_fa.size(m["leg_artist"])[0] for m in MARBLES)
    LEGEND = pygame.Surface((k(50) + leg_w + k(18), len(MARBLES) * LEG_ROW + 2 * LEG_PAD), pygame.SRCALPHA)
    pygame.draw.rect(LEGEND, (0, 0, 0, 210), LEGEND.get_rect(), border_radius=k(16))
    LEG_ORDER = sorted(range(len(MARBLES)), key=lambda i: FRAMES[0]["marbles"][i][0])   # left to right at the gate
    gate_top = min(project(x, y, FRAMES[0]["cam"])[1] for x, y, _ in FRAMES[0]["marbles"]) - MARBLE_PX
    LEG_X = (W - LEGEND.get_width()) // 2
    LEG_Y = int(gate_top) - k(10) - LEGEND.get_height()   # as low as it goes, away from the app's buttons at the top
    if LEG_Y < k(8) or WIN_RIGHT - WIN_LEFT < k(200):
        sys.exit("the song layout does not fit: the list at the start would cover the marbles at the gate, "
                 "or the standings leave no room for the winner")
pygame.draw.rect(PANEL, (0, 0, 0, 210 if SONGS else 150), PANEL.get_rect(), border_radius=k(16))   # songs: small text, darker

DIM = pygame.Surface((W, H), pygame.SRCALPHA)
DIM.fill((5, 7, 14, 238))


def checker_small(surf, x, y, sq=7):
    for r in range(3):
        for c in range(3):
            col = (240, 240, 240) if (r + c) % 2 == 0 else (20, 20, 24)
            pygame.draw.rect(surf, col, (x - k(7) + c * sq, y - k(7) + r * sq, sq, sq))


def draw_lights(f):
    """Trails and halos on the 3D frame. Trails start at the gate opening and skip points that sit
    on the marble itself, so a slow or resting marble is not washed out by its own trail."""
    cam = FRAMES[f]["cam"]
    last = min(f, RACE_OVER)
    for i, m in enumerate(MARBLES):
        now = project(FRAMES[f]["marbles"][i][0], FRAMES[f]["marbles"][i][1], cam)
        for kf in range(max(GATE_OPEN, last - 9), last):
            u, v = project(FRAMES[kf]["marbles"][i][0], FRAMES[kf]["marbles"][i][1], cam)
            if math.hypot(u - now[0], v - now[1]) < MARBLE_PX * 0.8:
                continue
            sp = m["trail"][8 - (last - 1 - kf)]   # the newest point is the biggest and brightest
            screen.blit(sp, sp.get_rect(center=(u, v)), special_flags=pygame.BLEND_ADD)
    for i, m in enumerate(MARBLES):
        x, y = FRAMES[f]["marbles"][i][0], FRAMES[f]["marbles"][i][1]
        u, v = project(x, y, cam)
        g = m["glow"]
        screen.blit(g, g.get_rect(center=(u, v)), special_flags=pygame.BLEND_ADD)


def draw_flags(f):
    """Country races: a small flag riding just above every marble."""
    cam = FRAMES[f]["cam"]
    for i, m in enumerate(MARBLES):
        u, v = project(FRAMES[f]["marbles"][i][0], FRAMES[f]["marbles"][i][1], cam)
        fl = flag_image(m["flag"], k(14))
        screen.blit(fl, fl.get_rect(center=(u, v - MARBLE_PX - k(12))))


def draw_hud(f, t):
    fr = FRAMES[f]
    order, n_fin = fr["order"], fr["finished"]
    blit_center(screen, text(TITLE_HUD, 30, (255, 255, 255)), W // 2, k(52))
    screen.blit(PANEL, (k(16), k(86)))
    for rank, i in enumerate(order):
        m = MARBLES[i]
        y = k(86 + 10 + ROW_H // 2 + rank * ROW_H) if SONGS else k(86 + 22 + rank * 38)
        is_fin = rank < n_fin
        num = text(str(rank + 1), 24, (255, 255, 255) if is_fin else (170, 178, 200))
        screen.blit(num, (k(34), y - num.get_height() // 2))
        d = m["dot"]
        screen.blit(d, d.get_rect(center=(k(76), y)))
        if SONGS:   # the title over the artist, both cut to the panel
            tl = text(m["hud_title"], 20, m["col"] if is_fin else (225, 230, 245))
            blit_on_baseline(screen, tl, font(k(20)), k(96), y + HUD_T)
            ar = text(m["hud_artist"], 16, (160, 168, 192), bold=False)
            blit_on_baseline(screen, ar, font(k(16), False), k(96), y + HUD_A)
            if is_fin:
                checker_small(screen, PANEL_RIGHT - k(18), y)
            continue
        nm = text(m["name"], 22, m["col"] if is_fin else (225, 230, 245))
        if COUNTRIES:
            fl = flag_image(m["flag"], k(16))
            screen.blit(fl, fl.get_rect(center=(k(108), y)))
            screen.blit(nm, (NAME_X, y - nm.get_height() // 2))
            if is_fin:
                checker_small(screen, PANEL_RIGHT - k(18), y)
            continue
        screen.blit(nm, (k(96), y - nm.get_height() // 2))
        if is_fin:
            checker_small(screen, k(206), y)
    pygame.draw.line(screen, (60, 70, 100), (k(709), k(150)), (k(709), k(1150)), 4)
    for i, m in enumerate(MARBLES):
        frac = min(1.0, max(0.0, (fr["marbles"][i][1] - START_Y) / (FINISH_Y - START_Y)))
        d = m["dot"]
        screen.blit(d, d.get_rect(center=(k(709), k(150) + frac * k(1000))))
    if n_fin:
        m = MARBLES[order[0]]
        age = t - RACE["winner_t"]
        scale = 1.0 + 0.35 * math.exp(-age * 7) * math.cos(age * 18)
        if SONGS:   # WINNER over the title, on a dark box between the standings and the progress line
            cx = (WIN_LEFT + WIN_RIGHT) // 2
            screen.blit(WIN_BOX, (WIN_LEFT, k(94)))
            blit_center(screen, text("WINNER", 22, (255, 211, 42)), cx, k(118))
            img = fit(pygame.transform.smoothscale_by(text(m["win_title"], 34, m["col"]), scale),
                      WIN_RIGHT - WIN_LEFT - 2 * WIN_PAD)
            blit_center(screen, img, cx, k(156))
            return
        if COUNTRIES:   # bounce first, then keep even the biggest bounce between the panel and the progress line
            left, right = PANEL_RIGHT + k(12), k(695)
            img = fit(pygame.transform.smoothscale_by(text(f"{m['name']} WINS!", 50, m["col"]), scale), right - left)
            blit_center(screen, img, (left + right) // 2, k(150))
            return
        img = pygame.transform.smoothscale_by(text(f"{m['name']} WINS!", 50, m["col"]), scale)
        blit_center(screen, img, k(470), k(150))


def draw_intro(f, t, show_title=True):
    if show_title:
        band = pygame.Surface((W, k(250)), pygame.SRCALPHA)
        band.fill((5, 7, 14, 170))
        screen.blit(band, (0, k(420)))
        blit_center(screen, text(TITLE_BIG, 80, (255, 255, 255)), W // 2, k(490))
        blit_center(screen, text("and DON'T switch", 56, (255, 211, 42)), W // 2, k(580))
        if COUNTRIES:   # flag over each marble, names above in two rows so neighbours' long names never touch
            by_x = sorted(range(len(MARBLES)), key=lambda i: FRAMES[f]["marbles"][i][0])
            for slot, i in enumerate(by_x):
                m = MARBLES[i]
                u, v = project(FRAMES[f]["marbles"][i][0], FRAMES[f]["marbles"][i][1], FRAMES[f]["cam"])
                fl = flag_image(m["flag"], k(20))
                fy = v - MARBLE_PX - k(18)
                screen.blit(fl, fl.get_rect(center=(u, fy)))
                blit_center(screen, text(m["name"], 18, m["col"]), u, fy - k(26) - (k(24) if slot % 2 else 0), shadow=True)
        elif SONGS:   # the songs listed above the start line, top to bottom as their marbles stand left to right
            screen.blit(LEGEND, (LEG_X, LEG_Y))
            for row, i in enumerate(LEG_ORDER):
                m = MARBLES[i]
                base = LEG_Y + LEG_PAD + row * LEG_ROW + (LEG_ROW + leg_up - leg_down) // 2   # ink centred in the row
                d = m["dot_big"]
                screen.blit(d, d.get_rect(center=(LEG_X + k(25), base - leg_ft.metrics("H")[0][3] // 2)))
                tl = text(m["leg_title"], LEG_TITLE, m["col"])
                blit_on_baseline(screen, tl, leg_ft, LEG_X + k(50), base)
                ar = text(m["leg_artist"], LEG_ARTIST, (200, 205, 222), bold=False)
                blit_on_baseline(screen, ar, leg_fa, LEG_X + k(50) + tl.get_width() + LEG_SPACE, base)
        else:
            for i, m in enumerate(MARBLES):
                u, v = project(FRAMES[f]["marbles"][i][0], FRAMES[f]["marbles"][i][1], FRAMES[f]["cam"])
                blit_center(screen, text(m["name"], 18, m["col"]), u, v - k(34), shadow=True)
    for (t0, label) in [(1.0, "3"), (1.6, "2"), (2.2, "1"), (2.8, "GO!")]:
        if t0 <= t < t0 + 0.6:
            age = t - t0
            scale = 1.6 - 0.6 * min(1, age / 0.15)
            img = text(label, 200, (255, 255, 255) if label != "GO!" else (46, 213, 115))
            img = pygame.transform.smoothscale_by(img, scale * 0.8)
            img.set_alpha(int(255 * (1 - max(0, age - 0.4) / 0.2)))
            blit_center(screen, img, W // 2, k(820))


def busiest_second():
    """First frame of the race's busiest second (most impact sounds), looked for in the first 60%
    of the way to the winner and only where the eventual winner is not leading at the middle of
    the second, so the teaser gives nothing away. Among those, seconds starting 1 s or more after
    the gate come first (before that the marbles still leave the gate in a row, which reads as the
    start, not a highlight), then seconds in which the winner never leads at all, then the most
    impacts, then the earliest. If the winner leads at every middle, the first 40%, same order."""
    hits = [round(e[0] * FPS) for e in RACE["events"] if e[1] == "click"]   # whole frames: s / FPS + 1 can round past frame s + FPS
    winner = RACE["final_order"][0]

    def until(share):
        return range(GATE_OPEN, int((GO_T + share * (RACE["winner_t"] - GO_T)) * FPS))

    def winner_never_leads(s):
        return all(FRAMES[f]["order"][0] != winner for f in range(s, s + FPS))

    starts = [s for s in until(0.6) if FRAMES[s + FPS // 2]["order"][0] != winner] or list(until(0.4)) or [GATE_OPEN]
    return max(starts, key=lambda s: (s >= GATE_OPEN + FPS, winner_never_leads(s), sum(s <= h < s + FPS for h in hits), -s))


TEASER_START = busiest_second() if TEASER else None
TEASER_BAND = pygame.Surface((W, k(150)), pygame.SRCALPHA)
TEASER_BAND.fill((5, 7, 14, 150))


def draw_teaser():
    """The hook over the busiest second: one question and no ranking, which would tell the order."""
    screen.blit(TEASER_BAND, (0, k(70)))
    blit_center(screen, text("WHO WINS?", 84, (255, 211, 42)), W // 2, k(145))


def draw_results(age):
    final_order = RACE["final_order"]
    DIM.set_alpha(int(255 * min(1.0, age / 0.4)))
    screen.blit(DIM, (0, 0))
    win = MARBLES[final_order[0]]
    scale = 1.0 + 0.25 * math.exp(-age * 6) * math.cos(age * 16)
    if SONGS:   # WINNER, then the title in big letters over the artist in small
        blit_center(screen, text("WINNER", 40, (255, 211, 42)), W // 2, k(178))
        img = fit(pygame.transform.smoothscale_by(text(win["res_title"], 64, win["col"]), scale), W - k(40))
        blit_center(screen, img, W // 2, k(252))
        blit_center(screen, text(win["res_artist"], 30, (205, 210, 225), bold=False), W // 2, k(322))
    else:
        if COUNTRIES:
            fl = flag_image(win["flag"], k(84))
            screen.blit(fl, fl.get_rect(center=(W // 2, k(215))))
            img = fit(pygame.transform.smoothscale_by(text(f"{win['name']} WINS!", 80, win["col"]), scale), W - k(60))
        else:
            img = pygame.transform.smoothscale_by(text(f"{win['name']} WINS!", 80, win["col"]), scale)
        blit_center(screen, img, W // 2, k(330))
    big = pygame.transform.smoothscale_by(win["sprite"], 3.0)
    glow = make_light(win["col"], big.get_width() * 0.9, 0.5)
    screen.blit(glow, glow.get_rect(center=(W // 2, k(500))), special_flags=pygame.BLEND_ADD)
    screen.blit(big, big.get_rect(center=(W // 2, k(500))))
    for rank, i in enumerate(final_order):
        m = MARBLES[i]
        y = k(640 + rank * 66) if SONGS else k(640 + rank * 60)
        if age < 0.3 + rank * 0.12:
            continue
        dnf = rank >= N_FINISHED
        if SONGS:   # rank, marble, then the title over the artist; DNF right after the title
            nr = text(f"{rank + 1}.", 36, (230, 235, 250))
            screen.blit(nr, (RES_RANK_X, y - nr.get_height() // 2))
            d = m["sprite"]
            screen.blit(d, d.get_rect(center=(RES_MARBLE_X, y)))
            tl = text(m["row_title_dnf"] if dnf else m["row_title"], 30, (120, 126, 145) if dnf else m["col"])
            blit_on_baseline(screen, tl, font(k(30)), RES_X, y + RES_T)
            ar = text(m["row_artist"], 18, (150, 156, 175), bold=False)
            blit_on_baseline(screen, ar, font(k(18), False), RES_X, y + RES_A)
            if dnf:   # on the title's baseline
                dn = text("DNF", 24, (120, 126, 145))
                blit_on_baseline(screen, dn, font(k(24)), RES_X + tl.get_width() + k(12), y + RES_T)
            continue
        if COUNTRIES:   # rank, marble, flag, name, then DNF right after the name, which can be long
            screen.blit(text(f"{rank + 1}.", 40, (230, 235, 250)), (k(130), y - k(24)))
            d = m["sprite"]
            screen.blit(d, d.get_rect(center=(k(212), y)))
            fl = flag_image(m["flag"], k(28))
            screen.blit(fl, fl.get_rect(center=(k(268), y)))
            nm = text(m["name"], 40, (120, 126, 145) if dnf else m["col"])
            screen.blit(nm, (k(304), y - k(24)))
            if dnf:
                screen.blit(text("DNF", 28, (120, 126, 145)), (k(304) + nm.get_width() + k(14), y - k(16)))
            continue
        screen.blit(text(f"{rank + 1}.", 40, (230, 235, 250)), (k(200), y - k(24)))
        d = m["sprite"]
        screen.blit(d, d.get_rect(center=(k(285), y)))
        screen.blit(text(m["name"], 40, (120, 126, 145) if dnf else m["col"]), (k(320), y - k(24)))
        if dnf:
            screen.blit(text("DNF", 28, (120, 126, 145)), (k(520), y - k(16)))
    if age > 1.2:
        blit_center(screen, text("Did you pick right?", 52, (255, 255, 255)), W // 2, k(1070))
        blit_center(screen, text(END_CARD, 34, (255, 211, 42)), W // 2, k(1135))


def shrink_to_goal(part):
    """Song races: encode the picture of the finished file again in two passes, at the bitrate that fills
    SIZE_GOAL together with the copied sound; 10% lower again if the result is still over SIZE_CAP."""
    seconds = len(FRAMES) / FPS
    big = os.path.splitext(OUT)[0] + ".big.mp4"
    log = os.path.splitext(OUT)[0] + ".2pass"
    os.replace(part, big)
    try:
        bps = SIZE_GOAL * 8 * 0.97 / seconds - 160_000   # 3% for the container, then what the sound takes
        for _ in range(3):
            common = ["ffmpeg", "-y", "-loglevel", "error", "-i", big, "-c:v", "libx264", "-preset", "slow",
                      "-b:v", str(int(bps)), "-pix_fmt", "yuv420p", "-passlogfile", log]
            subprocess.run(common + ["-pass", "1", "-an", "-f", "null", "-"], check=True)
            subprocess.run(common + ["-pass", "2", "-c:a", "copy", "-movflags", "+faststart", part], check=True)
            if os.path.getsize(part) <= SIZE_CAP:
                return
            bps *= 0.9
        os.remove(part)
        sys.exit(f"could not bring {OUT} under {SIZE_CAP:,} bytes")
    except subprocess.CalledProcessError as exc:
        if os.path.exists(part):
            os.remove(part)
        sys.exit(f"ffmpeg failed (exit {exc.returncode}) bringing {OUT} under {SIZE_CAP:,} bytes")
    finally:
        for p in [big] + glob.glob(glob.escape(log) + "*"):
            if os.path.exists(p):
                os.remove(p)


# ---------------------------------------------------------------- main loop
missing = [f + 1 for f in range(len(FRAMES)) if not os.path.exists(os.path.join(FRAMES_DIR, f"{f + 1:04d}.png"))]
if missing:
    sys.exit(f"{len(missing)} rendered frames missing in {FRAMES_DIR} (first: {missing[0]}); finish the render first")

os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
PART = os.path.splitext(OUT)[0] + ".part.mp4"
ff = subprocess.Popen(
    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
     "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", os.path.join(DATA, NAME + ".wav"),
     "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
     "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", PART],
    stdin=subprocess.PIPE)

try:
    for f in range(len(FRAMES)):
        t = f / FPS
        src = TEASER_START + f if TEASER and f < FPS else f   # the teaser borrows a later second's frames
        img = pygame.image.load(os.path.join(FRAMES_DIR, f"{src + 1:04d}.png"))
        if img.get_size() != (W, H):
            sys.exit(f"frame {src + 1} in {FRAMES_DIR} is {img.get_size()}, expected {(W, H)}")
        screen.blit(img, (0, 0))
        draw_lights(src)   # trails freeze when the race ends and fade under the results dimmer, as in 2D
        screen.blit(VIGNETTE, (0, 0), special_flags=pygame.BLEND_MULT)
        if src != f:
            draw_teaser()
        elif f < GATE_OPEN:
            draw_intro(f, t)
        elif f < RACE_OVER:
            if COUNTRIES:
                draw_flags(f)
            draw_hud(f, t)
            if t < GO_T + 0.6:
                draw_intro(f, t, show_title=False)
        else:
            draw_results(t - RACE["race_over_t"])
        ff.stdin.write(pygame.image.tobytes(screen, "RGB"))
    ff.stdin.close()
except BrokenPipeError:
    pass   # ffmpeg died early; its exit code below says so
except BaseException:
    # never leave a shortened but playable video behind: stop ffmpeg and drop its partial file
    ff.kill()
    ff.wait()
    if os.path.exists(PART):
        os.remove(PART)
    raise
if ff.wait():
    if os.path.exists(PART):
        os.remove(PART)
    sys.exit(f"ffmpeg failed (exit {ff.returncode}) writing {OUT}")
if SIZE_CAP and os.path.getsize(PART) > SIZE_GOAL:
    shrink_to_goal(PART)
os.replace(PART, OUT)
opening = f"busiest second, frames {TEASER_START + 1}-{TEASER_START + FPS}" if TEASER else "start line"
size = f", {os.path.getsize(OUT):,} bytes" if SIZE_CAP else ""
print(f"wrote {OUT} ({len(FRAMES)} frames, winner={MARBLES[RACE['final_order'][0]]['name']}, opening: {opening}{size})")
