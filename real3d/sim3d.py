"""Real-3D race: build the seeded course in Blender, race six marbles down it with rigid bodies, and write
the race as JSON - every frame's marble poses, progress, ranking, the camera and where each marble is on
screen (and whether something hides it), plus the sound events and a health report. The winner crosses the line in slow
motion. All times and frames in the JSON are those of the video, except in the health report; "t" in a frame is the time
in the race.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P real3d/sim3d.py -- SEED [ATTEMPT] [--out PATH]
Exit code 0: a healthy race. 3: it failed a health check; the JSON is still written, with the reasons
under "health" in "problems", so a test can look at it. The JSON holds no timings, so two runs of the same seed can be
compared byte for byte.
"""
import bisect
import json
import math
import os
import statistics
import sys
import time

import bpy
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scene3d   # noqa: E402
import track3d as T   # noqa: E402

ROOT = os.path.dirname(HERE)
FPS = T.FPS
GO = T.GO_FRAME
GO_T = GO / FPS
MAX_FRAMES = 1500
W, H = 1080, 1920
ANGLE_Y = math.radians(50.0)            # vertical field of view; the frame is 0.52 m wide per metre of distance
F_PX = (H / 2) / math.tan(ANGLE_Y / 2)
ROW_NOTES = [1.0, 0.8409, 0.7492, 0.63, 0.5612, 0.5]     # pentatonic, downwards
AFTER_WINNER = 7.0                      # the race ends this long after the winner, or when all six are in
RESULTS = 3.2                           # seconds of results after the race
SUB = 5                                 # steps recorded per frame of the race: slow motion shows what lies between two frames
SLOW = 0.4                              # the pace of the slow motion: it moves on by two steps per frame
SLOW_FROM, SLOW_TO = 0.8, 0.15          # s of the race: slow from this long before the winner crosses the line to this long after
SLOW_RAMP = 0.2                         # s of the race in which the pace changes, before and after that
TOP = 190                               # px: the app's buttons are above this. The camera moves back to keep the marbles
                                        # lower, though not beyond 1.55 times its distance: the last ones may get higher
G = Vector((0.0, 0.0, -9.81))
SHAPES = {"box": "BOX", "cyl": "CYLINDER", "ring": "MESH", "vortex": "MESH", "sweep": "MESH", "plate": "CONVEX_HULL"}


def parse():
    argv = sys.argv[sys.argv.index("--") + 1:]
    out = None
    if "--out" in argv:
        i = argv.index("--out")
        out = argv[i + 1]
        del argv[i:i + 2]
    seed = int(argv[0])
    attempt = int(argv[1]) if len(argv) > 1 else 0
    return seed, attempt, out or os.path.join(ROOT, "data", f"real3d_{seed}.json")


def rigid(ob, kind, shape, friction, bounce, kinematic=False):
    for o in bpy.context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.rigidbody.object_add(type=kind)
    rb = ob.rigid_body
    rb.collision_shape = shape
    if shape == "MESH":
        rb.mesh_source = "BASE"
    rb.friction = friction
    rb.restitution = bounce
    rb.kinematic = kinematic
    rb.use_margin = True
    rb.collision_margin = 0.004
    return rb


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def clock(over, crossed, after):
    """Which moment of the race every frame of the video shows, counted in frames of the race. The two run alike, except for
    the slow motion around the frame at which the winner crosses the line (None: nobody does). Returns the moments, and the
    frame of the video at which the race is over (it is at frame over of the race); `after` more follow."""
    def pace(t):
        if crossed is None:
            return 1.0
        away = max(crossed - SLOW_FROM * FPS - t, t - crossed - SLOW_TO * FPS, 0.0)
        return 1 - (1 - SLOW) * (1 - smoothstep(away / (SLOW_RAMP * FPS)))

    times = [0.0]
    while times[-1] < over:
        times.append(times[-1] + pace(times[-1]))
    race_over = len(times) - 1
    for _ in range(after):
        times.append(times[-1] + pace(times[-1]))
    return times, race_over


def shown_at(times, t):
    """When the video shows frame t of the race, in seconds; times: see clock()."""
    i = min(max(0, bisect.bisect_right(times, t) - 1), len(times) - 2)
    return (i + (t - times[i]) / (times[i + 1] - times[i])) / FPS


def pose_at(a, b, w):
    """A marble's pose on the way from pose a to pose b; w: how far, 0..1."""
    return [u + (v - u) * w for u, v in zip(a[:3], b[:3])] + list(Quaternion(a[3:]).slerp(Quaternion(b[3:]), w))


def ema_both_ways(values, alpha):
    """Exponential smoothing forwards then backwards: smooth, and no lag behind the action."""
    out = list(values)
    for i in range(1, len(out)):
        out[i] = out[i - 1] + (out[i] - out[i - 1]) * alpha
    for i in range(len(out) - 2, -1, -1):
        out[i] = out[i + 1] + (out[i] - out[i + 1]) * alpha
    return out


def soften(values, sigma):
    """Gaussian average over the neighboring frames, with the ends held: no lag, and no corners in a movement."""
    reach = math.ceil(3 * sigma)
    weights = [math.exp(-0.5 * (d / sigma) ** 2) for d in range(-reach, reach + 1)]
    total = sum(weights)
    padded = [values[0]] * reach + list(values) + [values[-1]] * reach
    return [sum(w * v for w, v in zip(weights, padded[i:])) / total for i in range(len(values))]


def rank(before, s, margin=0.02):
    """The marbles still racing, first to last: as in the frame before, until one is more than margin metres ahead
    of another that was listed before it. Side by side, the order would otherwise change with every rounding error."""
    left, order = list(before), []
    while left:
        best = max(s[k] for k in left)
        order.append(next(k for k in left if s[k] >= best - margin))
        left.remove(order[-1])
    return order


def funnel_progress(path, m):
    """How far through the funnel m a marble is, 0..1, at every point of its path (SUB per frame). It circles in an oval,
    now nearer to the hole and now further from it, so the place alone says little. But rolling only costs it energy, and
    the marble with the least left, height and speed together, is the next to drop. In the hole itself its depth counts."""
    done = []
    for f, p in enumerate(path):
        near = [Vector(q[:3]) for q in path[max(0, f - 2 * SUB):f + 2 * SUB + 1:SUB]]
        speed = sum((b - a).length for a, b in zip(near, near[1:])) * FPS / max(1, len(near) - 1)
        level = sum(q.z for q in near) / len(near) + 0.7 * speed ** 2 / G.length       # 0.7: a rolling ball spins too
        part = (m["z_in"] - level) / (m["z_in"] - m["z_exit"] - 0.15)
        if p[2] < m["z_exit"] + 0.1:
            part = max(part, T.module_fraction(m, p))
        done.append(min(1.0, max(0.0, part)))
    return done


# ---------------------------------------------------------------- camera
def view_keys(mods):
    """(course length, yaw, pitch, distance, lift): from which side each section is seen, degrees and metres,
    and how far below the middle of the picture the course runs, as a part of the distance (the standings
    cover the top left corner); in between it is interpolated. Yaw 0 looks from the front, positive from the
    right."""
    at = {m["label"]: m for m in mods}

    def s(label, f):
        return at[label]["s0"] + f * at[label]["len"]

    # from the left the peg board stands above the spiral, from the right the stairs come out of it
    return [(0.0, -6, 30, 5.0, 0.0), (s("PEGS", 0.3), -6, 31, 5.1, 0.0), (s("PEGS", 1.0), -14, 36, 5.6, 0.04),
            (s("SPIRAL", 0.2), -18, 39, 5.8, 0.07), (s("SPIRAL", 0.6), 0, 40, 5.8, 0.07),
            (s("SPIRAL", 0.95), 14, 37, 5.3, 0.04), (s("STAIRS", 0.4), 18, 35, 5.0, 0.03),
            (s("STAIRS", 1.0), 12, 44, 5.4, 0.04), (s("FUNNEL", 0.05), 4, 50, 5.8, 0.05),
            (s("FUNNEL", 0.8), -7, 44, 5.4, 0.05), (s("FINISH", 0.3), -11, 37, 5.0, 0.05),
            (s("FINISH", 0.6), -11, 36, 4.9, 0.05)]


def view_at(keys, s):
    if s <= keys[0][0]:
        return keys[0][1:]
    for a, b in zip(keys, keys[1:]):
        if s <= b[0]:
            w = smoothstep((s - a[0]) / (b[0] - a[0]))
            return tuple(u + (v - u) * w for u, v in zip(a[1:], b[1:]))
    return keys[-1][1:]


def aim_at(mods, s):
    """What the camera looks at when the race is at course length s: the course, except in the spiral,
    where following the marbles round would swing the picture from side to side."""
    m = next((m for m in mods if s <= m["s0"] + m["len"]), mods[-1])
    p = Vector(T.module_point(m, min(1.0, max(0.0, (s - m["s0"]) / m["len"]))))
    if m["type"] == "spiral":
        p.x = m["xa"] + 0.15 * (p.x - m["xa"])
        p.y = m["ya"] + 0.15 * (p.y - m["ya"])
    return p


def room_for(marbles, target, axes, off):
    """How far back the camera has to stand from the target to have these marbles in the picture, clear of its edges
    and of what the app covers. axes: the directions right, up and ahead; off: see camera_path."""
    right, up, ahead = axes
    far = 0.0
    for p in marbles:
        d = Vector(p[:3]) - target
        x, y, z = d.dot(right), d.dot(up), d.dot(ahead)
        far = max(far, abs(x) * F_PX / (W / 2 - 75) - z,
                  (y * F_PX - (H / 2 - TOP) * z) / (H / 2 - TOP + off * F_PX),
                  (-y * F_PX - (H / 2 - 360) * z) / (H / 2 - 360 - off * F_PX))
    return far


def camera_path(mods, frames, s_hist, finished, s_finish, winner_t):
    """[(location, rotation)] for every frame. The camera follows the leaders and moves back, within limits, as far as
    it takes to keep the others in the picture."""
    n = len(s_hist)
    keys = view_keys(mods)
    funnel = next(m for m in mods if m["type"] == "funnel")
    aims, views = [], []
    for f in range(n):
        racing = [s_hist[f][k] for k in range(6) if k not in finished[f]]
        if winner_t is not None and f >= winner_t * FPS:
            st = s_finish                       # hold the finish line while the others come in
        else:
            lead = max(racing)
            st = max(lead - 0.6, 0.6 * lead + 0.4 * statistics.median(racing))
            if lead >= funnel["s0"]:
                st = max(st, funnel["s0"] + 0.1)        # the whole funnel in view as soon as the first is in it
        aims.append(aim_at(mods, st))
        views.append(view_at(keys, st))
    aim = [soften([a[i] for a in aims], 13) for i in range(3)]
    view = [soften([v[i] for v in views], 18) for i in range(4)]
    shots, wide = [], []
    for f in range(n):
        target = Vector([a[f] for a in aim])
        yaw, pitch, dist, lift = (v[f] for v in view)
        w = 1 - smoothstep(f / GO)              # before the start: a slow push in towards the six marbles
        yaw, pitch, dist = math.radians(yaw - 9 * w), math.radians(pitch - 2 * w), dist + 0.35 * w
        cp, sp = math.cos(pitch), math.sin(pitch)
        right, up = Vector((math.cos(yaw), math.sin(yaw), 0.0)), Vector((-sp * math.sin(yaw), sp * math.cos(yaw), cp))
        ahead = Vector((-cp * math.sin(yaw), cp * math.cos(yaw), -sp))
        # off: how far above the target the middle of the picture is, as a part of the distance. The leader is ahead of
        # the point the course is followed at, so it sits a little below it; in the intro everything sits a
        # little higher, clear of the line at the bottom
        off = lift - 0.035 - 0.035 * (1 - smoothstep((f - GO) / 45))
        racing = [frames[f][k] for k in range(6) if k not in finished[f]]
        shots.append((target, up, ahead, off))
        wide.append(min(1.55 * dist, max(dist, room_for(racing, target, (right, up, ahead), off) if f >= GO else 0.0)))
    wide = soften([max(wide[max(0, f - 12):f + 13]) for f in range(n)], 14)
    return [(target + off * dist * up - dist * ahead, ahead.to_track_quat("-Z", "Y"))
            for (target, up, ahead, off), dist in zip(shots, wide)]


# ---------------------------------------------------------------- sound
def hits(frames, posts, end):
    """Impacts from the motion, frame by frame of the race: [t, strength (m/s), marble, material, the other marble or
    None], with t in seconds of the race. A hit is a jump in
    velocity between the frame before and the frame after, well above what the curve or slope does all the time."""
    n = len(frames)
    pos = [[Vector(m[:3]) for m in row] for row in frames]
    found = []
    for k in range(6):
        jump = [0.0] * n
        for f in range(2, n - 1):                   # gravity is taken out: falling freely is no hit
            before, after = pos[f - 1][k] - pos[f - 2][k], pos[f + 1][k] - pos[f][k]
            jump[f] = ((after - before) * FPS - 2 * G / FPS).length
        last = -1.0
        for f in range(2, min(end + 1, n - 5)):
            extra = jump[f] - statistics.median(jump[max(2, f - 4):f + 5])
            if extra < 0.25 or jump[f] < max(jump[f - 1], jump[f + 1]):
                continue
            # the moment inside the frame: the marble left p1 with the old velocity and reached p2 with the new
            p1, p2 = pos[f - 1][k], pos[f][k]
            before, after = p1 - pos[f - 2][k], pos[f + 1][k] - p2
            d = before - after
            tau = min(1.0, max(0.0, (p2 - p1 - after).dot(d) / d.length_squared)) if d.length_squared else 0.5
            t = (f - 1 + tau) / FPS
            if t - last < 0.03:
                continue
            last = t
            # what it hit is what was nearest at that moment: another marble, a post, or else the wood
            spot = p1 + before * tau
            gaps = [((pos[f - 1][j] + (pos[f - 1][j] - pos[f - 2][j]) * tau - spot).length - 2 * T.R, "marble", j)
                    for j in range(6) if j != k]
            for c, axis, r, h in posts:
                along = (spot - c).dot(axis)
                if abs(along) < h / 2 + T.R:
                    gaps.append((((spot - c) - axis * along).length - r - T.R, "brass", None))
            gap, material, mate = min(gaps, key=lambda g: g[0])
            found.append([t, extra, k, material, mate] if gap < 0.02 else [t, extra, k, "wood", None])
    # two marbles that knock together are one sound
    found.sort(key=lambda h: (h[0], h[2]))
    out = []
    for h in found:
        if h[3] == "marble" and any(o[3] == "marble" and o[2] == h[4] and h[0] - o[0] < 0.05 for o in out[-8:]):
            continue
        out.append(h)
    return out


def main():
    seed, attempt, out_path = parse()
    track = T.build(seed, attempt)
    mods = track["modules"]
    names = [n for n, _ in T.MARBLES]

    scene3d.clear()
    scene = bpy.context.scene
    scene.render.fps = FPS * SUB
    scene.frame_start, scene.frame_end = 1, MAX_FRAMES * SUB
    bpy.ops.rigidbody.world_add()
    rbw = scene.rigidbody_world
    rbw.substeps_per_frame = 20 // SUB   # 600 Hz: a marble moves well under a centimetre per substep
    rbw.solver_iterations = 20
    rbw.use_split_impulse = True
    rbw.time_scale = 1.0
    rbw.point_cache.frame_start = 1
    rbw.point_cache.frame_end = MAX_FRAMES * SUB

    statics = scene3d.build_parts(track["parts"], sub=SUB)
    for p, ob in zip(track["parts"], statics):
        if p["collide"]:
            rigid(ob, "PASSIVE", SHAPES[p["kind"]], p["friction"], p["restitution"], kinematic="anim" in p)
    balls = scene3d.marbles(names, T.R, track["starts"])
    for ob in balls:
        rb = rigid(ob, "ACTIVE", "SPHERE", T.MARBLE["friction"], T.MARBLE["restitution"])
        rb.mass = 1.0
        rb.linear_damping = 0.04
        # Bullet has no rolling resistance: this stands in for it, or a marble circles the funnel for 10 s and more
        rb.angular_damping = 0.50
        rb.use_deactivation = False

    # ------------------------------------------------ simulate, following each marble through the course
    last = len(mods) - 1
    fin = mods[last]
    funnel_i = next(i for i, m in enumerate(mods) if m["type"] == "funnel")
    s_finish = fin["s0"] + T.module_fraction(fin, (0.0, fin["y_fin"], 0.0)) * fin["len"]
    where = [0] * 6                      # section each marble is in; it never climbs back
    steps, s_steps, mod_steps = [], [], []      # SUB per frame of the race
    crossed, over = {}, None             # the frame of the race at which each marble crosses the line; the last one of the race
    t_wall = time.time()
    for i in range(MAX_FRAMES * SUB):
        scene.frame_set(i + 1)
        dg = bpy.context.evaluated_depsgraph_get()
        f = i / SUB
        row, srow = [], []
        for k, ob in enumerate(balls):
            mw = ob.evaluated_get(dg).matrix_world
            p, q = mw.translation, mw.to_quaternion()
            row.append([p.x, p.y, p.z, q.w, q.x, q.y, q.z])
            while where[k] < last and T.has_left(mods[where[k]], p):
                where[k] += 1
            m = mods[where[k]]
            srow.append(m["s0"] + T.module_fraction(m, p) * m["len"])
            if (over is None and k not in crossed and where[k] == last and f >= GO and p.y <= fin["y_fin"]
                    and (p - Vector(T.module_point(fin, T.module_fraction(fin, p)))).length < 0.7):      # and not beside the chute
                py = steps[-1][k][1]
                a = (fin["y_fin"] - py) / (p.y - py) if p.y != py else 1.0
                crossed[k] = (i - 1 + min(1.0, max(0.0, a))) / SUB    # the moment it crossed, between two steps
        steps.append(row)
        s_steps.append(srow)
        mod_steps.append(list(where))
        if over is None and f >= GO and i % SUB == 0:
            if len(crossed) == 6 or (crossed and f - min(crossed.values()) > AFTER_WINNER * FPS) or f - GO > 45 * FPS:
                over = i // SUB
        if over is not None and f >= over + RESULTS * FPS:
            break
    sim_seconds = time.time() - t_wall
    if over is None:
        over = (len(steps) - 1) // SUB
    funnel = mods[funnel_i]
    for k in range(6):
        inside = [i for i in range(len(steps)) if mod_steps[i][k] == funnel_i]
        for i, part in zip(inside, funnel_progress([steps[i][k] for i in inside], funnel)):
            s_steps[i][k] = funnel["s0"] + part * funnel["len"]

    # ------------------------------------------------ from here on time is that of the video, slow motion and all
    times, race_over = clock(over, min(crossed.values(), default=None), round(RESULTS * FPS))
    n = len(times)
    frames, s_hist, mod_hist = [], [], []
    for t in times:
        i = min(int(t * SUB), len(steps) - 2)
        w = min(1.0, t * SUB - i)
        frames.append([pose_at(a, b, w) if w else a for a, b in zip(steps[i], steps[i + 1])])
        s_hist.append([a + (b - a) * w for a, b in zip(s_steps[i], s_steps[i + 1])])
        mod_hist.append(mod_steps[i])
    fin_t = {k: shown_at(times, t) for k, t in crossed.items()}
    race_over_t = race_over / FPS
    winner_t = min(fin_t.values()) if fin_t else None
    by_time = sorted(fin_t, key=lambda k: (fin_t[k], k))
    finished = [[k for k in by_time if fin_t[k] <= f / FPS + 1e-9] for f in range(n)]
    orders, racing = [], sorted(range(6), key=lambda k: track["slots"][k])       # at the gate: left to right
    for f in range(n):
        racing = rank([k for k in racing if k not in finished[f]], s_hist[f])
        orders.append(finished[f] + racing)
    final_order = orders[race_over]

    # ------------------------------------------------ camera, and what it sees
    cam = camera_path(mods, frames, s_hist, finished, s_finish, winner_t)
    verts, polys = [], []
    for p, ob in zip(track["parts"], statics):
        if "anim" in p or not p["render"] or p["mat"] == "clear":
            continue
        base = len(verts)
        verts.extend(ob.matrix_world @ v.co for v in ob.data.vertices)
        polys.extend([base + i for i in poly.vertices] for poly in ob.data.polygons)
    bvh = BVHTree.FromPolygons(verts, polys)
    screens = []
    for f in range(n):
        loc, rot = cam[f]
        inv = rot.inverted()
        # sight lines to the center and to four points 0.7 r off it across the picture: a marble counts
        # as seen when three are clear, so one behind a thin post (center hidden, most of it showing) still is.
        # Eight more, just inside its outline, tell how much of it shows: compose3d.py dims its light by that.
        # The gate is left out: it moves, and passes in front of the marbles within 6 frames
        inner = [Vector((0.0, 0.0, 0.0))] + [rot @ Vector(v) * (0.7 * T.R) for v in
                                             ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
        outer = [rot @ Vector((math.cos(a), math.sin(a), 0.0)) * (0.92 * T.R) for a in (math.pi / 4 * i for i in range(8))]
        row = []
        for k in range(6):
            p = Vector(frames[f][k][:3])
            pc = inv @ (p - loc)
            depth = max(0.05, -pc.z)
            clear, showing = (sum(bvh.ray_cast(loc, ray.normalized(), max(0.01, ray.length - T.R * 1.05))[0] is None
                                  for ray in (p + off - loc for off in offsets)) for offsets in (inner, outer))
            row.append([round(W / 2 + F_PX * pc.x / depth, 2), round(H / 2 - F_PX * pc.y / depth, 2),
                        round(F_PX * T.R / depth, 2), max(0.1, showing / 8) if clear >= 3 else 0])
        screens.append(row)
    focus = [(Vector(frames[f][orders[f][min(len(finished[f]), 5)]][:3]) - cam[f][0]).length for f in range(n)]
    focus = ema_both_ways(focus, 0.15)

    # ------------------------------------------------ sound events
    posts = [(Vector(p["loc"]), Vector(T.q_rot(p["rot"], (0.0, 0.0, 1.0))), p["r"], p["h"])
             for p in track["parts"] if p["kind"] == "cyl" and p["mat"] == "brass"]
    clicks = [[shown_at(times, h[0] * FPS), *h[1:]] for h in
              hits(steps[::SUB], posts, over + FPS)]        # to the end: the last ones in still roll into the others
    events = [[GO_T - 0.6 * i, "beep", 1.0] for i in (3, 2, 1)] + [[GO_T, "go", 1.0]]
    for t, strength, k, material, _ in clicks:
        u = screens[min(n - 1, round(t * FPS))][k][0]
        fade = 1 - max(0.0, t - race_over_t)
        events.append([t, "click", round(min(1.0, max(0.05, strength / 4.0)) * fade, 4),
                       round(min(1.0, max(-1.0, 2 * u / W - 1)), 3), material, k])
    for i, k in enumerate(by_time):
        events.append([fin_t[k], "win" if i == 0 else "ding", 1.0])
    events.append([race_over_t, "end", 1.0])
    # the places appear one by one, each with a note a little lower than the last, then the question
    events += [[race_over_t + 0.3 + 0.14 * i, "row", 1.0, p] for i, p in enumerate(ROW_NOTES)]
    events.append([race_over_t + 1.4, "ask", 1.0])
    events.sort(key=lambda e: (e[0], e[1]))

    # ------------------------------------------------ health
    # what the marbles do is measured frame by frame of the race, what the viewer sees frame by frame of the video
    problems, metrics = [], {}
    raw, raw_s, raw_mod = steps[::SUB], s_steps[::SUB], mod_steps[::SUB]
    if any(math.isnan(c) for row in steps for m in row for c in m):
        problems.append("NaN in the simulation")
    bx, by, z_min = track["bounds"]["x"], track["bounds"]["y"], track["bounds"]["z_min"]
    escaped = sorted({names[k] for row in raw for k, m in enumerate(row)
                      if not (bx[0] < m[0] < bx[1] and by[0] < m[1] < by[1] and m[2] > z_min)})
    if escaped:
        problems.append(f"escaped: {escaped}")
    settle = max((Vector(raw[GO - 4][k][:3]) - Vector(raw[GO - 5][k][:3])).length * FPS for k in range(6))
    metrics["speed_before_go"] = round(settle, 4)
    if settle > 0.05:
        problems.append(f"not at rest before GO ({settle:.3f} m/s)")
    top = max((Vector(raw[f][k][:3]) - Vector(raw[f - 1][k][:3])).length * FPS
              for f in range(1, len(raw)) for k in range(6))
    metrics["top_speed"] = round(top, 2)
    if top > 8.0:
        problems.append(f"top speed {top:.1f} m/s")
    closest = min((Vector(row[a][:3]) - Vector(row[b][:3])).length
                  for row in raw for a in range(6) for b in range(a + 1, 6))
    metrics["closest_pair_over_r"] = round(closest / T.R, 3)
    if closest < 1.8 * T.R:
        problems.append(f"marbles overlap ({closest / T.R:.2f} r apart)")
    stall, funnel_s, seen, hidden_run, section_s = {}, {}, {}, {}, {}
    for k in range(6):
        end = min(over, math.ceil(crossed[k])) if k in crossed else over
        best, since, worst = raw_s[GO][k], GO, 0
        for f in range(GO, end + 1):
            if raw_s[f][k] > best + 0.3:
                best, since = raw_s[f][k], f
            if raw_mod[f][k] != funnel_i:           # circling in the funnel is the show, not a stall
                worst = max(worst, f - since)
            else:
                since = f
        stall[names[k]] = round(worst / FPS, 2)
        funnel_s[names[k]] = round(sum(1 for row in raw_mod if row[k] == funnel_i) / FPS, 2)
        section_s[names[k]] = [round(sum(1 for f in range(GO, end + 1) if raw_mod[f][k] == i) / FPS, 2)
                               for i in range(len(mods))]
        end = min(race_over, math.ceil(fin_t[k] * FPS)) if k in fin_t else race_over
        span = range(GO, max(GO, min(end, math.ceil((winner_t or race_over_t) * FPS))) + 1)
        shown = {f: screens[f][k][3] and 0 <= screens[f][k][0] <= W and 0 <= screens[f][k][1] <= H for f in span}
        seen[names[k]] = round(sum(map(bool, shown.values())) / len(span), 3)
        run = longest = 0
        for f in span:
            run = 0 if shown[f] else run + 1
            longest = max(longest, run)
        hidden_run[names[k]] = round(longest / FPS, 2)
    metrics.update(stall_s=stall, funnel_s=funnel_s, section_s=section_s, visible=seen, longest_hidden_s=hidden_run)
    # after "GO!" the viewer must see the marbles go at once (with a 3-degree pen they sat still 2 s)
    out_of_pen = max(next((f for f in range(GO, len(raw)) if raw_mod[f][k] > 0), len(raw)) - GO for k in range(6)) / FPS
    metrics["pen_exit_s"] = round(out_of_pen, 2)
    if out_of_pen > 1.5:
        problems.append(f"slow start: last marble leaves the pen {out_of_pen:.1f} s after GO")
    if max(stall.values()) > 4.0:
        problems.append(f"stall over 4 s: {stall}")
    if max(funnel_s.values()) > 9.0:
        problems.append(f"over 9 s in the funnel: {funnel_s}")
    # dropping under the funnel hides a marble for about half a second, as tubes do on any marble run, and one
    # that falls behind may leave the picture for a moment; what must not happen is a color lost for long. This is
    # checked until the winner is in: after that the camera stays near the finish line, and the funnel can hide a
    # marble that is still in it for 2 s or more
    if min(seen.values()) < 0.80:
        problems.append(f"in sight under 80%: {seen}")
    if max(hidden_run.values()) > 2.0:
        problems.append(f"out of sight over 2 s at a stretch: {hidden_run}")
    if len(fin_t) < 4:
        problems.append(f"only {len(fin_t)} finished")
    off, late, leaders = 0, 0, []
    for f in range(GO, race_over):
        racing = [k for k in orders[f] if k not in finished[f]]
        if racing:
            u, v = screens[f][racing[0]][:2]
            if finished[f]:
                late += not (0 <= u <= W and 0 <= v <= H)
            else:
                off += not (0.05 * W <= u <= 0.95 * W and 0.05 * H <= v <= 0.95 * H)
        if not finished[f] and (not leaders or leaders[-1] != orders[f][0]):
            leaders.append(orders[f][0])
    metrics["leader_off_screen_frames"] = off
    metrics["next_in_off_screen_frames"] = late
    metrics["lead_changes"] = max(0, len(leaders) - 1)
    finish = sorted(crossed.values())
    metrics["gaps_s"] = [round((b - a) / FPS, 2) for a, b in zip(finish, finish[1:])]
    if off:
        problems.append(f"leader off screen for {off} frames")
    if late > 10:
        problems.append(f"the next one to finish is off screen for {late} frames")
    duration = n / FPS
    metrics["duration_s"] = round(duration, 2)
    metrics["winner_after_go_s"] = round((finish[0] - GO) / FPS, 2) if finish else None
    sizes = [2 * screens[f][orders[f][0]][2] for f in range(GO, race_over)]
    metrics["leader_px"] = [round(min(sizes), 1), round(statistics.median(sizes), 1), round(max(sizes), 1)]
    metrics["clicks"] = {m: sum(1 for c in clicks if c[3] == m) for m in ("wood", "brass", "marble")}
    if not 20.0 <= duration <= 36.0:
        problems.append(f"duration {duration:.1f}s")
    if not finish or finish[0] - GO < 11.0 * FPS:
        problems.append("winner too fast" if finish else "no winner")

    data = {
        "version": "real3d-2", "seed": seed, "track_attempt": attempt, "blender": bpy.app.version_string,
        "fps": FPS, "go_t": GO_T, "gate_open_frame": GO, "race_over_frame": race_over,
        "race_over_t": race_over_t, "winner_t": winner_t, "final_order": final_order,
        "marbles": [{"name": nm, "color": list(col)} for nm, col in T.MARBLES],
        "marble_radius_m": T.R, "s_finish": round(s_finish, 4),
        "sections": [{"label": m["label"], "s0": m["s0"], "s1": round(m["s0"] + m["len"], 4)} for m in mods],
        "camera": {"angle_y": ANGLE_Y, "sensor_fit": "VERTICAL", "width": W, "height": H, "focal_px": F_PX},
        "track": track,
        "events": [[round(e[0], 5), *e[1:]] for e in events],
        "health": {"problems": problems, "metrics": metrics},
        "frames": [{
            "t": round(times[f] / FPS, 6),
            "p": [[round(c, 5) for c in m[:3]] + [round(c, 6) for c in m[3:]] for m in frames[f]],
            "s": [round(v, 4) for v in s_hist[f]],
            "m": mod_hist[f],
            "scr": screens[f],
            "order": orders[f],
            "finished": len(finished[f]),
            "cam": [round(c, 5) for c in cam[f][0]] + [round(c, 6) for c in cam[f][1]],
            "focus": round(focus[f], 3),
        } for f in range(n)],
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path + ".part", "w", encoding="utf-8") as fh:
        json.dump(data, fh, separators=(",", ":"))
    os.replace(out_path + ".part", out_path)

    print(f"SIM seed={seed} attempt={attempt} frames={n} duration={duration:.1f}s sim={sim_seconds:.2f}s "
          f"winner={names[final_order[0]] if fin_t else None} after_go={metrics['winner_after_go_s']} "
          f"order={[names[k] for k in final_order]} slots={[track['slots'][k] for k in final_order]} "
          f"finished={len(fin_t)}", flush=True)
    print(f"SIM metrics {json.dumps(metrics)}", flush=True)
    print(f"SIM problems {problems}", flush=True)
    print(f"SIM wrote {out_path}", flush=True)
    if problems:
        sys.exit(3)


main()
