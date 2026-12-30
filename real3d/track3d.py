"""Seeded marble course for the real-3D race (Blender rigid bodies), as plain data.

Pure Python, no bpy: sim3d.py builds the race from it inside Blender, and the parts it returns go into
the race JSON, so render3d.py rebuilds exactly what was simulated without generating it again.
Units are metres, z points up, and the camera looks from -y. The whole course comes down towards the
camera: a pen with a gate, a peg board, one turn of a U-shaped spiral, a staircase, a vortex funnel and a
finish chute. The pegs and the funnel are where places change hands; the marbles follow each other through the
spiral, so a second turn only made the race longer.
"""
import math
import random

R = 0.15                 # marble radius
WALL = 0.05
FLOOR_T = 0.08
GUARD = 0.6              # invisible walls reach this far above the spiral's lips and the funnel's rim
FPS = 30
GO_FRAME = 60            # first 0-based frame of the race (t = 2.0 s): long enough to pick a color
# Bullet multiplies the two frictions. Slick marbles on rough wood roll as before, but do not lock each
# other: with more friction between them, two marbles side by side could bridge the gap between two pegs
MARBLE = {"friction": 0.25, "restitution": 0.5}
WOOD = {"friction": 0.8, "restitution": 0.3}
# next to no friction on what stands in the way: with more, a marble could balance on a peg it met head-on, and
# two of them could bridge the gap between a peg and a fin
BRASS = {"friction": 0.02, "restitution": 1.0}
FIN = {"friction": 0.02, "restitution": 0.3}
MARBLES = [("RED", (255, 71, 87)), ("BLUE", (61, 139, 255)), ("GREEN", (46, 213, 115)),
           ("YELLOW", (255, 211, 42)), ("PURPLE", (165, 94, 234)), ("ORANGE", (255, 159, 67))]
Q0 = (1.0, 0.0, 0.0, 0.0)
# the spiral's cross-section: an arc wide enough for marbles to climb its outer side in the curve, like a
# bobsleigh run: arc radius, degrees up the inner and outer side, wood thickness
U_R, U_IN, U_OUT, U_T = 0.48, 60.0, 66.0, 0.05


# ---------------------------------------------------------------- quaternions (w, x, y, z)
def q_axis(axis, angle):
    s = math.sin(angle / 2)
    return (math.cos(angle / 2), axis[0] * s, axis[1] * s, axis[2] * s)


def q_mul(a, b):
    """a after b: rotating by the product rotates by b first."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def q_rot(q, v):
    w, x, y, z = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + y * tz - z * ty,
            v[1] + w * ty + z * tx - x * tz,
            v[2] + w * tz + x * ty - y * tx)


def round_all(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (list, tuple)):
        return [round_all(c) for c in v]
    return v


# ---------------------------------------------------------------- the course
class Slope:
    """A plane running down towards the camera from the level edge (xc, y0, z0), deg below horizontal."""

    def __init__(self, xc, y0, z0, deg):
        self.o = (xc, y0, z0)
        self.th = math.radians(deg)
        self.q = q_axis((1.0, 0.0, 0.0), self.th)

    def at(self, x, u, w):
        """World point x to the right of the middle, u down the slope, w above the surface."""
        v = q_rot(self.q, (x, -u, w))
        return (self.o[0] + v[0], self.o[1] + v[1], self.o[2] + v[2])


class Course:
    def __init__(self):
        self.parts = []     # static or animated pieces: what the simulation collides with and the render draws
        self.modules = []   # the course in running order, for progress, ranking and the camera
        self.s = 0.0        # running length of the course (m)

    def part(self, kind, loc, rot=Q0, mat="maple", phys=WOOD, collide=True, render=True, **dims):
        self.parts.append({"kind": kind, "loc": round_all(loc), "rot": [round(c, 9) for c in rot], "mat": mat,
                           "collide": collide, "render": render, **phys, **{k: round_all(v) for k, v in dims.items()}})

    def box(self, sl, x, u, w, size, **kw):
        """A box lying in a slope's own axes: size = across, along, up; (x, u, w) is its middle."""
        self.part("box", sl.at(x, u, w), sl.q, size=size, **kw)

    def module(self, kind, label, length, after=0.0, **data):
        """One section of the course, length metres long, followed by a drop that counts as after metres."""
        self.modules.append({"type": kind, "label": label, "s0": round(self.s, 6), "len": round(length, 6),
                             **{k: round_all(v) for k, v in data.items()}})
        self.s += length + after

    def pen(self, xc, y_f, z_f):
        """Start: six slots side by side, tilted 24 degrees towards a gate; its floor ends at (y_f, z_f).
        Returns the six start points, left to right."""
        sl = Slope(xc, y_f, z_f, 24.0)
        depth, length = 0.54, 2.4
        self.box(sl, 0, -depth / 2, -FLOOR_T / 2, [length, depth, FLOOR_T], mat="floor")
        self.box(sl, 0, WALL / 2 - depth, 0.1, [length, WALL, 0.2])
        for sx in (-1, 1):
            self.box(sl, sx * (length / 2 - WALL / 2), -depth / 2, 0.1, [WALL, depth, 0.2])
        for i in range(1, 6):
            self.box(sl, (i - 3) * 0.38, -0.30, 0.08, [0.02, 0.36, 0.16])
        # the gate slides along its own up (the pen floor's normal), so its face moves parallel to the
        # marbles leaning on it; lifted straight up, the tilted face pushed into them and the pinch
        # between its bottom edge and the floor launched marbles out of the course at up to 50 m/s. It is
        # only just higher than the marbles' middle, where they touch it, so that they can be seen behind it
        self.box(sl, 0, -0.05, 0.0875, [length, 0.08, 0.165], mat="gate", phys={"friction": 0.0, "restitution": 0.3},
                 anim={"frame": GO_FRAME + 1, "frames": 6, "dist": 0.45,
                       "dir": [round(c, 9) for c in q_rot(sl.q, (0.0, 0.0, 1.0))]})
        for sx in (-1, 1):      # two uprights for it to slide along: once up, it would hang in the air
            self.box(sl, sx * (length / 2 + 0.025), -0.05, 0.27, [0.05, 0.12, 0.76], collide=False)
        self.module("pen", "START", 0.6, c=list(sl.at(0, -0.255, R)), leave_z=z_f + 0.08)
        return [sl.at((i - 2.5) * 0.38, -0.255, R + 0.003) for i in range(6)]

    def pegs(self, xc, y_e, z_e, deg, count, rng):
        """A peg board facing the camera: count rows of brass pegs, short fins on the side walls (without them the
        way down along a wall is free, and the marbles starting there win most races), then two rails that lead
        to an opening 0.64 m wide, its lower edge at (y_e, z_e). Every gap is wider than a marble (>= 0.32 m), and
        nothing stands so close to a wall that it makes a pocket.
        Returns the board's top edge (y, z)."""
        half, open_, pitch = 1.17, 0.32, 0.36
        # the first two rows stand between neighboring start slots, so that no slot has a freer way than another (a
        # peg right below a slot made the marble there one of the last on every course); then 3 and 4 in turn. The
        # first row is close to the gate, so that something happens at once: the first knock comes 0.6 to 0.75 s after the start
        rows = [(0.24, (-0.76, 0.0, 0.76)), (0.60, (-0.38, 0.38))]
        rows += [(1.02 + i * pitch, (-0.765, -0.255, 0.255, 0.765) if i % 2 else (-0.49, 0.0, 0.49)) for i in range(count - 2)]
        u1 = rows[-1][0] + 0.17
        length = u1 + (half - open_) * math.tan(math.radians(38.0))
        th = math.radians(deg)
        sl = Slope(xc, y_e + length * math.cos(th), z_e + length * math.sin(th), deg)
        rim = half + WALL
        self.part("plate", sl.o, sl.q, mat="floor", t=FLOOR_T,
                  outline=[[-rim, 0.0], [-rim, -u1], [-open_ - WALL, -length], [open_ + WALL, -length], [rim, -u1], [rim, 0.0]])
        dx, du = half - open_, length - u1
        lean = math.atan2(du, dx)
        for sx in (-1, 1):
            self.box(sl, sx * (half + WALL / 2), u1 / 2, 0.06, [WALL, u1, 0.28])
            mid = sl.at(sx * ((half + open_) / 2 + WALL / 2 * math.sin(lean)), u1 + du / 2 + WALL / 2 * math.cos(lean), 0.06)
            self.part("box", mid, q_mul(sl.q, q_axis((0.0, 0.0, 1.0), sx * lean)), size=[math.hypot(dx, du) + 0.02, WALL, 0.28])
        for u, places in rows:
            for x in places:
                self.part("cyl", sl.at(x + rng.uniform(-0.03, 0.03), u, 0.13), sl.q, mat="brass", phys=BRASS, r=0.04, h=0.30)
        # fins: 0.30 m long, standing out 0.15 m, 60 degrees steep. The ones beside the second row meet the outermost
        # marbles, which would have nothing in their way for the first meter and be the first ones at the spiral
        for u, _ in [rows[1]] + rows[2::2]:
            for sx in (-1, 1):
                self.part("box", sl.at(sx * (half - 0.055), u - 0.11, 0.10),
                          q_mul(sl.q, q_axis((0.0, 0.0, 1.0), sx * math.radians(60.0))), phys=FIN, size=[0.30, 0.04, 0.20])
        # an invisible pane keeps bouncing marbles on the board
        self.box(sl, 0, length / 2 + 0.08, 0.46, [2 * rim, length - 0.16, 0.05], render=False)
        self.module("run", "PEGS", length, 0.1, X=xc, y0=sl.o[1], ly=length * math.cos(th), H=sl.o[2], tan=math.tan(th))
        return sl.o[1], sl.o[2]

    def spiral(self, xa, ya, rho, z0, slope_deg, th0, th1):
        """A U-shaped trough winding down clockwise (seen from above) around the axis (xa, ya). Angles are
        clockwise from +x in degrees: the closed end is at th0, z0 is the height of the trough's bottom at
        angle 0 and th1 is the open end. Returns the height of the bottom there."""
        dz = rho * math.tan(math.radians(slope_deg))        # drop per radian
        a0, a1 = math.radians(th0), math.radians(th1)
        up = [math.radians(-U_IN + (U_IN + U_OUT) * j / 20) for j in range(21)]
        inside = [(U_R * math.sin(a), U_R * (1 - math.cos(a))) for a in up]
        outside = [((U_R + U_T) * math.sin(a), U_R - (U_R + U_T) * math.cos(a)) for a in reversed(up)]
        # clear, so that it does not hide what is behind it; only the two lips are solid. The facets
        # are 5 cm long: rolling over them makes no hops
        # (the outer lip starts inside the right-hand rail of the peg board: it is clear up to there)
        n, y_e = len(inside), 0.33
        self.part("sweep", (xa, ya, z0), mat="clear", mat2="accent", profile=[list(p) for p in inside + outside], closed=True,
                  second={n - 1: -math.asin(y_e / (rho + outside[0][0])), 2 * n - 1: a0},
                  rho=rho, dz=dz, th0=a0, th1=a1, segs=round((a1 - a0) / math.radians(2.5)))
        # invisible walls above both lips. They start past the edge of the peg board above: a marble that
        # comes down its right-hand rail would run into the end of a wall that starts any earlier
        for lip in (inside[0], inside[-1]):
            ag = -math.asin(0.17 / (rho + lip[0]))
            self.part("sweep", (xa, ya, z0), render=False, closed=False,
                      profile=[[lip[0], lip[1] - 0.01], [lip[0], lip[1] + GUARD]],
                      rho=rho, dz=dz, th0=ag, th1=a1, segs=round((a1 - ag) / math.radians(5)))
        tx, ty = -math.sin(a0), -math.cos(a0)               # running direction at the closed end
        self.part("box", (xa + rho * math.cos(a0) - tx * WALL / 2, ya - rho * math.sin(a0) - ty * WALL / 2, z0 - dz * a0 + 0.06),
                  q_axis((0.0, 0.0, 1.0), math.atan2(ty, tx)), size=[WALL, 0.92, 0.26])
        self.module("spiral", "SPIRAL", rho * a1, 0.1, xa=xa, ya=ya, rho=rho, z0=z0, dz=dz, th1=a1)
        return z0 - dz * a1

    def stairs(self, xc, y0, z_h, n, run, rise, rng):
        """n treads towards the camera, each rise lower than the end of the one before and tilted forward a
        little so nothing comes to rest on it: the marbles bounce down them, past a brass post on every
        other tread. Returns the end of the last tread (y, z)."""
        tilt, wide = 4.0, 1.0
        fall = rise + run * math.tan(math.radians(tilt))    # from one tread's start to the next one's
        thick = rise + 0.08
        for i in range(n):
            sl = Slope(xc, y0 - i * run, z_h - i * fall, tilt)
            lf = run / math.cos(sl.th)
            self.box(sl, 0, lf / 2, -thick / 2, [wide, lf, thick], mat="channel")
            if i % 2 == 1:
                self.part("cyl", sl.at(rng.uniform(-0.06, 0.06), lf * 0.6, 0.10), sl.q, mat="brass", phys=BRASS, r=0.04, h=0.24)
        # side boards along the line through the treads' front edges, and invisible walls above them, which
        # must end below the spiral's last turn: it crosses over the first treads
        edge = Slope(xc, y0, z_h + rise, math.degrees(math.atan(fall / run)))
        lf = n * run / math.cos(edge.th)
        for sx in (-1, 1):
            for lo, hi, render in ((-rise - 0.12, 0.16, True), (0.10, 0.55, False)):
                self.box(edge, sx * (wide / 2 + WALL / 2), lf / 2, (lo + hi) / 2, [WALL, lf, hi - lo], render=render)
        y_e, z_e = y0 - n * run, z_h - n * fall + rise
        self.module("run", "STAIRS", n * run, 0.3, X=xc, y0=y0, ly=n * run, H=z_h, tan=(z_h - z_e) / (n * run))
        return y_e, z_e

    def funnel(self, cx, cy, z_top, z_in, mouth, r_top=1.3, r_bot=0.33, k=0.35, rim=0.2):
        """A vortex funnel: the wall drops as k/r, shallow at the rim and nearly vertical at the
        hole, like a coin funnel. A circling marble that loses energy moves inwards and speeds up,
        and there is no edge to ride: a straight cone let slowed marbles circle the hole's edge,
        and a cone with a steeper throat let them circle the bend, for 5 s and more.
        z_in: the height of the marbles' middles where they come in; mouth: clockwise angles (degrees) between
        which the rim's invisible wall is open for them. Returns the height of the hole."""
        z_exit = z_top - k * (1 / r_bot - 1 / r_top)
        self.part("vortex", (cx, cy, z_top), mat="floor", r_top=r_top, r_bot=r_bot, k=k)
        self.part("ring", (cx, cy, z_top + rim / 2), r=r_top, h=rim)
        self.part("sweep", (cx, cy, z_top), render=False, closed=False, profile=[[0.0, rim - 0.02], [0.0, rim + GUARD]],
                  rho=r_top, dz=0.0, th0=math.radians(mouth[1]), th1=math.radians(mouth[0] + 360), segs=60)
        self.module("funnel", "FUNNEL", 2.0, 0.5, cx=cx, cy=cy, z_in=z_in, z_top=z_top, z_exit=z_exit, leave_z=z_exit - 0.15)
        return z_exit

    def chute(self, xc, y0, z_h, slope_deg, length, y_fin):
        """Last section, closed at both ends; the finish is the plane y = y_fin across it, marked with a black
        and white band. Returns the floor's height at the end."""
        sl = Slope(xc, y0, z_h, slope_deg)
        wide, low = 1.0, 0.16                               # the front end stays low: the camera looks over it
        self.box(sl, 0, length / 2, -FLOOR_T / 2, [wide, length, FLOOR_T], mat="floor")
        for sx in (-1, 1):
            self.box(sl, sx * (wide / 2 + WALL / 2), length / 2, 0.05, [WALL, length + 2 * WALL, 0.26])
            self.box(sl, sx * (wide / 2 + WALL / 2), length / 2, 0.45, [WALL, length, 0.6], render=False)
        self.box(sl, 0, -WALL / 2, 0.12, [wide, WALL, 0.40])
        self.box(sl, 0, length + WALL / 2, (low - 0.08) / 2, [wide, WALL, low + 0.08])
        self.box(sl, 0, length + WALL / 2, 0.45, [wide, WALL, 0.6], render=False)
        u_fin = (y0 - y_fin) / math.cos(sl.th)
        for row in range(3):
            for col in range(7):
                self.box(sl, (col - 3) / 7, u_fin + (row - 1) / 7, 0.003, [1 / 7, 1 / 7, 0.004],
                         mat="white" if (row + col) % 2 == 0 else "black", collide=False)
        ly = length * math.cos(sl.th)
        self.module("run", "FINISH", length, X=xc, y0=y0, ly=ly, H=z_h, tan=math.tan(sl.th), y_fin=y_fin)
        return z_h - length * math.sin(sl.th)

    def pole(self, x, y, z0, z1, r=0.035):
        """A support post on a round foot, only drawn."""
        self.part("cyl", (x, y, (z0 + z1) / 2), mat="pole", collide=False, r=r, h=z1 - z0)
        self.part("cyl", (x, y, z0 + 0.015), mat="pole", collide=False, r=0.05 + 2 * r, h=0.03)

    def arm(self, xa, ya, z, angle, length, r=0.018):
        """A level spoke from the post at (xa, ya) outwards, only drawn; angle clockwise from +x."""
        out = (math.cos(angle), -math.sin(angle))
        self.part("cyl", (xa + out[0] * length / 2, ya + out[1] * length / 2, z),
                  q_axis((-out[1], out[0], 0.0), math.pi / 2), mat="pole", collide=False, r=r, h=length)


def build(seed, attempt=0):
    """The course for one seed: the same sections every time, with slopes, pegs, posts and sizes drawn from
    the seed."""
    rng = random.Random(f"real3d:{seed}:{attempt}")
    t = Course()
    xe, rho = 0.75, 1.0                                     # the pegs, stairs and the spiral's start line up on x = xe
    xa = xe - rho
    slope = rng.uniform(12.0, 13.0)
    dz = rho * math.tan(math.radians(slope))
    y_e = 0.33                                               # the peg board ends over the start of the spiral
    z_e = dz * math.asin(y_e / rho) + 0.20
    deg, rows = rng.uniform(38.0, 42.0), 8
    pegs = Course()                                          # the board first, because the pen stands on its top edge
    y_t, z_t = pegs.pegs(xe, y_e, z_e, deg, rows, rng)
    starts = t.pen(xe, y_t + 0.005, z_t + 0.01)
    t.parts += pegs.parts
    board = pegs.modules[0]
    t.module("run", "PEGS", board["len"], 0.1, **{k: board[k] for k in ("X", "y0", "ly", "H", "tan")})
    z_s = t.spiral(xa, 0.0, rho, 0.0, slope, -math.degrees(math.asin(0.5 / rho)), 360.0)
    y_f, z_f = t.stairs(xe, -0.01, z_s - 0.03, rng.choice((5, 6)), rng.uniform(0.43, 0.48), rng.uniform(0.14, 0.17), rng)
    # the funnel's axis is 0.6 m past the end of the stairs and 0.76 m to the left, so the marbles, leaving
    # anywhere across the stairs, land off the axis moving across it and circle: for 4 to 5 s, long enough for the
    # others to catch up with the leader. With 0.68 m it was 2.5 s
    cx, cy, z_top = xe - 0.76, y_f - 0.6, z_f - 0.42
    z_exit = t.funnel(cx, cy, z_top, z_f + R, mouth=(-98.0, -16.0))
    # the chute starts under the funnel, which hides a marble until it rolls out from under it: at 6
    # degrees that took up to 1.9 s from a standstill, at 10 about 1.3 s
    # it runs on 1.3 m past the finish line: with less, the marbles that are in block the line for the last ones
    long = 3.7
    z_end = t.chute(cx, cy + 0.45, z_exit - 0.5 + 0.45 * math.tan(math.radians(10.0)), 10.0, long, cy - 1.9)
    ground = z_end - 0.7
    y_c = cy + 0.45 - long * math.cos(math.radians(10.0))    # front end of the chute

    # supports, only drawn: they stand behind or beside the course, so none of them hides a marble for long
    tan_b = math.tan(math.radians(deg))
    for sx in (-1, 1):
        t.pole(xe + sx * 1.1, y_t + 0.62, ground, z_t + 0.20)
        t.pole(xe + sx * 1.05, 1.9, ground, z_e + (1.9 - y_e) * tan_b - 0.10)
    t.pole(xa, 0.0, ground, 0.42, r=0.06)
    lip_r, lip_z = U_R * math.sin(math.radians(U_IN)), U_R * (1 - math.cos(math.radians(U_IN)))
    for a in range(60, 360, 120):                            # spokes that hold the trough's inner lip
        t.arm(xa, 0.0, -dz * math.radians(a) + lip_z, math.radians(a), rho - lip_r)
    fall = (z_s - 0.03 - z_f) / abs(y_f)
    for f in (0.25, 0.8):
        t.pole(xe, f * y_f, ground, z_s - 0.03 - f * abs(y_f) * fall - 0.20)
    for a in (30, 150, 270):
        a = math.radians(a)
        t.pole(cx + 1.35 * math.cos(a), cy - 1.35 * math.sin(a), ground, z_top + 0.2, r=0.03)
    for y in (cy - 0.5, y_c + 0.35):
        t.pole(cx, y, ground, z_exit - 0.5 - (cy - y) * math.tan(math.radians(10.0)) - 0.08)

    # the marbles drop into the pen one after another, left to right, in the first quarter of a second: the
    # picture and the sound start with something happening
    starts = [(x, y, z + 0.5 * 9.81 * (0.05 + 0.035 * i) ** 2) for i, (x, y, z) in enumerate(starts)]
    slot_of = list(range(6))
    rng.shuffle(slot_of)                                     # marble i starts in slot slot_of[i]
    return {
        "seed": seed, "attempt": attempt, "parts": t.parts, "modules": t.modules, "course_len": round(t.s, 6),
        "starts": [[round(c, 6) for c in starts[slot_of[i]]] for i in range(6)], "slots": slot_of,
        "bounds": {"x": [-2.3, 2.3], "y": [round(y_c - 0.4, 4), round(y_t + 0.9, 4)],
                   "z_min": round(z_end - 0.3, 4), "z_max": round(z_t + 1.0, 4)},
        "ground_z": round(ground, 4),
    }


# ---------------------------------------------------------------- where on the course is a point?
def spiral_angle(m, p):
    """Clockwise angle travelled by a marble at p: its direction from the axis gives the angle within a
    turn, its height tells which turn."""
    a = math.atan2(-(p[1] - m["ya"]), p[0] - m["xa"])
    guess = (m["z0"] + R + 0.03 - p[2]) / m["dz"]
    return a + 2 * math.pi * round((guess - a) / (2 * math.pi))


def module_point(m, f):
    """Point on the course centre line at fraction f of module m (marble-centre height)."""
    if m["type"] == "pen":
        return tuple(m["c"])
    if m["type"] == "funnel":
        return (m["cx"], m["cy"], m["z_top"] - f * (m["z_top"] - m["z_exit"]))
    if m["type"] == "spiral":
        a = f * m["th1"]
        return (m["xa"] + m["rho"] * math.cos(a), m["ya"] - m["rho"] * math.sin(a), m["z0"] - m["dz"] * a + R)
    return (m["X"], m["y0"] - f * m["ly"], m["H"] - f * m["ly"] * m["tan"] + R)


def module_fraction(m, p):
    """How far along module m a marble at p is, 0..1."""
    if m["type"] == "pen":
        return 0.0
    if m["type"] == "funnel":
        f = (m["z_in"] - p[2]) / (m["z_in"] - m["leave_z"])
    elif m["type"] == "spiral":
        f = spiral_angle(m, p) / m["th1"]
    else:
        f = (m["y0"] - p[1]) / m["ly"]
    return min(1.0, max(0.0, f))


def has_left(m, p):
    """True once a marble at p is past module m."""
    if m["type"] in ("pen", "funnel"):
        return p[2] < m["leave_z"]
    if m["type"] == "spiral":
        return spiral_angle(m, p) >= m["th1"] - 0.02
    return p[1] < m["y0"] - m["ly"]
