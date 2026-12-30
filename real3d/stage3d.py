"""Surroundings, lights, depth of field and render settings of the 3D marble race.

The tower stands in a large round room at night: a dark plank floor that curves up into the wall,
and warm lamps far behind it that are always out of focus. Everything is placed around the tower's
axis and by distance, so the camera may orbit and look down without meeting an edge.

build(scene, race) makes it once, pose(state, cam, frame) follows the camera on every frame, and
setup_render(scene, scale, samples) sets the renderer.
"""
import math
import random

import bmesh
import bpy
from mathutils import Quaternion, Vector

from materials3d import KEY_DIR, Nodes, lin

ROOM_R, COVE_R = 19.0, 6.0       # radius of the room and of the curve between its floor and wall (m)
FSTOP = 0.45                     # at 6 m; a tower this size needs an unreal lens to look like a table-top
MAX_BLUR = 5.0                   # px, for the marbles in the picture
LAMPS = [(255, 206, 150), (255, 190, 124), (255, 218, 172), (255, 178, 108)]     # paler than any marble
WALL_LOW, WALL_HIGH = (4, 32, 42), (4, 80, 98)              # teal: the opposite of wood and warm light
PLANKS = (12, 46, 57)
KEY, RIM, GLOW = (255, 240, 222), (178, 212, 255), (255, 176, 92)       # colors of the lights


def aim(obj, direction):
    """Turn a light so that it shines from direction (a vector pointing towards the light)."""
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector(direction).to_track_quat("Z", "Y")


def lamp_places(race, rng, count):
    """Lamp positions around the axis: close behind the tower, further out at the sides, where the
    camera itself may stand (front is -y). The low ones stand far off, because a small disc next to a marble would
    pass for another marble."""
    b = race["track"]["bounds"]
    cx, cy = (sum(b[k]) / 2 for k in "xy")
    near = math.hypot(b["x"][1] - b["x"][0], b["y"][1] - b["y"][0]) / 2 + 1.7
    ground, top = race["track"]["ground_z"], b.get("z_max", 1.0)
    out = []
    for i in range(count):
        off = math.radians(150) * (2 * (i + rng.random()) / count - 1)       # 0 = straight behind
        lo = near if abs(off) < math.radians(65) else 12.0
        far, low = rng.random() ** 0.8, rng.random() < 0.45
        if low:
            lo = max(lo, near + 5.0)
        r = lo + (ROOM_R - 2.5 - lo) * far
        if low:                             # on the floor, which curves up out there
            z = ground + COVE_R - math.sqrt(COVE_R ** 2 - max(0.0, r - ROOM_R + COVE_R) ** 2) + 0.12 + 0.25 * rng.random()
        else:
            z = ground + rng.uniform(0.8, top - ground + 3.5)
        size = rng.uniform(0.12, 0.38) * (r / 9.0) ** 0.5 * (0.7 if low else 1.0)
        out.append((Vector((cx + r * math.sin(off), cy + r * math.cos(off), z)), size, rng.choice(LAMPS),
                    rng.uniform(0.5, 1.0)))
    return out


def room(scene, race, lamps):
    """Floor, cove and wall as one surface of revolution. The light the lamps throw on it is worked
    out here per vertex, which costs nothing at render time."""
    b = race["track"]["bounds"]
    cx, cy = (sum(b[k]) / 2 for k in "xy")
    ground = race["track"]["ground_z"]
    height = b.get("z_max", 1.0) - ground + 12.0
    profile = [((ROOM_R - COVE_R) * i / 36, 0.0) for i in range(1, 37)]
    profile += [(ROOM_R - COVE_R + COVE_R * math.sin(a), COVE_R * (1 - math.cos(a)))
                for a in (math.pi / 2 * i / 12 for i in range(1, 13))]
    profile += [(ROOM_R, COVE_R + (height - COVE_R) * i / 10) for i in range(1, 11)]
    bm = bmesh.new()
    glow = bm.verts.layers.float_color.new("glow")
    seg = 120
    base, high = Vector(lin(WALL_LOW)[:3]), Vector(lin(WALL_HIGH)[:3])

    def vert(r, z, a):
        p = Vector((cx + r * math.sin(a), cy + r * math.cos(a), ground + z))
        c = base.lerp(high, min(1.0, z / height * 1.3))
        for q, size, color, power in lamps:
            d2 = (p - q).length_squared
            c = c + Vector(lin(color)[:3]) * (0.028 * power / (0.25 + d2))
        v = bm.verts.new(p)
        v[glow] = (*c, 1.0)
        return v

    centre = vert(0.0, 0.0, 0.0)
    rows = [[vert(r, z, 2 * math.pi * j / seg) for j in range(seg)] for r, z in profile]
    top = vert(0.0, height, 0.0)
    for j in range(seg):
        k = (j + 1) % seg
        bm.faces.new((centre, rows[0][k], rows[0][j]))
        bm.faces.new((top, rows[-1][j], rows[-1][k]))
        for a, c in zip(rows, rows[1:]):
            bm.faces.new((a[j], a[k], c[k], c[j]))
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new("room")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(room_material(cx, cy))
    ob = bpy.data.objects.new("room", me)
    ob.visible_shadow = False           # the lights stand outside it
    scene.collection.objects.link(ob)
    return ob


def room_material(cx, cy):
    """Teal planks that fade out into the plain wall, lit by the light stored in the mesh."""
    mat = bpy.data.materials.new("room")
    n = Nodes(mat.node_tree)
    shader = next(x for x in n.nodes if x.bl_idname == "ShaderNodeBsdfPrincipled")
    pos = n.add("NewGeometry", out="Position")
    glow = n.add("Attribute", out="Color", attribute_name="glow")
    flat = n.vec("MULTIPLY", n.vec("SUBTRACT", pos, (cx, cy, 0.0)), (1.0, 1.0, 0.0))
    dist = n.add("VectorMath", {0: flat}, out="Value", operation="LENGTH")
    planks = n.smooth(dist, 9.0, ROOM_R - COVE_R + 1.0, 1.0, 0.0)
    brick = n.add("TexBrick", {"Vector": flat, "Color1": (0.7, 0.7, 0.7, 1), "Color2": (1.2, 1.2, 1.2, 1),
                               "Mortar": (0.3, 0.3, 0.3, 1), "Scale": 1.0, "Mortar Size": 0.007,
                               "Mortar Smooth": 0.6, "Brick Width": 2.6, "Row Height": 0.30})
    fiber = n.noise(n.vec("MULTIPLY", flat, (0.5, 9.0, 1.0)), 1.5, 4.0)
    board = n.scale(brick, n.smooth(fiber, 0.3, 0.7, 0.65, 1.3))
    tone = n.mix(planks, (1.0, 1.0, 1.0, 1.0), board)
    paint = n.vec("MULTIPLY", tone, lin(PLANKS)[:3])
    n.set(shader.inputs["Base Color"], n.scale(paint, n.math("MULTIPLY", planks, 0.8)))
    n.set(shader.inputs["Roughness"], 0.38)
    n.set(shader.inputs["Specular IOR Level"], n.math("MULTIPLY", planks, 0.5))
    n.set(shader.inputs["Emission Color"], n.vec("MULTIPLY", tone, glow))
    n.set(shader.inputs["Emission Strength"], 1.0)
    return mat


def lamp_balls(scene, lamps):
    """Every lamp is a ball whose shader fades it towards its outline: a soft disc from any side.
    All are one mesh, because each object costs render time in every sample."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.0)
    points = [v.co.copy() for v in bm.verts]
    polys = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    verts, faces, paint = [], [], []        # copies of one ball; bmesh gets slower with every ball it adds
    for place, size, color, power in lamps:
        faces += [[len(verts) + i for i in f] for f in polys]
        verts += [place + size * p for p in points]
        paint += [*(c * 0.8 * power for c in lin(color)[:3]), 1.0] * len(points)
    me = bpy.data.meshes.new("lamps")
    me.from_pydata(verts, [], faces)
    me.shade_smooth()
    me.color_attributes.new("lamp", "FLOAT_COLOR", "POINT").data.foreach_set("color", paint)
    mat = bpy.data.materials.new("lamp")
    mat.surface_render_method = "BLENDED"
    mat.use_transparency_overlap = False
    n = Nodes(mat.node_tree)
    facing = n.add("LayerWeight", {"Blend": 0.5}, out="Facing")
    disc = n.math("MULTIPLY", n.smooth(facing, 0.35, 0.95, 1.0, 0.0), n.smooth(facing, 0.0, 0.6, 0.75, 1.0))
    disc = n.math("MULTIPLY", disc, n.math("SUBTRACT", 1.0, n.add("NewGeometry", out="Backfacing")))
    shine = n.add("Emission", {"Color": n.add("Attribute", out="Color", attribute_name="lamp"), "Strength": disc})
    out = next(x for x in n.nodes if x.bl_idname == "ShaderNodeOutputMaterial")
    n.links.new(n.add("AddShader", {0: shine, 1: n.add("BsdfTransparent")}), out.inputs["Surface"])
    me.materials.append(mat)
    ob = bpy.data.objects.new("lamps", me)
    ob.visible_shadow = False
    scene.collection.objects.link(ob)


def world_light(world, top, bottom, windows):
    """What the gloss reflects: a dim gradient with soft rectangular windows. The room hides it from
    the camera. windows: (direction, half width, half height as tangents, color, strength)."""
    n = Nodes(world.node_tree)
    bg = next(x for x in n.nodes if x.bl_idname == "ShaderNodeBackground")
    ray = n.vec("NORMALIZE", n.add("TexCoord", out="Generated"))
    height = n.add("SeparateXYZ", {0: ray}, out="Z")
    total = n.mix(n.smooth(height, -0.3, 0.8), lin(bottom), lin(top))
    for direction, half_w, half_h, color, strength in windows:
        fwd = Vector(direction).normalized()
        right = fwd.cross(Vector((0.0, 0.0, 1.0))).normalized()
        up = right.cross(fwd)
        depth = n.dot(ray, tuple(fwd))
        safe = n.math("MAXIMUM", depth, 0.05)
        mask = n.smooth(depth, 0.1, 0.2)
        for axis, half in ((right, half_w), (up, half_h)):
            t = n.math("ABSOLUTE", n.math("DIVIDE", n.dot(ray, tuple(axis)), safe))
            mask = n.math("MULTIPLY", mask, n.smooth(t, half * 0.85, half * 1.1, 1.0, 0.0))
        total = n.vec("ADD", total, n.scale(lin(color)[:3], n.math("MULTIPLY", mask, strength)))
    n.set(bg.inputs["Color"], total)
    n.set(bg.inputs["Strength"], 1.0)
    world.probe_resolution = "1024"
    world.sun_threshold = 0.0           # keep the windows as reflections, not as extra suns


def add_light(scene, name, kind, color, energy, **attrs):
    ob = bpy.data.objects.new(name, bpy.data.lights.new(name, kind))
    ob.data.color, ob.data.energy = lin(color)[:3], energy
    for key, value in attrs.items():
        setattr(ob.data, key, value)
    ob.rotation_mode = "QUATERNION"
    scene.collection.objects.link(ob)
    return ob


def build(scene, race):
    """Surroundings and lights; returns the state that pose() needs."""
    rng = random.Random(f"stage:{race.get('seed', 0)}")
    lamps = lamp_places(race, rng, 130)
    room(scene, race, lamps)
    lamp_balls(scene, lamps)
    aim(add_light(scene, "key", "SUN", KEY, 3.9, angle=math.radians(3)), KEY_DIR)
    aim(add_light(scene, "rim", "SUN", RIM, 1.4, angle=math.radians(8), specular_factor=0.35), (0.75, 0.75, 0.62))
    panel = add_light(scene, "panel", "AREA", KEY, 160.0, size=2.5, specular_factor=0.25, use_shadow=False)
    world = scene.world or bpy.data.worlds.new("world")
    scene.world = world
    world_light(world, (42, 49, 54), (12, 12, 12), windows=[
        (KEY_DIR, 0.42, 0.42, KEY, 16.0),
        ((0.9, -0.5, 0.75), 0.16, 0.7, RIM, 9.0),
        ((0.75, 0.75, 0.62), 0.9, 0.25, RIM, 8.0),
        ((-0.85, 0.6, 0.45), 0.6, 0.25, GLOW, 4.0)])
    return {"panel": panel, "lens": lens_track(race)}


def lens_track(race, radius=12):
    """(focus distance, f-stop) of every frame, keyed by the frame object so that frames can be
    rendered in any order. The focus lies between the leader and the marbles in the picture, and the
    aperture closes when they are spread out, so that none of them is blurred by more than MAX_BLUR
    pixels. Both are averaged over neighboring frames: the leader changes suddenly, the lens may not."""
    focal_px = race["camera"]["focal_px"]
    focal_mm = 24.0 / race["camera"]["height"] * focal_px       # 24 mm: Blender's default sensor height
    near, stops = [], []
    for frame in race["frames"]:
        turn, spot = Quaternion(frame["cam"][3:]).inverted(), Vector(frame["cam"][:3])
        depths = []
        for p, scr in zip(frame["p"], frame["scr"]):
            if scr[3] and -80 < scr[0] < 1160 and -80 < scr[1] < 2000:
                depths.append(max(0.5, -(turn @ (Vector(p[:3]) - spot)).z))
        lead = 1.0 / max(0.5, frame["focus"])
        focus = (2.0 * lead + sum(1.0 / d for d in depths)) / (2.0 + len(depths))
        spread = max([abs(1.0 / d - focus) for d in depths], default=0.0)
        # blur in pixels = aperture (m) * focal_px * |1/d - 1/focus|, aperture = focal length / f-stop
        near.append(focus)
        stops.append(max(FSTOP * focus * 6.0, focal_mm / 1000.0 * focal_px * spread / MAX_BLUR))
    weights = [math.exp(-0.5 * (2.0 * d / radius) ** 2) for d in range(-radius, radius + 1)]

    def soft(values, i):
        last = len(values) - 1
        return sum(w * values[min(last, max(0, i + d))]
                   for w, d in zip(weights, range(-radius, radius + 1))) / sum(weights)

    return {id(frame): (1.0 / soft(near, i), soft(stops, i)) for i, frame in enumerate(race["frames"])}


def pose(state, cam, frame):
    """Per frame: the soft light above the camera and the focus distance."""
    ahead = cam.rotation_quaternion @ Vector((0.0, 0.0, -1.0))
    focus, fstop = state["lens"][id(frame)]
    panel = state["panel"]
    panel.location = cam.location + Vector((0.0, 0.0, 1.6)) - 0.5 * ahead
    panel.rotation_quaternion = (cam.location + focus * ahead - panel.location).to_track_quat("-Z", "Y")
    panel.data.energy = 2.0 * (focus + 1.0) ** 2
    dof = cam.data.dof
    dof.use_dof = True
    dof.focus_distance = focus
    dof.aperture_fstop = fstop


def setup_render(scene, scale=100, samples=0):
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1080, 1920, scale
    r.image_settings.media_type = "IMAGE"          # 5.x: must be set before file_format
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.engine = "BLENDER_EEVEE"
    ee = scene.eevee
    ee.taa_render_samples = samples or 24
    ee.use_raytracing = True
    ee.ray_tracing_options.resolution_scale = "4"          # "2" is much slower and looks the same
    ee.ray_tracing_options.trace_max_roughness = 0.25       # only gloss: marbles and brass
    ee.use_shadows = True
    ee.bokeh_max_size = 60.0
    # the other transforms pull orange towards pink and pale the yellow
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
