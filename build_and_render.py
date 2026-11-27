"""Build the 3D marble board in Blender from a race_sim.py JSON and render it.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P build_and_render.py -- data/race_6.json frames/6/x
      [--frames all|auto|41,401,701|331-450] [--scale 100] [--engine eevee|cycles] [--samples N]
Frames are numbered from 1, as in the NNNN.png file names. Frames that already exist are
skipped, so an interrupted render continues where it stopped; each PNG is written under a
temporary name and renamed once complete, so a killed render never leaves a half-written frame.
The folder gets a manifest.json (race JSON and script fingerprints, Blender version, render
settings, camera); a folder whose manifest differs is refused, so frames made from another race,
older code or other settings never mix. compose.py reads the camera from that manifest.
--frames auto renders three stills: the intro, mid-race, and the moment the winner crosses.

Coordinates: 1 px of the 2D simulation is 1 cm here. x stays x, the simulation's downward
y becomes -z, the board's face is the y = 0 plane and everything stands out in front of it
(negative y), seen by a camera looking along +y.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import bmesh
import bpy
from mathutils import Matrix

S = 0.01            # metres per simulation pixel
DEPTH = 0.45        # how far rails, pegs and paddles stand out from the board (m)
VIEW_H = 1280       # simulation pixels the camera shows top to bottom, as the 2D video does
CAM_DIST = 20.0     # camera distance from the board face (m)
FONT = r"C:\Windows\Fonts\seguibl.ttf"


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("out_dir")
    ap.add_argument("--frames", default="all")
    ap.add_argument("--scale", type=int, default=100)
    ap.add_argument("--engine", choices=["eevee", "cycles"], default="eevee")
    ap.add_argument("--samples", type=int, default=0)
    args = ap.parse_args(argv)
    # Blender resolves a relative render path against the drive root, not the working folder,
    # so both paths are made absolute before Blender sees them
    args.json_path, args.out_dir = os.path.abspath(args.json_path), os.path.abspath(args.out_dir)
    return args


# ---------------------------------------------------------------- materials
def lin(srgb):
    """sRGB 0-255 -> linear RGBA, which is what Blender's colour inputs expect."""
    out = []
    for v in srgb:
        v /= 255
        out.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
    return (*out, 1.0)


def bsdf(mat):
    return next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")


def plain(name, srgb, rough=0.4, metal=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    b = bsdf(m)
    b.inputs["Base Color"].default_value = lin(srgb)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    return m


def banded(name, base, stripe, along, scale, cut, distortion=0.0, rough=0.5, coat=0.0, bump=0.0):
    """Base colour with wave bands of a second colour: wood grain, or the stripes on a marble.
    Uses object coordinates, so the pattern turns with the object (that is what shows a marble rolling)."""
    m = bpy.data.materials.new(name)
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = bsdf(m)
    coord = nodes.new("ShaderNodeTexCoord")
    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = along
    wave.inputs["Scale"].default_value = scale
    wave.inputs["Distortion"].default_value = distortion
    wave.inputs["Detail"].default_value = 3.0
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT" if cut else "LINEAR"
    ramp.color_ramp.elements[0].color = lin(base)
    ramp.color_ramp.elements[1].position = cut or 1.0
    ramp.color_ramp.elements[1].color = lin(stripe)
    links.new(coord.outputs["Object"], wave.inputs["Vector"])
    links.new(wave.outputs["Factor"], ramp.inputs["Factor"])
    links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    if bump:
        bn = nodes.new("ShaderNodeBump")
        bn.inputs["Strength"].default_value = bump
        links.new(wave.outputs["Factor"], bn.inputs["Height"])
        links.new(bn.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = coat
    return m


def grain(name, dark, light, rough=0.6, coat=0.0):
    """Long, low-contrast wood grain running down the board (noise stretched along z)."""
    m = bpy.data.materials.new(name)
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = bsdf(m)
    coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (6.0, 6.0, 0.25)
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.55
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = lin(dark)
    ramp.color_ramp.elements[1].position = 0.65
    ramp.color_ramp.elements[1].color = lin(light)
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.03
    links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    links.new(noise.outputs["Factor"], ramp.inputs["Factor"])
    links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    links.new(noise.outputs["Factor"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = coat
    return m


def sky_gradient(world, top, bottom, strength):
    """World light that is bright above and dark below: what the metal and the gloss reflect."""
    nodes, links = world.node_tree.nodes, world.node_tree.links
    bg = next(n for n in nodes if n.bl_idname == "ShaderNodeBackground")
    coord = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.4
    ramp.color_ramp.elements[0].color = lin(bottom)
    ramp.color_ramp.elements[1].position = 0.7
    ramp.color_ramp.elements[1].color = lin(top)
    links.new(coord.outputs["Generated"], sep.inputs["Vector"])
    links.new(sep.outputs["Z"], ramp.inputs["Factor"])
    links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength


# ---------------------------------------------------------------- meshes
def box_mesh(name, lx, ly, lz):
    hx, hy, hz = lx / 2, ly / 2, lz / 2
    verts = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
             (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    return me


def cylinder_mesh(name, radius, depth, segments=32):
    """Cylinder whose axis runs along y, centred on the origin."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=radius, radius2=radius, depth=depth)
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "X"))
    for f in bm.faces:
        f.smooth = abs(f.normal.y) < 0.5     # round sides, flat caps
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def sphere_mesh(name, radius):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=radius)
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def quads_mesh(name, rects, y):
    """Flat rectangles (x0, z0, x1, z1) in the plane at depth y, facing the camera."""
    verts, faces = [], []
    for x0, z0, x1, z1 in rects:
        i = len(verts)
        verts += [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)]
        faces.append((i, i + 1, i + 2, i + 3))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    return me


def add(name, mesh, loc, rot=(0.0, 0.0, 0.0), mat=None):
    if mat is not None and not mesh.materials:
        mesh.materials.append(mat)
    ob = bpy.data.objects.new(name, mesh)
    ob.location = loc
    ob.rotation_euler = rot
    bpy.context.scene.collection.objects.link(ob)
    return ob


def plank(name, ax, ay, bx, by, w, mat, depth=DEPTH):
    """A box along a simulation segment, as thick as the physics capsule, long enough to cover its round ends."""
    length = math.hypot(bx - ax, by - ay) * S + w * S
    me = box_mesh(name, length, depth, w * S)
    angle = math.atan2(by - ay, bx - ax)
    return add(name, me, ((ax + bx) / 2 * S, -depth / 2, -(ay + by) / 2 * S), (0.0, angle, 0.0), mat)


# ---------------------------------------------------------------- scene
def build(race):
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    scene = bpy.context.scene
    track = race["track"]
    width_px, _ = race["canvas"]
    course = race["course_h"]

    # dark, quiet walnut so the marbles carry the colour; light maple rails and paddles;
    # paddles are not painted yellow, so the yellow marble never blends into them
    # no clear coat on the wood: a glossy board mirrors the light panel as a bright square
    board_mat = grain("board", (42, 29, 22), (52, 36, 27), rough=0.65)
    rail_mat = banded("rail", (190, 142, 88), (222, 180, 122), "Z", 9.0, 0.0, distortion=4.0, rough=0.55)
    # brass pins, as on wooden boards; satin rather than polished, or each flat cap mirrors whatever
    # part of the sky is above it and the pins fade from gold to white towards the top of the frame
    peg_mat = plain("peg", (235, 179, 92), rough=0.42, metal=1.0)
    bumper_mat = plain("bumper", (255, 90, 170), rough=0.25, coat=0.6)
    ring_mat = plain("bumper_ring", (40, 30, 70), rough=0.45)
    paddle_mat = rail_mat
    hub_mat = plain("hub", (60, 45, 20), rough=0.4, metal=0.5)
    gate_mat = plain("gate", (255, 120, 120), rough=0.3, coat=0.5)
    label_mat = plain("label", (120, 95, 72), rough=0.75)   # quiet inlay, lighter than the board

    # backboard, a metre wider and taller than the course at every edge so no edge ever shows
    board = box_mesh("board", width_px * S + 1.0, 0.1, course * S + 2.0)
    add("board", board, (width_px * S / 2, 0.05, -(course * S) / 2), mat=board_mat)

    for i, (ax, ay, bx, by, w) in enumerate(track["segments"]):
        plank(f"rail{i}", ax, ay, bx, by, w, rail_mat)

    peg_meshes = {}
    for x, y, r in track["pegs"]:
        if r not in peg_meshes:
            peg_meshes[r] = cylinder_mesh(f"peg{r}", r * S, DEPTH, 20)
        add("peg", peg_meshes[r], (x * S, -DEPTH / 2, -y * S), mat=peg_mat)

    for x, y, r in track["bumpers"]:
        add("bumper", cylinder_mesh("bumper", r * S, DEPTH), (x * S, -DEPTH / 2, -y * S), mat=bumper_mat)
        add("bumper_ring", cylinder_mesh("ring", (r - 7) * S, 0.006), (x * S, -DEPTH - 0.003, -y * S), mat=ring_mat)
        add("bumper_dot", cylinder_mesh("dot", (r - 16) * S, 0.006), (x * S, -DEPTH - 0.006, -y * S), mat=bumper_mat)

    paddles = []
    for cx, cy, hl, w in track["paddles"]:
        me = box_mesh("paddle", 2 * hl * S, DEPTH * 0.85, w * S)
        paddles.append(add("paddle", me, (cx * S, -DEPTH * 0.85 / 2, -cy * S), mat=paddle_mat))
        add("hub", cylinder_mesh("hub", 0.09, DEPTH + 0.06), (cx * S, -(DEPTH + 0.06) / 2, -cy * S), mat=hub_mat)

    gx0, gy0, gx1, gy1, gw = track["gate"]
    gate = plank("gate", gx0, gy0, gx1, gy1, gw, gate_mat)

    # finish line: two rows of 16 px squares, as in the 2D version
    fy = race["finish_y"]
    rects = ([], [])
    for row in range(2):
        for i, x in enumerate(range(26, 694, 16)):
            y0 = fy - 16 + row * 16
            rects[(i + row) % 2].append((x * S, -(y0 + 16) * S, (x + min(16, 694 - x)) * S, -y0 * S))
    add("finish_white", quads_mesh("finish_white", rects[0], -0.004), (0, 0, 0), mat=plain("white", (240, 240, 240), 0.5))
    add("finish_black", quads_mesh("finish_black", rects[1], -0.004), (0, 0, 0), mat=plain("black", (20, 20, 24), 0.5))

    font = bpy.data.fonts.load(FONT) if os.path.exists(FONT) else None
    labels = []
    for y, text in track["section_labels"]:
        cu = bpy.data.curves.new("label", "FONT")
        cu.body = text
        cu.size = 0.46
        cu.align_x, cu.align_y = "CENTER", "CENTER"
        if font:
            cu.font = font
        cu.materials.append(label_mat)
        ob = bpy.data.objects.new("label", cu)
        ob.location = (width_px * S / 2, -0.003, -y * S)
        ob.rotation_euler = (math.pi / 2, 0.0, 0.0)
        scene.collection.objects.link(ob)
        labels.append((ob, y))

    marbles = []
    radius = race["marble_radius"] * S
    for mm in race["marbles"]:
        # the 2D palette (proven on phones), a thin stripe of the same hue half-way to white so the
        # roll still shows without washing the colour out, and a little self-glow of that colour
        col = tuple(mm["color"])
        stripe = tuple((c + 255) // 2 for c in col)
        mat = banded("marble_" + mm["name"], col, stripe, "X", 1.6, 0.96, rough=0.08, coat=1.0)
        mat_b = bsdf(mat)
        mat_b.inputs["Coat Roughness"].default_value = 0.03
        mat_b.inputs["Emission Color"].default_value = lin(col)
        mat_b.inputs["Emission Strength"].default_value = 0.5
        marbles.append(add("marble_" + mm["name"], sphere_mesh("marble", radius), (0, -radius, 0), mat=mat))

    cam_data = bpy.data.cameras.new("cam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = 2 * math.atan(VIEW_H * S / 2 / CAM_DIST)
    cam_data.clip_end = 300
    cam = bpy.data.objects.new("cam", cam_data)
    cam.rotation_euler = (math.pi / 2, 0.0, 0.0)
    cam.location = (width_px * S / 2, -CAM_DIST, 0.0)
    scene.collection.objects.link(cam)
    scene.camera = cam

    # key light only ~15 degrees off the camera axis, so shadows stay short and soft
    key = bpy.data.objects.new("key", bpy.data.lights.new("key", "SUN"))
    key.data.energy = 2.4
    key.data.angle = math.radians(6)
    key.rotation_euler = (math.radians(75), 0.0, math.radians(-12))
    fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", "SUN"))
    fill.data.energy = 0.6
    fill.data.use_shadow = False
    fill.rotation_euler = (math.radians(60), 0.0, math.radians(35))
    # a soft panel above the camera that travels with it: a clear highlight on every pin and marble
    panel = bpy.data.objects.new("panel", bpy.data.lights.new("panel", "AREA"))
    panel.data.size = 5.0
    panel.data.energy = 1200.0
    panel.data.specular_factor = 0.5   # brighter than this blows the brass caps at the top of the frame to white
    panel.rotation_euler = (math.radians(60), 0.0, 0.0)
    for light in (key, fill, panel):
        scene.collection.objects.link(light)
    # the world is never seen behind the board; it is the ambient light and what metal and gloss reflect
    world = scene.world or bpy.data.worlds.new("world")
    scene.world = world
    sky_gradient(world, top=(170, 178, 196), bottom=(30, 30, 36), strength=0.6)
    scene.view_settings.view_transform = "Standard"   # AgX desaturates the marbles

    return {"marbles": marbles, "paddles": paddles, "gate": gate, "cam": cam, "panel": panel,
            "labels": labels, "radius": radius}


def pose(race, objs, f):
    fr = race["frames"][f]
    for ob, (x, y, angle) in zip(objs["marbles"], fr["marbles"]):
        ob.location = (x * S, -objs["radius"], -y * S)
        ob.rotation_euler = (0.0, angle, 0.0)
    for ob, angle in zip(objs["paddles"], fr["paddles"]):
        ob.rotation_euler = (0.0, angle, 0.0)
    objs["gate"].hide_render = f >= race["gate_open_frame"]
    for ob, y in objs["labels"]:
        # as race2d.py does: no section name under the intro's title band (2D rows 400-690)
        ob.hide_render = f < race["gate_open_frame"] and 400 < y - fr["cam"] < 690
    objs["cam"].location.z = -(fr["cam"] + VIEW_H / 2) * S
    cx, _, cz = objs["cam"].location
    # high enough that its mirror image on the board falls above the top of the frame
    objs["panel"].location = (cx, -12.0, cz + 12.0)


def setup_render(args):
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = 1080, 1920
    scene.render.resolution_percentage = args.scale
    scene.render.image_settings.media_type = "IMAGE"   # 5.x: must be set before file_format
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    if args.engine == "eevee":
        scene.render.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = args.samples or 32
        scene.eevee.use_raytracing = True
        scene.eevee.use_shadows = True
    else:
        scene.render.engine = "CYCLES"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "OPTIX"
        if not any(d.use for d in prefs.devices):
            print("WARNING: no OptiX device found; Cycles will quietly fall back to the CPU", flush=True)
        scene.cycles.device = "GPU"
        scene.cycles.samples = args.samples or 64
        scene.cycles.use_denoising = True


def pick_frames(race, spec):
    """Frame numbers in the spec count from 1 like the file names; returns 0-based indices."""
    n = len(race["frames"])
    if spec == "all":
        return list(range(n))
    if spec == "auto":
        go, over = race["gate_open_frame"], race["race_over_frame"]
        first_finish = next((f for f, fr in enumerate(race["frames"]) if fr["finished"] > 0), over)
        return [40, go + (over - go) // 2, first_finish]
    picked = []
    for part in spec.split(","):   # e.g. "331-450,501"
        lo, _, hi = part.partition("-")
        picked += [f - 1 for f in range(int(lo), int(hi or lo) + 1) if 1 <= f <= n]
    return picked


def manifest(args, race_bytes, race):
    """What the frames in a folder depend on; resuming into a folder made differently is refused."""
    with open(__file__, "rb") as fh:
        script = fh.read()
    return {
        "json_sha256": hashlib.sha256(race_bytes).hexdigest(),
        "script_sha256": hashlib.sha256(script).hexdigest(),
        "blender": bpy.app.version_string,
        "engine": args.engine,
        "scale": args.scale,
        "samples": args.samples,
        "camera": {"metres_per_px": S, "distance": CAM_DIST, "view_h_px": VIEW_H,
                   "marble_y": -race["marble_radius"] * S, "width": 1080, "height": 1920},
    }


def write_json(path, data):
    with open(path + ".part", "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    os.replace(path + ".part", path)


def main():
    args = parse_args()
    with open(args.json_path, "rb") as fh:
        race_bytes = fh.read()
    race = json.loads(race_bytes)
    os.makedirs(args.out_dir, exist_ok=True)
    wanted = manifest(args, race_bytes, race)
    mpath = os.path.join(args.out_dir, "manifest.json")
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as fh:
            if json.load(fh) != wanted:
                sys.exit(f"{args.out_dir} holds frames made from another race, other code or other settings; "
                         "render into a new folder")
    else:
        write_json(mpath, wanted)
    objs = build(race)
    setup_render(args)
    scene = bpy.context.scene
    timings = {}
    for f in pick_frames(race, args.frames):
        final = os.path.join(args.out_dir, f"{f + 1:04d}.png")
        if os.path.exists(final) and os.path.getsize(final) > 0:
            continue
        part = os.path.join(args.out_dir, f"{f + 1:04d}.part.png")
        pose(race, objs, f)
        scene.render.filepath = part
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        os.replace(part, final)
        timings[f + 1] = round(time.time() - t0, 2)
        print(f"FRAME {f + 1} {timings[f + 1]}s", flush=True)
    path = os.path.join(args.out_dir, "timing.json")
    try:
        with open(path, encoding="utf-8") as fh:
            old = json.load(fh)
    except (OSError, ValueError):
        old = {}
    old.update({str(k): v for k, v in timings.items()})
    write_json(path, old)


main()
