"""Render the frames of a sim3d.py race JSON, in Blender.

  blender -b --factory-startup --python-exit-code 1 -P real3d/render3d.py -- RACE_JSON OUT_DIR
      [--frames all|auto|41,301|331-450] [--scale 100] [--samples N] [--overview FRAME]

Rebuilds the stored track, puts it into the room of stage3d.py and moves the marbles and the camera as the
JSON says, one key per frame; no physics runs here. Frames are numbered from 1 like the NNNN.png names,
existing frames are skipped, each PNG is written under a temporary name and renamed when complete, and
the folder's manifest.json (fingerprints of the race JSON and of the four files that draw a frame,
Blender, render settings) must match or the render is refused. With --frames all, the default, every
marble is then photographed alone (marble_0.png ...) for the results.
--frames auto: the intro, the moment most marbles are in the funnel, and the first finish.
--overview FRAME: that frame from a fixed high camera that shows the whole tower (overview_NNNN.png).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import bpy
from mathutils import Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import materials3d   # noqa: E402
import scene3d   # noqa: E402
import stage3d   # noqa: E402

SHUTTER = 0.4                    # how long the shutter is open, in frames: fast movements leave a short streak


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("out_dir")
    ap.add_argument("--frames", default="all")
    ap.add_argument("--scale", type=int, default=100)
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--overview", type=int, default=None)
    args = ap.parse_args(argv)
    # Blender would take a relative path from the root of the drive, not from the working folder
    args.out_dir = os.path.abspath(args.out_dir)
    return args


def code_sha():
    """Fingerprint of the code that draws a frame (the physics is in the race JSON's own hash)."""
    h = hashlib.sha256()
    for name in ("render3d.py", "scene3d.py", "materials3d.py", "stage3d.py"):
        h.update(name.encode())
        with open(os.path.join(HERE, name), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def bevel(ob, width=0.007):
    """Round the edges of a wooden box a little, so they catch the light. Only for the picture: the
    simulation never sees it."""
    for poly in ob.data.polygons:
        poly.use_smooth = True
    mod = ob.modifiers.new("bevel", "BEVEL")
    mod.width, mod.segments, mod.harden_normals = width, 2, True


def build(race):
    scene3d.clear()
    scene = bpy.context.scene
    names = [m["name"] for m in race["marbles"]]
    mats = materials3d.make([(m["name"], tuple(m["color"])) for m in race["marbles"]])
    parts = [{**p, **{k: materials3d.name_for(p, p[k]) for k in ("mat", "mat2") if k in p}}
             for p in race["track"]["parts"]]
    for part, ob in zip(parts, scene3d.build_parts(parts, mats)):
        if part["kind"] == "box" and min(part["size"]) > 0.015:
            bevel(ob)
    balls = scene3d.marbles(names, race["marble_radius_m"], race["track"]["starts"], mats)
    cam_data = bpy.data.cameras.new("cam")
    cam_data.sensor_fit = race["camera"]["sensor_fit"]
    cam_data.angle_y = race["camera"]["angle_y"]
    cam_data.clip_end = 200
    cam = bpy.data.objects.new("cam", cam_data)
    cam.rotation_mode = "QUATERNION"
    scene.collection.objects.link(cam)
    scene.camera = cam
    return balls, cam, stage3d.build(scene, race)


def animate(ob, poses):
    """One key per frame: the renderer has to know how things move while the shutter is open. A quaternion
    and its negative are the same turn: the nearer one is used."""
    last = None
    for f, pose in enumerate(poses):
        q = Quaternion(pose[3:])
        if last is not None and q.dot(last) < 0:
            q.negate()
        last = q
        ob.location, ob.rotation_quaternion = pose[:3], q
        ob.keyframe_insert("location", frame=f + 1)
        ob.keyframe_insert("rotation_quaternion", frame=f + 1)


def overview_camera(race):
    """Fixed, higher and further back than the race camera: the whole tower in one picture."""
    mods = race["track"]["modules"]
    top = mods[0]["c"][2]
    bottom = mods[-1]["H"] - mods[-1]["ly"] * mods[-1]["tan"]
    target = Vector((0.0, -0.4, (top + bottom) / 2))
    pitch = math.radians(30)
    loc = target + 16.0 * Vector((0.0, -math.cos(pitch), math.sin(pitch)))
    return loc, (target - loc).to_track_quat("-Z", "Y")


def go_to(race, cam, state, f):
    bpy.context.scene.frame_set(f + 1)            # moves the marbles, the camera and the start gate
    stage3d.pose(state, cam, race["frames"][f])


def portraits(race, balls, cam, state, out_dir):
    """Every marble alone on a transparent ground, filling the picture, as it lies at the start: marble_0.png ...
    in the order of the race file. compose3d.py shows them with the results. Call it last: it takes the scene apart."""
    scene, away = bpy.context.scene, 2.5
    go_to(race, cam, state, 0)
    eye = cam.location.copy()
    for ob in scene.objects:
        ob.hide_render = ob.type != "LIGHT"
    cam.animation_data_clear()
    cam.data.dof.use_dof = False
    cam.data.sensor_fit, cam.data.angle = "AUTO", 2 * math.asin(1.02 * race["marble_radius_m"] / away)
    r = scene.render
    r.resolution_x = r.resolution_y = 400
    r.use_motion_blur, r.film_transparent, r.image_settings.color_mode = False, True, "RGBA"
    for k, ob in enumerate(balls):
        final, part = (os.path.join(out_dir, f"marble_{k}{end}") for end in (".png", ".part.png"))
        if is_whole(final):
            continue
        view = (eye - ob.location).normalized()
        cam.location, cam.rotation_quaternion = ob.location + away * view, view.to_track_quat("Z", "Y")
        ob.hide_render = False
        r.filepath = part
        bpy.ops.render.render(write_still=True)
        ob.hide_render = True
        os.replace(part, final)


def is_whole(path):
    """Whether this PNG is there and complete. After a power cut a file can have its name but not its data."""
    try:
        with open(path, "rb") as fh:
            fh.seek(-8, os.SEEK_END)
            return fh.read() == b"IEND\xaeB`\x82"
    except OSError:
        return False


def pick_frames(race, spec):
    n = len(race["frames"])
    if spec == "all":
        return list(range(n))
    if spec == "auto":
        go, over = race["gate_open_frame"], race["race_over_frame"]
        fun = next(m for m in race["track"]["modules"] if m["type"] == "funnel")
        busy = max(range(go, over), key=lambda f: (sum(fun["s0"] <= s <= fun["s0"] + fun["len"]
                                                       for s in race["frames"][f]["s"]), -f))
        first = next((f for f, fr in enumerate(race["frames"]) if fr["finished"] > 0), over)
        return [40, busy, first]
    picked = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        picked += [f - 1 for f in range(int(lo), int(hi or lo) + 1) if 1 <= f <= n]
    return picked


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
    wanted = {"json_sha256": hashlib.sha256(race_bytes).hexdigest(), "code_sha256": code_sha(),
              "blender": bpy.app.version_string, "engine": "eevee", "scale": args.scale,
              "samples": args.samples, "camera": race["camera"]}
    mpath = os.path.join(args.out_dir, "manifest.json")
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as fh:
            if json.load(fh) != wanted:
                sys.exit(f"{args.out_dir} holds frames made from another race, other code or other settings; "
                         "render into a new folder")
    else:
        write_json(mpath, wanted)
    balls, cam, state = build(race)
    scene = bpy.context.scene
    stage3d.setup_render(scene, args.scale, args.samples)
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter, scene.render.motion_blur_position = SHUTTER, "CENTER"
    for k, ob in enumerate(balls):
        animate(ob, [fr["p"][k] for fr in race["frames"]])
    if args.overview is not None:
        f = args.overview - 1
        cam.location, cam.rotation_quaternion = overview_camera(race)
        go_to(race, cam, state, f)
        cam.data.dof.use_dof = False              # the lens is set for the race camera
        scene.render.filepath = os.path.join(args.out_dir, f"overview_{f + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"OVERVIEW {f + 1}", flush=True)
        return
    animate(cam, [fr["cam"] for fr in race["frames"]])
    timings = {}
    for f in pick_frames(race, args.frames):
        final = os.path.join(args.out_dir, f"{f + 1:04d}.png")
        if is_whole(final):
            continue
        part = os.path.join(args.out_dir, f"{f + 1:04d}.part.png")
        go_to(race, cam, state, f)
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
    if args.frames == "all":
        portraits(race, balls, cam, state, args.out_dir)


main()
