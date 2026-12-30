"""One command, one new race in real 3D: simulate, render, make the sound, draw the graphics.

Usage: python real3d/make_real3d.py SEED
Blender's rigid bodies run the race on a course that is built from the number (sim3d.py). A race that fails
a health check is not used: the next layout for the same number is tried. Then Blender renders every frame
(render3d.py, picking up where an interrupted run stopped), audio3d.py makes the sound from the hits of the
race, and compose3d.py draws the countdown, the standings and the winner and writes
renders/real3d_<seed>.mp4. Frames go to frames/real3d_<seed>/<key>, where the key hashes the race, the code
that draws it and the Blender build: change any of them and the race renders into a fresh folder.
Blender is found the same way as in make3d.py.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from make3d import LOG_PREFIX, find_blender, render_key   # noqa: E402

ATTEMPTS = 5
UNHEALTHY = 3                               # sim3d.py's exit code for a race that failed a health check
DRAWING = ("render3d.py", "scene3d.py", "materials3d.py", "stage3d.py")


def blender_lines(blender, script, args):
    """Run a script in Blender and hand out what it prints; afterwards the exit code is in .code."""
    proc = subprocess.Popen([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P",
                             os.path.join(HERE, script), "--"] + args,
                            stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        yield LOG_PREFIX.sub("", line).rstrip()
    blender_lines.code = proc.wait()


def simulate(blender, seed):
    path = os.path.join(ROOT, "data", f"real3d_{seed}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(ATTEMPTS):
        log = list(blender_lines(blender, "sim3d.py", [str(seed), str(attempt), "--out", path]))
        if blender_lines.code == 0:
            return path
        if blender_lines.code != UNHEALTHY:
            print("\n".join(log))
            sys.exit(f"the simulation failed (exit {blender_lines.code})")
        with open(path, encoding="utf-8") as fh:
            print(f"layout {attempt} not used: {json.load(fh)['health']['problems']}", flush=True)
    sys.exit(f"none of {ATTEMPTS} layouts for {seed} gave a healthy race; use another number")


def render(blender, path, seed):
    with open(path, "rb") as fh:
        parts = [fh.read()]
    total = len(json.loads(parts[0])["frames"])
    for name in DRAWING:
        with open(os.path.join(HERE, name), "rb") as fh:
            parts.append(fh.read())
    folder = os.path.join(ROOT, "frames", f"real3d_{seed}", render_key(*parts, blender.encode()))
    done, t0 = 0, time.time()
    for msg in blender_lines(blender, "render3d.py", [path, folder]):
        if msg.startswith("FRAME "):
            done += 1
            if done % 100 == 0:
                print(f"rendered {done} new frames, {(time.time() - t0) / done:.2f} s each", flush=True)
        elif msg and not msg.startswith(("Fra:", "Saved:", " Time:", "Time:")):
            print(msg, flush=True)          # Blender's own messages, warnings and tracebacks
    if blender_lines.code:
        sys.exit(f"Blender failed (exit {blender_lines.code})")
    print(f"rendered {done} new frames; all {total} are in {folder}", flush=True)
    return folder


def main():
    sys.stdout.reconfigure(errors="backslashreplace")   # Blender may print what a redirected console cannot encode
    try:
        (seed,) = [int(a) for a in sys.argv[1:]]
    except ValueError:                      # no number, more than one, or a word where the number goes
        sys.exit("usage: python real3d/make_real3d.py SEED")
    blender = find_blender()
    path = simulate(blender, seed)
    folder = render(blender, path, seed)
    subprocess.run([sys.executable, os.path.join(HERE, "audio3d.py"), path], check=True)
    subprocess.run([sys.executable, os.path.join(HERE, "compose3d.py"), path, folder,
                    os.path.join(ROOT, "renders", f"real3d_{seed}.mp4")], check=True)


if __name__ == "__main__":
    main()
