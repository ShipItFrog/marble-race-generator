"""One command, one new race: simulate, render in 3D, overlay, mux.

Usage: python make3d.py SEED [--teaser]
--teaser is passed to compose.py: the first second shows the race's busiest second.
Runs race_sim.py (physics -> data/race_<seed>.json + .wav), Blender with build_and_render.py
(every frame, picking up where an interrupted run stopped), then compose.py ->
renders/final_<seed>.mp4. Frames go to frames/<seed>/<key>, where the key hashes the race
JSON, build_and_render.py itself, the Blender build and the render settings: change any of
them and the race renders into a fresh folder instead of reusing frames made the old way.
Blender is taken from the BLENDER environment variable, or the newest portable install under
%LOCALAPPDATA%\\Programs\\Blender.
"""
import glob
import hashlib
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
RENDER_ARGS = ["--frames", "all", "--scale", "100", "--engine", "eevee"]
LOG_PREFIX = re.compile(r"^\d+:\d\d\.\d+\s+\S+\s+\| ")   # Blender 5 logs as "00:02.844  render   | Saved: ..."


def find_blender():
    if os.environ.get("BLENDER"):
        return os.environ["BLENDER"]
    found = glob.glob(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Blender",
                                   "blender-*-windows-x64", "blender.exe"))
    if not found:
        sys.exit("Blender not found: set BLENDER to blender.exe")

    def version(path):   # numeric, so 5.10 sorts after 5.9
        m = re.search(r"blender-(\d+)\.(\d+)\.(\d+)", path)
        return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)

    return max(found, key=version)


def render_key(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()[:10]


def main():
    seed = int(sys.argv[1])
    flags = sys.argv[2:]
    if any(a != "--teaser" for a in flags):   # a typo would otherwise quietly replace a teaser video with a plain one
        sys.exit(f"unknown option in {flags}: the only option is --teaser")
    subprocess.run([sys.executable, os.path.join(ROOT, "race_sim.py"), str(seed)], check=True)
    blender = find_blender()
    json_path = os.path.join(ROOT, "data", f"race_{seed}.json")
    script = os.path.join(ROOT, "build_and_render.py")
    with open(json_path, "rb") as fh:
        race_bytes = fh.read()
    with open(script, "rb") as fh:
        script_bytes = fh.read()
    frames_dir = os.path.join(ROOT, "frames", str(seed),
                              render_key(race_bytes, script_bytes, blender.encode(), " ".join(RENDER_ARGS).encode()))
    # without --python-exit-code Blender reports success even when the script raised
    proc = subprocess.Popen([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", script,
                             "--", json_path, frames_dir] + RENDER_ARGS,
                            stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    done = 0
    for line in proc.stdout:
        msg = LOG_PREFIX.sub("", line)
        if msg.startswith("FRAME "):
            done += 1
            if done % 100 == 0:
                print(f"rendered {done} new frames", flush=True)
        elif msg.strip() and not msg.startswith(("Fra:", "Saved:", " Time:", "Time:")):
            print(line.rstrip(), flush=True)   # Blender's own messages, warnings and tracebacks
    if proc.wait():
        sys.exit(f"Blender failed (exit {proc.returncode})")
    print(f"rendered {done} new frames in {frames_dir}", flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "compose.py"), str(seed), frames_dir] + flags, check=True)


if __name__ == "__main__":
    main()
