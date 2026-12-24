"""One command, one new race: simulate, render in 3D, overlay, mux.

Usage: python make3d.py SEED [--teaser] [--countries | --songs]
--teaser is passed to compose.py: the first second shows the race's busiest second.
--countries is passed to race_sim.py and compose.py: each marble becomes a country with its flag,
and the files get their own names (data/race_<seed>_countries.json, renders/final_<seed>_countries.mp4),
so the plain race with the same number is left alone. The flag images are checked before rendering.
--songs likewise makes a song race: 5 marbles, each a song shown by title and artist, in files of
their own (data/race_<seed>_songs.json, renders/final_<seed>_songs.mp4, kept under 9.5 MB).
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
import json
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
    options = [a for a in sys.argv[1:] if a.startswith("--")]
    try:
        (seed,) = [int(a) for a in sys.argv[1:] if not a.startswith("--")]
    except ValueError:   # no number, more than one, or a word where the number goes
        sys.exit("usage: python make3d.py SEED [--teaser] [--countries | --songs]")
    if any(a not in ("--teaser", "--countries", "--songs") for a in options):   # a typo would otherwise quietly make a different video
        sys.exit(f"unknown option in {options}: the options are --teaser, --countries and --songs")
    teaser = [a for a in options if a == "--teaser"]   # for compose.py
    countries = [a for a in options if a == "--countries"]   # for race_sim.py and compose.py
    songs = [a for a in options if a == "--songs"]           # likewise
    if countries and songs:
        sys.exit("--countries and --songs can't be used together: a race is either countries or songs")
    subprocess.run([sys.executable, os.path.join(ROOT, "race_sim.py"), str(seed)] + countries + songs, check=True)
    json_path = os.path.join(ROOT, "data", f"race_{seed}" + ("_countries" if countries else "_songs" if songs else "")
                             + ".json")
    with open(json_path, "rb") as fh:
        race_bytes = fh.read()
    if countries:   # a missing flag would otherwise only show up after the whole render
        missing = sorted({m["flag"] for m in json.loads(race_bytes)["marbles"]
                          if not os.path.exists(os.path.join(ROOT, "flags", m["flag"] + ".png"))})
        if missing:
            sys.exit("flag images missing: " + ", ".join(f"flags/{c}.png" for c in missing))
    blender = find_blender()
    script = os.path.join(ROOT, "build_and_render.py")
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
    subprocess.run([sys.executable, os.path.join(ROOT, "compose.py"), str(seed), frames_dir] + teaser + countries
                   + songs, check=True)


if __name__ == "__main__":
    main()
