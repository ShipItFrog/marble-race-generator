"""Check that race2d.py --classic draws exactly what race.py draws.

Usage: python checks/render2d_matches_race.py [--new path/to/race2d.py] [seed ...]
Runs race.py and race2d.py --classic in child processes with ffmpeg stubbed
out, hashes every frame each of them hands to ffmpeg, and requires the two
hash lists to be identical. Exits with 1 on any mismatch.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def record(source, as_file, seed, out_json, extra):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    import pygame

    class NullPipe:
        def write(self, data):
            pass

        def close(self):
            pass

    class NullPopen:
        def __init__(self, *args, **kwargs):
            self.stdin = NullPipe()

        def wait(self):
            return 0

    real_popen = subprocess.Popen

    def popen(args, *rest, **kwargs):
        # only ffmpeg is stubbed; race2d.py still has to run race_sim.py for real
        if args and args[0] == "ffmpeg":
            return NullPopen()
        return real_popen(args, *rest, **kwargs)

    real_tobytes = pygame.image.tobytes
    hashes = []

    def hashed(surface, fmt):
        hashes.append(hashlib.md5(real_tobytes(surface, fmt)).hexdigest())
        return b""

    pygame.image.tobytes = hashed
    subprocess.Popen = popen
    if os.path.basename(as_file) == "race.py":
        subprocess.run = lambda *args, **kwargs: None   # race.py's final mux
        os.remove = lambda p: None
    sys.argv = [as_file, str(seed), os.path.join(os.path.dirname(out_json), "out.mp4")] + extra
    with open(source, encoding="utf-8") as f:
        exec(compile(f.read(), as_file, "exec"), {"__name__": "__main__", "__file__": as_file})
    with open(out_json, "w") as f:
        json.dump(hashes, f)


def main():
    if sys.argv[1:2] == ["--record"]:
        source, as_file, seed, out_json = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
        extra = ["--classic"] if os.path.basename(as_file) == "race2d.py" else []
        record(source, as_file, seed, out_json, extra)
        return 0
    args = sys.argv[1:]
    new = os.path.join(ROOT, "race2d.py")
    if args[:1] == ["--new"]:
        new, args = os.path.abspath(args[1]), args[2:]
    seeds = [int(s) for s in args] or [7]
    failed = 0
    for seed in seeds:
        with tempfile.TemporaryDirectory() as tmp:
            runs = [(os.path.join(ROOT, "race.py"), os.path.join(ROOT, "race.py"), "ref.json"),
                    (new, os.path.join(ROOT, "race2d.py"), "new.json")]
            for source, as_file, name in runs:
                subprocess.run([sys.executable, os.path.abspath(__file__), "--record", source, as_file,
                                str(seed), os.path.join(tmp, name)], check=True, stdout=subprocess.DEVNULL)
            with open(os.path.join(tmp, "ref.json")) as f:
                ref = json.load(f)
            with open(os.path.join(tmp, "new.json")) as f:
                got = json.load(f)
        if ref == got:
            print(f"seed {seed}: identical ({len(ref)} frames)")
        else:
            failed += 1
            first = next((i for i, (a, b) in enumerate(zip(ref, got)) if a != b), min(len(ref), len(got)))
            print(f"seed {seed}: MISMATCH - {len(ref)} vs {len(got)} frames, first differing frame {first}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
