"""Check that race_sim.py reproduces race.py exactly.

Usage: python checks/sim_matches_race.py [--sim path/to/race_sim.py] [seed ...]
For each seed, runs the unmodified race.py in a child process with ffmpeg
stubbed out and records the state it draws on every frame, runs race_sim.py
for the same seed, then requires identical frames, audio events, final order
and WAV bytes. Exits with 1 on any mismatch.
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_reference(seed, out_dir):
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

    path = os.path.join(ROOT, "race.py")
    g = {"__name__": "__main__", "__file__": path}
    snaps = []

    def record(surface, fmt):
        snaps.append({
            "marbles": [[m["body"].position.x, m["body"].position.y, m["body"].angle] for m in g["marbles"]],
            "paddles": [pb.angle for (pb, _, _) in g["paddles"]],
            "paddle_ends": [[*pb.local_to_world((-hl, 0)), *pb.local_to_world((hl, 0))]
                            for (pb, hl, _) in g["paddles"]],
            "cam": g["cam"],
            "order": g["standings"](g["finished"]),
            "finished": len(g["finished"]),
        })
        return b""

    pygame.image.tobytes = record
    subprocess.Popen = NullPopen
    subprocess.run = lambda *args, **kwargs: None
    os.remove = lambda p: None
    sys.argv = [path, str(seed), os.path.join(out_dir, "ref.mp4")]
    with open(path, encoding="utf-8") as f:
        exec(compile(f.read(), path, "exec"), g)
    with open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8") as f:
        json.dump({"frames": snaps, "events": [list(e) for e in g["events"]],
                   "final_order": g["final_order"]}, f)


def compare(seed, tmp):
    with open(os.path.join(tmp, "ref.json"), encoding="utf-8") as f:
        ref = json.load(f)
    with open(os.path.join(tmp, f"race_{seed}_classic.json"), encoding="utf-8") as f:
        sim = json.load(f)
    problems = []
    if len(ref["frames"]) != len(sim["frames"]):
        problems.append(f"frame count {len(ref['frames'])} vs {len(sim['frames'])}")
    for i, (a, b) in enumerate(zip(ref["frames"], sim["frames"])):
        diff = [k for k in a if a[k] != b.get(k)]
        if diff:
            problems.append(f"first mismatch at frame {i}: {', '.join(diff)}")
            break
    if ref["events"] != sim["events"]:
        problems.append(f"audio events differ ({len(ref['events'])} vs {len(sim['events'])})")
    if ref["final_order"] != sim["final_order"]:
        problems.append(f"final order {ref['final_order']} vs {sim['final_order']}")
    with open(os.path.join(tmp, f"_audio_{seed}.wav"), "rb") as f:
        ref_wav = f.read()
    with open(os.path.join(tmp, f"race_{seed}_classic.wav"), "rb") as f:
        sim_wav = f.read()
    if ref_wav != sim_wav:
        problems.append("WAV bytes differ")
    return problems


def main():
    if sys.argv[1:2] == ["--ref"]:
        run_reference(int(sys.argv[2]), sys.argv[3])
        return 0
    args = sys.argv[1:]
    sim = os.path.join(ROOT, "race_sim.py")
    if args[:1] == ["--sim"]:
        sim, args = os.path.abspath(args[1]), args[2:]
    seeds = [int(s) for s in args] or [7]
    failed = 0
    for seed in seeds:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, os.path.abspath(__file__), "--ref", str(seed), tmp],
                           check=True, stdout=subprocess.DEVNULL)
            subprocess.run([sys.executable, sim, str(seed), tmp, "--classic"], check=True, stdout=subprocess.DEVNULL)
            problems = compare(seed, tmp)
        if problems:
            failed += 1
            print(f"seed {seed}: MISMATCH - " + "; ".join(problems))
        else:
            print(f"seed {seed}: identical")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
