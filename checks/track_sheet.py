"""Draw several seeds' tracks side by side, for a quick look at what the generator builds.

Usage: python checks/track_sheet.py out.png seed [seed ...]
"""
import json
import os
import subprocess
import sys
import tempfile

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import pygame

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCALE = 0.22


def main():
    out, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]]
    races = []
    with tempfile.TemporaryDirectory() as tmp:
        for s in seeds:
            subprocess.run([sys.executable, os.path.join(ROOT, "race_sim.py"), str(s), tmp],
                           check=True, stdout=subprocess.DEVNULL)
            with open(os.path.join(tmp, f"race_{s}.json"), encoding="utf-8") as f:
                races.append(json.load(f))
    pygame.init()
    col_w = int(720 * SCALE) + 16
    sheet = pygame.Surface((col_w * len(races), int(max(r["course_h"] for r in races) * SCALE) + 40))
    sheet.fill((16, 20, 36))
    small = pygame.font.Font(None, 18)
    for n, race in enumerate(races):
        ox, oy = n * col_w + 8, 30

        def p(x, y):
            return (ox + x * SCALE, oy + y * SCALE)

        tr = race["track"]
        for ax, ay, bx, by, w in tr["segments"]:
            pygame.draw.line(sheet, (205, 214, 235), p(ax, ay), p(bx, by), max(1, round(w * SCALE)))
        for x, y, r in tr["pegs"]:
            pygame.draw.circle(sheet, (150, 165, 205), p(x, y), max(1, round(r * SCALE)))
        for x, y, r in tr["bumpers"]:
            pygame.draw.circle(sheet, (255, 90, 170), p(x, y), round(r * SCALE))
        for (cx, cy, hl, w), ends in zip(tr["paddles"], race["frames"][0]["paddle_ends"]):
            pygame.draw.line(sheet, (255, 200, 80), p(ends[0], ends[1]), p(ends[2], ends[3]), max(2, round(w * SCALE)))
        pygame.draw.line(sheet, (255, 120, 120), p(40, 262), p(680, 262), 2)
        pygame.draw.line(sheet, (240, 240, 240), p(26, race["finish_y"]), p(694, race["finish_y"]), 2)
        for y, label in tr["section_labels"]:
            sheet.blit(small.render(label, True, (110, 130, 180)), p(28, y - 40))
        sheet.blit(small.render(f"seed {race['seed']}", True, (255, 255, 255)), (ox, 8))
    pygame.image.save(sheet, out)
    print("saved", out)


if __name__ == "__main__":
    main()
