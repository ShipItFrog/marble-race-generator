# Marble Race Generator

**Pick a number, get a finished marble race video. Every video is a different random race.**

![Three races from three different numbers, each on its own track](docs/three-races.jpg)

Six colored marbles race down a wooden board in 3D. Each video asks viewers to pick a color before the gate opens, then shows whether they picked right. Nothing is animated by hand: a physics simulation moves every marble, and every click you hear comes from the bounce that caused it.

<img src="docs/preview.gif" alt="The start of a race: the gate opens and the marbles drop into the first section" width="320">

## See it on YouTube

- [Race #7: 3D, starting at the gate](https://www.youtube.com/shorts/CCma51QLgzw)
- [Race #10: 3D, starting at the gate](https://www.youtube.com/shorts/0mX630pIejs)
- [Race #13: 3D, opening with "WHO WINS?"](https://www.youtube.com/shorts/BlC54VzUAaE)

## What you get

- A vertical 1080 × 1920 video at 30 frames per second, the format YouTube Shorts, TikTok and Reels use
- 25 to 35 seconds long, with a 3-2-1-GO countdown, live standings, a winner screen, and an end card that asks viewers to comment their color
- Sound made from the race itself, so every hit lines up with the picture
- The same number always gives the same race (same track, same winner, same sounds), so any video can be made again

## Every video is a different random race

Each number builds its own track from nine kinds of sections: zigzag ramps, switchbacks, rolling hills, funnels, spinners, peg storms, bumpers, lanes and windmills. The sections are picked at random, get random settings, and are flipped left or right at random. Then the race is simulated and checked before anything is rendered:

- the video runs 25 to 35 seconds
- the winner crosses the line no sooner than 12 seconds after GO, so the race isn't over too fast
- at least four of the six marbles finish (four of the five in a song race)
- no marble flies off the board or stays stuck for more than 6 seconds

If a track fails any of these checks, the generator tries another layout for the same number. About 9 in 10 numbers pass on the first try.

## How long it takes

About 20 minutes per video, with nobody at the keyboard. The first 15 videos took 15 to 28 minutes each on a home PC with an NVIDIA RTX 3050 graphics card (8 GB).

One command does every step: simulate the race, render every frame in Blender, add the on-screen graphics and sound, and export the MP4. If the computer shuts down halfway, the next run picks up at the last finished frame.

A flat 2D version of the same race takes well under a minute (6 to 16 seconds in our tests).

## What you can change

- **The race:** any number gives a different track and a different race.
- **The opening:** start at the starting gate, or open with one of the busiest seconds of the race under a big "WHO WINS?" (3D version).
- **The look:** the 3D wooden board (1080 × 1920), the real 3D version described below (1080 × 1920), or a quicker flat 2D version (720 × 1280).
- **Colors, names and on-screen text:** the colors and names are one short list in the code, and the on-screen text is plain text that's easy to edit.
- **Countries instead of colors (3D version):** each marble can stand for a country: its flag rides above the marble, and the standings and the winner screen show the flag and the country's name. Each number picks 6 countries from a pool of 20.
- **Songs instead of colors (3D version):** five marbles race, each standing for a song. Before the start the songs are listed above the marbles, one line each, and the standings and the winner screen show each song's title in big letters with the artist in small, as text only. Each number picks 5 songs from a list of 20, and song races are kept under 9.5 MB.

## The real 3D version

![One race at three moments: among the pegs, in the funnel, and the winner crossing the line](docs/real3d.jpg)

The races at the top of this page are simulated in 2D and drawn in 3D. This version, in `real3d/`, is 3D all the way: Blender's own physics rolls six marbles past brass pegs, around a clear spiral, down a staircase and through a funnel to the finish line.

- **Every number is a different race here too.** The sections always come in the same order. The number sets the slopes, the pegs, the steps, and which marble starts where. The same number always gives the same race, but not the same one as in the other versions.
- **The camera follows the leaders,** and the winner crosses the line in slow motion.
- **Videos are 22 to 26 seconds long** (measured on 96 test races). One takes about 20 minutes on the same PC, also with one command.
- **Colors only.** Countries, songs and the "WHO WINS?" opening aren't in this version.

## How it works

1. `race_sim.py` builds the track for a number and simulates the race with 2D physics. It saves where every marble is on every frame, plus a sound for every hard hit.
2. `build_and_render.py` runs inside Blender. It builds the wooden board from that data and renders each frame.
3. `compose.py` adds the countdown, standings, glow and end card, mixes in the sound, and exports the MP4.

`make3d.py` runs all three with one command. Because the race is saved as data before anything is drawn, it never changes between renders, the sound always matches the picture, and an interrupted render can't change the result.

The real 3D version works the same way with its own files in `real3d/`: `sim3d.py` runs the race inside Blender and saves it, `render3d.py` renders the frames, `audio3d.py` makes the sound, and `compose3d.py` draws the graphics and exports the MP4. `make_real3d.py` runs all four.

## Want one for your channel?

I can set up a version with your own colors, names and on-screen text. [Get in touch on Upwork](https://www.upwork.com/freelancers/~01ce1c7ab7e08d0cca)

## About

Sole developer: design, deployment and testing. AI agents wrote and reviewed most of the code under my direction.

## For developers

Tested on Windows 11 with Python 3.14.5, Blender 5.2.3 LTS and ffmpeg 9.0.2. Blender 4.x won't work. Run the commands from the repository folder.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python make3d.py 7                        # writes renders/final_7.mp4
python make3d.py 13 --teaser              # opens with one of the busiest seconds
python make3d.py 21 --countries           # a country race: renders/final_21_countries.mp4
python make3d.py 31 --songs               # a song race: renders/final_31_songs.mp4
python real3d/make_real3d.py 1095         # the real 3D version: renders/real3d_1095.mp4
python race2d.py 7 renders/race2d_7.mp4   # the 2D version
```

- Blender: `make3d.py` uses `blender.exe` from the `BLENDER` environment variable, or else the newest portable copy unzipped under `%LOCALAPPDATA%\Programs\Blender`. If you installed Blender with the installer, set the variable first, for example `$env:BLENDER = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"`.
- ffmpeg has to be on your PATH (for example `winget install Gyan.FFmpeg`). The 3D pipeline only calls it at the end, after rendering.
- Rendered frames stay in `frames/` (about 1.6 GB per video) so an interrupted render can resume. Delete them once you have the MP4.
- Races are reproducible with the pinned versions in `requirements.txt`. Other versions of pymunk may give different races.
- The on-screen text uses Segoe UI, which comes with Windows.
- Country races use the public-domain flag images in `flags/`; where each one comes from is listed in `flags/SOURCES.md`. A country race is the same race (same track, same winner, same sounds) as the plain race with the same number. The marbles get country names and flags instead of color names, and the on-screen text says "country" instead of "color". Its files have their own names, so the plain version is kept, and its frames are rendered again even if the plain race was already rendered.
- Song races have 5 marbles (orange sits out), so a song race is not the same race as the plain one with the same number. The 20 songs are `SONG_POOL` in `race_sim.py`; titles and artists too long for their place on screen end in "…". If the usual encode of a song race is over 9 MB, `compose.py` encodes the picture again in two passes so the file stays under 9.5 MB.
- The real 3D version finds Blender the same way as `make3d.py`. Its races come from Blender's physics, so another version of Blender may give different races. Its frames go to `frames/real3d_<number>/`, about 1.4 GB per video.
- `python checks/sim_matches_race.py 7` and `python checks/render2d_matches_race.py 7` check that, on the original fixed track, the simulation and the 2D renderer reproduce the first 2D prototype (`race.py`) exactly. `python checks/track_sheet.py tracks.png 1 2 3` draws several tracks side by side.

## License

© 2026 ShipItFrog. All rights reserved.
