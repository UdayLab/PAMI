# How the tutorial videos are made

The videos of [multimedia](../../multimedia/README.md) look like a person who types and talks. These programs make them, so that they can be made
again after a change of PAMI. Every program, output, browser page and agent session in a video comes from a real run.

| Step | Program | What it does |
|---|---|---|
| 1 | `collect.py 0 1` | collects the documented example of every algorithm |
| 2 | `runs.py 0 1` | runs the program `tutorial.py` of every algorithm, a chat and the agent, and keeps what they print |
| 3 | `browser.py 0 1` | records every step in the browser, with the place of the mouse |
| 4 | `lessons.py` | writes what is said and what is typed meanwhile, from `families.txt`, `ideas.txt`, `words.py` and `lessonsGeneral.py` |
| 5 | `voice.py 0 1` | speaks every sentence with the free voice Kokoro-82M, and notes when each word is spoken |
| 6 | `film.py 0 1` | types, clicks and talks: makes the videos, the captions and the poster pictures |
| | `hear.py video.mp4` | lets a speech recogniser compare the finished video with its captions |
| 7 | `listing.py`, then `../docs/videos.py` | list the videos, and put them into the pages; the files go into a release on GitHub, whose address is in `../docs/videos.py` |

The two numbers are a part and the number of parts, so that several can run at the same time. The working files are in `build/video`.
You need `pip install playwright imageio-ffmpeg` and Google Chrome; for the voice `pip install kokoro soundfile`, and for the check `pip install faster-whisper`.
`film.py 0 1 --silent` makes videos without a voice, to look at them. A new algorithm needs a line in `ideas.txt`, and a new family one in `families.txt`.

The algorithms for NVIDIA cards run on a computer that has one: run their `tutorial.py` there, and write what it prints into `run.json`. For
`browser.py`, start `python -m PAMI.gui` there, forward its port with ssh, and give its address in the variable `PAMI_GUI_URL`.
