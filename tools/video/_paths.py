"""The folders of the video programs: R the repository, T this folder, V the working data (build/video, not in git)."""
import os
import pathlib
import sys

T = pathlib.Path(__file__).resolve().parent
R = T.parents[1]
V = R / "build/video"
V.mkdir(parents=True, exist_ok=True)
os.environ["REPO"] = str(R)
sys.path[:0] = [str(R), str(R / "tools/docs")]
