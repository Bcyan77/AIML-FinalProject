import argparse
import csv
import subprocess
import sys
from pathlib import Path

from yt_dlp import YoutubeDL

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_create_raw_keypoints as p1

ROOT = Path(__file__).resolve().parent.parent
FPS = 30

# test set:
# --segments data/test_segments.csv --src data/test_videos --clips data/test_videos/clips --out data/test_keypoints
p = argparse.ArgumentParser()
p.add_argument("--segments", default="data/segments.csv")
p.add_argument("--src", default="data/raw_videos/src")
p.add_argument("--clips", default="data/raw_videos/clips")
p.add_argument("--out", default="data/raw_keypoints")
args = p.parse_args()
SEGMENTS = ROOT / args.segments
SRC_DIR = ROOT / args.src
CLIP_DIR = ROOT / args.clips
KEYPOINT_DIR = ROOT / args.out


def download(source_id):
    found = sorted(SRC_DIR.glob(f"{source_id}.*"))  # own recordings are already there (.mp4, .mov)
    if found:
        return found[0]
    opts = {
        "quiet": True,
        "format": "bv*[height<=720][ext=mp4]/b[height<=720]",
        "outtmpl": str(SRC_DIR / "%(id)s.%(ext)s"),
    }
    with YoutubeDL(opts) as ydl:
        ydl.download([f"https://www.youtube.com/watch?v={source_id}"])
    return sorted(SRC_DIR.glob(f"{source_id}.*"))[0]


def cut(src, start, end, out, crop=""):
    # same frame rate for every clip so 30 frames always means 1 s
    out.parent.mkdir(parents=True, exist_ok=True)
    vf = f"scale=-2:'min(720,ih)',fps={FPS}"  # phone videos are 4k, youtube sources are 720p or less
    if crop:  # split-screen or second person in frame
        vf = f"crop={crop},{vf}"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", str(start), "-to", str(end), "-i", str(src),
        "-vf", vf, "-an", "-map_metadata", "-1", str(out),
    ], check=True)


def main():
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    with open(SEGMENTS, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        name = row["clip"]
        label = row["label"]
        npz = KEYPOINT_DIR / label / f"{name}.npz"
        if npz.exists():
            continue

        src = download(row["source"])
        clip = CLIP_DIR / label / f"{name}.mp4"
        if not clip.exists():
            cut(src, float(row["start"]), float(row["end"]), clip, row.get("crop", ""))

        npz.parent.mkdir(parents=True, exist_ok=True)
        p1.pose_model.reset()  # no tracking state from the previous clip
        p1.extract_3d_keypoints(str(clip), str(npz.parent), name)


if __name__ == "__main__":
    main()
