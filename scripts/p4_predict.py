# predict one video with the final model and write the prediction and the skeleton on the video
# python scripts/p4_predict.py --video data/test_videos/15.MOV --end 211 --segments data/demo_segments.csv

from pathlib import Path
import argparse
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from infer import load_model, load_motion, predict

FPS = 30
COLORS = {"bad_squat": (60, 60, 230), "good_squat": (80, 180, 60), "no_lift": (150, 150, 150),
          "squat_lift": (220, 140, 40), "stoop_lift": (40, 160, 240)}  # bgr
# body joints of mediapipe pose (no face, no fingers)
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (27, 29), (29, 31), (24, 26), (26, 28), (28, 30), (30, 32)]


def prepare(video, start, end, name):
    # same steps as p0: 30 fps clip, then keypoints with a fresh tracker
    clip = ROOT / "data" / "output" / f"{name}.mp4"
    npz = ROOT / "data" / "output" / f"{name}.npz"
    clip.parent.mkdir(parents=True, exist_ok=True)
    if not clip.exists():
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start)]
        if end:
            cmd += ["-to", str(end)]
        cmd += ["-i", str(video), "-vf", f"scale=-2:'min(720,ih)',fps={FPS}", "-an", "-map_metadata", "-1", str(clip)]
        subprocess.run(cmd, check=True)
    if not npz.exists():
        import p1_create_raw_keypoints as p1
        p1.pose_model.reset()
        p1.extract_3d_keypoints(str(clip), str(npz.parent), name)
    return clip, npz


def image_points(clip, name):
    # 2d landmarks of every frame, only for drawing (the keypoint file has the 3d ones)
    out = ROOT / "data" / "output" / f"{name}_2d.npy"
    if not out.exists():
        import p1_create_raw_keypoints as p1
        p1.pose_model.reset()
        cap = cv2.VideoCapture(str(clip))
        pts = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = p1.pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            lm = res.pose_landmarks.landmark if res.pose_landmarks else []
            pts.append([[p.x, p.y, p.visibility] for p in lm] or np.full((33, 3), np.nan))
        cap.release()
        np.save(out, np.array(pts, np.float32))
    return np.load(out)


def skeleton(frame, pts):
    if np.isnan(pts[0, 0]):
        return
    h, w = frame.shape[:2]
    t = max(2, int(3 * h / 720))
    xy = (pts[:, :2] * (w, h)).astype(int).tolist()
    for a, b in EDGES:
        if min(pts[a, 2], pts[b, 2]) > 0.5:
            cv2.line(frame, tuple(xy[a]), tuple(xy[b]), (255, 255, 255), t, cv2.LINE_AA)
    for k in range(11, 33):
        if pts[k, 2] > 0.5:
            cv2.circle(frame, tuple(xy[k]), t + 1, (0, 200, 255), -1, cv2.LINE_AA)


def frame_predictions(n_frames, frames, starts, seq):
    # a window is shown from its last frame until the next window ends (no look ahead)
    out = np.full(n_frames, -1)
    ends = frames[starts + seq - 1]
    for k, e in enumerate(ends):
        out[e:] = k
    return out


def true_labels(segments, n_frames, offset):
    seg = pd.read_csv(segments)
    t = offset + np.arange(n_frames) / FPS
    lab = np.array([""] * n_frames, dtype=object)
    for r in seg.itertuples():
        lab[(t >= r.start) & (t < r.end)] = r.label
    return lab


def bar_height(h):
    return int(150 * h / 720) // 2 * 2


def draw(frame, classes, q, truth, t):
    h, w = frame.shape[:2]
    s = h / 720
    pred = classes[int(q.argmax())] if q is not None else "..."
    wrong = truth != "" and q is not None and pred != truth
    # black band above the picture so the text does not cover the person
    frame = cv2.copyMakeBorder(frame, bar_height(h), 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    h = frame.shape[0]
    cv2.putText(frame, f"pred: {pred}", (int(20 * s), int(48 * s)), cv2.FONT_HERSHEY_SIMPLEX, 1.3 * s,
                COLORS.get(pred, (255, 255, 255)), max(2, int(3 * s)), cv2.LINE_AA)
    if truth:
        cv2.putText(frame, f"true: {truth}", (int(20 * s), int(92 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s,
                    (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    if wrong:
        cv2.putText(frame, "WRONG", (int(20 * s), int(135 * s)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s,
                    (0, 0, 255), max(2, int(3 * s)), cv2.LINE_AA)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), max(4, int(8 * s)))
    cv2.putText(frame, f"{t:5.1f} s", (w - int(150 * s), h - int(20 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s,
                (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    if q is not None:
        x0 = w - int(330 * s)
        for i, c in enumerate(classes):
            y = int((26 + 26 * i) * s)
            cv2.putText(frame, c, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.rectangle(frame, (x0 + int(120 * s), y - int(12 * s)),
                          (x0 + int((120 + 190 * q[i]) * s), y), COLORS.get(c, (255, 255, 255)), -1)
    return frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--ckpt", default="checkpoints/final.pth")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=0.0)
    p.add_argument("--segments", default="", help="csv with label,start,end of this video, for the true label")
    p.add_argument("--viser", action="store_true", help="also play the 3d keypoints in viser")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(ROOT / args.ckpt, device)
    classes = ck["classes"]
    seq = ck["args"]["seq"]

    name = Path(args.video).stem
    clip, npz = prepare(ROOT / args.video, args.start, args.end, name)
    motion, frames = load_motion(npz)
    starts, prob = predict(motion, model, ck, device)
    pts = image_points(clip, name)

    cap = cv2.VideoCapture(str(clip))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(3)), int(cap.get(4))
    shown = frame_predictions(n, frames, starts, seq)
    truth = true_labels(ROOT / args.segments, n, args.start) if args.segments else np.array([""] * n, dtype=object)

    tmp = ROOT / "data" / "output" / f"{name}_pred_raw.mp4"
    out = ROOT / "data" / "output" / f"{name}_pred.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h + bar_height(h)))
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        q = prob[shown[i]] if shown[i] >= 0 else None
        skeleton(frame, pts[i])
        vw.write(draw(frame, classes, q, truth[i], args.start + i / FPS))
    vw.release()
    cap.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-map_metadata", "-1", str(out)], check=True)
    tmp.unlink()

    # per window table, used for the report
    pred = prob.argmax(1)
    t0 = args.start + frames[starts] / FPS
    tab = pd.DataFrame({"start": t0.round(2), "end": (t0 + seq / FPS).round(2),
                        "pred": [classes[k] for k in pred], "conf": prob.max(1).round(3)})
    if args.segments:
        tab["true_at_end"] = truth[frames[starts + seq - 1]]
        m = (shown >= 0) & (truth != "")
        acc = (np.array(classes, dtype=object)[pred[shown[m]]] == truth[m]).mean()
        print(f"frames with a prediction and a label: {m.sum()}, correct {acc:.3f}")
    tab.to_csv(ROOT / "data" / "output" / f"{name}_pred.csv", index=False)
    print(f"{len(motion)}/{n} frames detected, {len(starts)} windows -> {out}")

    if args.viser:
        from utils.viser_test import PoseViser
        vis = PoseViser(fps=FPS)
        vis.play_sequence(motion)


if __name__ == "__main__":
    main()
