# play a keypoint file in the 3d viewer (viser) with the prediction of the final model
# python scripts/p8_view.py --npz data/test_keypoints/stoop_lift/13_11.npz

from pathlib import Path
import argparse
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from infer import load_model, load_motion, predict
from utils.viser_test import PoseViser

FPS = 30


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True)
    p.add_argument("--ckpt", default="checkpoints/final.pth")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(ROOT / args.ckpt, device)
    motion, _ = load_motion(ROOT / args.npz)
    starts, prob = predict(motion, model, ck, device)
    names = [ck["classes"][k] for k in prob.argmax(1)]
    ends = starts + ck["args"]["seq"] - 1
    for s, e, n, q in zip(starts, ends, names, prob.max(1)):
        print(f"{s / FPS:5.1f}-{(e + 1) / FPS:5.1f} s  {n}  {q:.2f}")

    motion[:, :, 1] -= motion[:, :, 1].min()  # feet on the grid
    vis = PoseViser(fps=FPS)
    # the keypoints are y up, viser is z up by default
    vis.server.scene.set_up_direction("+y")
    vis.server.initial_camera.position = (1.1, 1.2, -2.3)
    vis.server.initial_camera.look_at = (0.0, 0.9, 0.0)
    label = vis.server.scene.add_label("/pred", "...", position=(0.0, 2.0, 0.0), font_screen_scale=2.0,
                                       anchor="bottom-center")
    try:
        while True:
            for t in range(len(motion)):
                # same rule as the video: a window is shown from its last frame
                k = np.searchsorted(ends, t, side="right") - 1
                label.text = names[k] if k >= 0 else "..."
                vis._update_frame(motion[t])
                time.sleep(1 / FPS)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
