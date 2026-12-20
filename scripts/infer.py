# load a checkpoint from p5_cv.py --final and predict windows of one keypoint file

import numpy as np
import pandas as pd
import torch

from features import make_feature
from models import MODELS


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    a = ck["args"]
    kw = {} if a["dropout"] is None else {"dropout": a["dropout"]}
    model = MODELS[a["model"]](ck["in_dim"], a["seq"], len(ck["classes"]), **kw).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck


def load_motion(path):
    # (T, 33, 3) and the video frame number of each row (frames without a detection are missing)
    data = np.load(path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    df = df.sort_values(["frame", "landmark"])
    frames = df["frame"].unique().astype(int)
    motion = df[["x", "y", "z"]].to_numpy(np.float32).reshape(len(frames), 33, 3)
    return motion, frames


def predict(motion, model, ck, device):
    # same windows and features as training; returns window starts (row index) and probabilities
    a = ck["args"]
    starts = list(range(0, len(motion) - a["seq"] + 1, a["stride"]))
    X = np.asarray([make_feature(motion[s:s + a["seq"]], a["feat"]) for s in starts], np.float32)
    X = torch.tensor(X, device=device)
    if ck["mu"] is not None:
        X = (X - ck["mu"].to(device)) / ck["sd"].to(device)
    with torch.no_grad():
        prob = torch.softmax(model(X), 1).cpu().numpy()
    return np.array(starts), prob
