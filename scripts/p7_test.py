# test set evaluation with the final checkpoint
# python scripts/p7_test.py --ckpt checkpoints/final.pth --name test_final

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from infer import load_model, load_motion, predict
from p6_summary import plot_cm

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--name", required=True)
p.add_argument("--segments", default="data/test_segments.csv")
p.add_argument("--kp", default="data/test_keypoints")
args = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def metrics(y, pred, n):
    # same numbers as p5_cv.py
    cm = confusion_matrix(y, pred, labels=range(n))
    return {
        "n": int(len(y)),
        "acc": float((y == pred).mean()),
        "f1": float(f1_score(y, pred, average="macro")),
        "recall": [float(r) for r in cm.diagonal() / cm.sum(1)],
        "cm": cm.tolist(),
    }


def main():
    model, ck = load_model(ROOT / args.ckpt, device)
    classes = ck["classes"]
    seg = pd.read_csv(ROOT / args.segments, dtype={"source": str}).fillna("")

    rows, detail = [], {}
    for r in seg.itertuples():
        motion, _ = load_motion(ROOT / args.kp / r.label / f"{r.clip}.npz")
        _, prob = predict(motion, model, ck, device)
        y = classes.index(r.label)
        for q in prob:
            rows.append({"clip": r.clip, "source": r.source, "view": r.view, "note": r.note,
                         "y": y, "pred": int(q.argmax()), "prob": q})
        detail[r.clip] = [float((prob.argmax(1) == y).mean())] + prob.mean(0).round(3).tolist()
    w = pd.DataFrame(rows)
    n = len(classes)

    res = {"ckpt": args.ckpt, "train_args": ck["args"], "classes": classes, "segments": args.segments}
    res["all"] = metrics(w.y.to_numpy(), w.pred.to_numpy(), n)
    res["view"] = {v: metrics(g.y.to_numpy(), g.pred.to_numpy(), n) for v, g in w.groupby("view")}
    # bad_squat by defect type written in the note column
    res["note"] = {k: {"n": int(len(g)), "recall": float((g.y == g.pred).mean())}
                   for k, g in w[w.note != ""].groupby("note")}
    # one video file is one clip: average the window probabilities of its sections
    cy, cp, wrong = [], [], []
    for s, g in w.groupby("source"):
        cy.append(g.y.iloc[0])
        cp.append(int(np.mean(np.stack(g.prob.to_list()), axis=0).argmax()))
        if cy[-1] != cp[-1]:
            wrong.append(f"{s}:{classes[cy[-1]]}->{classes[cp[-1]]}")
    res["clip"] = metrics(np.array(cy), np.array(cp), n)
    res["wrong_clips"] = wrong
    res["section_detail"] = detail

    out = ROOT / "results" / "test"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.name}.json", "w") as f:
        json.dump(res, f)
    plot_cm(res["all"]["cm"], classes, args.name, ROOT / "results" / "figures" / f"cm_{args.name}.png")

    def line(k, m):
        rec = "/".join(f"{x:.2f}" for x in m["recall"])
        print(f"{k:8s} n {m['n']:4d} acc {m['acc']:.3f} f1 {m['f1']:.3f} recall {rec}")
    print("classes", classes)
    line("all", res["all"])
    for v, m in res["view"].items():
        line(v, m)
    line("clip", res["clip"])
    for k, m in res["note"].items():
        print(f"note {k}: n {m['n']} recall {m['recall']:.2f}")
    print("wrong clips", wrong)


if __name__ == "__main__":
    main()
