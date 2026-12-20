
# cross-validation runner for the experiments in the report
# python scripts/p5_cv.py --name s1_mlp_raw_source --feat raw --model mlp

from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from features import make_feature, mirror, smooth
from models import MODELS
from p2_create_dataset import load_raw_keypoints, split_video_paths

KP_DIR = ROOT / "data" / "raw_keypoints"
OUT_DIR = ROOT / "results"
CLASSES = sorted(p.name for p in KP_DIR.iterdir() if p.is_dir())

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--feat", default="raw")
p.add_argument("--model", default="mlp")
p.add_argument("--split", default="source", choices=["source", "file", "p2"])
p.add_argument("--folds", type=int, default=5)
p.add_argument("--seq", type=int, default=30)
p.add_argument("--stride", type=int, default=15)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=0.0)
p.add_argument("--dropout", type=float, default=None)
p.add_argument("--std", action="store_true", help="z-score with train fold stats")
p.add_argument("--mirror", action="store_true", help="add left/right mirrored train windows")
p.add_argument("--cw", action="store_true", help="class weighted loss")
p.add_argument("--smooth", action="store_true", help="savitzky-golay 0.2 s on each clip")
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--shuffle_train", default="none", choices=["none", "before", "after"],
               help="shuffle frame order in train windows, before or after the features are computed")
p.add_argument("--shuffle_val", default="none", choices=["none", "before", "after"])
p.add_argument("--own", default="none", choices=["none", "train"],
               help="add own recordings (P1-*) to the train side of every fold")
p.add_argument("--final", action="store_true", help="train on every clip, save checkpoints/<name>.pth")
args = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_clips():
    seg = pd.read_csv(ROOT / "data" / "segments.csv").set_index("clip")
    clips = []
    for c in CLASSES:
        for path in sorted((KP_DIR / c).glob("*.npz")):
            clips.append({
                "clip": path.stem, "label": CLASSES.index(c), "path": path,
                "source": seg.loc[path.stem, "source"],
                "motion": load_raw_keypoints(path).astype(np.float32),
            })
            if args.smooth:
                clips[-1]["motion"] = smooth(clips[-1]["motion"])
    return clips


def windows(motion, kind, shuf="none", rng=None):
    out = []
    for s in range(0, len(motion) - args.seq + 1, args.stride):
        w = motion[s:s + args.seq]
        if shuf == "before":  # frame differences are computed on the shuffled order
            w = w[rng.permutation(args.seq)]
        f = make_feature(w, kind)
        if shuf == "after":  # each frame keeps its own difference, only the order is lost
            f = f[rng.permutation(args.seq)]
        out.append(f)
    return out


def build(clips, idx, train):
    X, y, g = [], [], []
    shuf = args.shuffle_train if train else args.shuffle_val
    rng = np.random.default_rng(0)
    for i in idx:
        c = clips[i]
        ms = [c["motion"]]
        if train and args.mirror:
            ms.append(mirror(c["motion"]))
        for m in ms:
            w = windows(m, args.feat, shuf, rng)
            X += w
            y += [c["label"]] * len(w)
            g += [i] * len(w)
    return np.asarray(X, np.float32), np.asarray(y, np.int64), np.asarray(g)


def fold_splits(clips, seed):
    y = np.array([c["label"] for c in clips])
    if args.split == "p2":
        # same single split as p2_create_dataset.py
        rng = np.random.default_rng(seed)
        val = []
        for k in range(len(CLASSES)):
            paths = [c["path"] for c in clips if c["label"] == k]
            _, vp = split_video_paths(paths, rng)
            val += [i for i, c in enumerate(clips) if c["path"] in vp]
        tr = [i for i in range(len(clips)) if i not in val]
        return [(np.array(tr), np.array(val))]
    if args.split == "source":
        groups = [c["source"] for c in clips]
    else:
        groups = [c["clip"] for c in clips]
    skf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y, groups))


def run_fold(clips, tr, va, seed, save=None):
    Xtr, ytr, _ = build(clips, tr, True)
    Xva, yva, gva = build(clips, va, False)
    mu = sd = None
    if args.std:
        mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
        sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
        Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd

    torch.manual_seed(seed)
    kw = {} if args.dropout is None else {"dropout": args.dropout}
    model = MODELS[args.model](Xtr.shape[-1], args.seq, len(CLASSES), **kw).to(device)
    w = None
    if args.cw:
        cnt = np.bincount(ytr, minlength=len(CLASSES))
        w = torch.tensor(cnt.sum() / (len(CLASSES) * cnt), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    n_params = sum(q.numel() for q in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    Xtr_t = torch.tensor(Xtr, device=device)
    ytr_t = torch.tensor(ytr, device=device)
    Xva_t = torch.tensor(Xva, device=device)
    yva_t = torch.tensor(yva, device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    hist = []
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(ytr_t), generator=gen).to(device)
        tl, tc = 0.0, 0
        for b in range(0, len(perm), args.bs):
            i = perm[b:b + args.bs]
            opt.zero_grad()
            out = model(Xtr_t[i])
            loss = crit(out, ytr_t[i])
            loss.backward()
            opt.step()
            tl += loss.item() * len(i)
            tc += (out.argmax(1) == ytr_t[i]).sum().item()
        model.eval()
        with torch.no_grad():
            out = model(Xva_t)
            vl = nn.functional.cross_entropy(out, yva_t).item()
            pred = out.argmax(1)
            va_acc = (pred == yva_t).float().mean().item()
        hist.append([tl / len(ytr_t), tc / len(ytr_t), vl, va_acc])

    prob = torch.softmax(out, 1).cpu().numpy()
    if save:
        save.parent.mkdir(exist_ok=True)
        torch.save({"state": model.state_dict(), "args": vars(args), "classes": CLASSES,
                    "in_dim": int(Xtr.shape[-1]),
                    "mu": None if mu is None else torch.tensor(mu),
                    "sd": None if sd is None else torch.tensor(sd)}, save)
    return yva, prob, gva, np.array(hist), n_params


def metrics(y, pred):
    cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
    return {
        "acc": float((y == pred).mean()),
        "f1": float(f1_score(y, pred, average="macro")),
        "recall": [float(r) for r in cm.diagonal() / cm.sum(1)],
        "cm": cm.tolist(),
    }


def main():
    t0 = time.time()
    clips = load_clips()
    own = [c for c in clips if c["source"].startswith("P1-")]
    pub = [c for c in clips if not c["source"].startswith("P1-")]
    # folds use the public clips only, so validation stays the same
    clips = pub + own if args.own == "train" else pub
    extra = np.arange(len(pub), len(clips))
    if args.final:
        # no validation left: same fixed epochs as the cv runs, last epoch is the model
        idx = np.arange(len(clips))
        _, _, _, hist, _ = run_fold(clips, idx, idx, args.seeds[0], save=ROOT / "checkpoints" / f"{args.name}.pth")
        print(f"{args.name}: {len(clips)} clips, train acc {hist[-1][3]:.3f} -> checkpoints/{args.name}.pth")
        return
    res = {"args": vars(args), "classes": CLASSES, "seeds": []}
    for seed in args.seeds:
        Y, P, G, H, best = [], [], [], [], []
        for f, (tr, va) in enumerate(fold_splits(pub, seed)):
            y, prob, g, hist, n_params = run_fold(clips, np.concatenate([tr, extra]), va, seed * 100 + f)
            Y.append(y), P.append(prob), G.append(g), H.append(hist)
            best.append(hist[:, 3].max())
        Y, P, G = np.concatenate(Y), np.concatenate(P), np.concatenate(G)
        pred = P.argmax(1)
        m = metrics(Y, pred)
        # clip level: average window probabilities in each clip
        cids = np.unique(G)
        cy = np.array([clips[i]["label"] for i in cids])
        cp = np.array([P[G == i].mean(0).argmax() for i in cids])
        m["clip"] = metrics(cy, cp)
        m["best_epoch_acc"] = float(np.mean(best))
        m["curve"] = np.mean(H, axis=0).tolist()
        m["wrong_clips"] = [clips[i]["clip"] + ":" + CLASSES[p_] for i, p_ in zip(cids, cp)
                            if clips[i]["label"] != p_]
        # per clip: window recall and mean probabilities, for error analysis
        m["clip_detail"] = {clips[i]["clip"]: [float((pred[G == i] == clips[i]["label"]).mean())]
                            + P[G == i].mean(0).round(3).tolist() for i in cids}
        res["seeds"].append(m)
        print(f"seed {seed}: acc {m['acc']:.3f} f1 {m['f1']:.3f} clip_acc {m['clip']['acc']:.3f} "
              f"last_ep {np.mean([h[-1][3] for h in H]):.3f} best_ep {m['best_epoch_acc']:.3f}")

    for k in ["acc", "f1"]:
        v = [s[k] for s in res["seeds"]]
        res[k] = [float(np.mean(v)), float(np.std(v))]
    res["clip_acc"] = [float(np.mean([s["clip"]["acc"] for s in res["seeds"]])),
                       float(np.std([s["clip"]["acc"] for s in res["seeds"]]))]
    res["recall"] = np.mean([s["recall"] for s in res["seeds"]], axis=0).tolist()
    res["params"] = n_params
    print(f"{args.name}: acc {res['acc'][0]:.3f}±{res['acc'][1]:.3f} "
          f"f1 {res['f1'][0]:.3f}±{res['f1'][1]:.3f} clip {res['clip_acc'][0]:.3f} "
          f"recall {np.round(res['recall'], 2).tolist()} params {n_params} ({time.time() - t0:.0f}s)")
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / f"{args.name}.json", "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
