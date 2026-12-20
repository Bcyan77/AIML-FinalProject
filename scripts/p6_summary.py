
# tables and figures from results/*.json
# python scripts/p6_summary.py [run names for curves/confusion]

from pathlib import Path
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def load(n):
    with open(RES / f"{n}.json") as f:
        return json.load(f)


def table():
    rows = ["| run | feat | model | split | seq | acc | macro-F1 | clip acc | recall (bad/good/no/sq/st) | params |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for p in sorted(RES.glob("*.json")):
        r = load(p.stem)
        a = r["args"]
        rec = "/".join(f"{x:.2f}" for x in r["recall"])
        rows.append(f"| {p.stem} | {a['feat']} | {a['model']} | {a['split']} | {a['seq']} | "
                    f"{r['acc'][0]:.3f}±{r['acc'][1]:.3f} | {r['f1'][0]:.3f}±{r['f1'][1]:.3f} | "
                    f"{r['clip_acc'][0]:.3f}±{r['clip_acc'][1]:.3f} | {rec} | {r.get('params', '')} |")
    (RES / "summary.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


def curves(names):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for n in names:
        c = np.mean([s["curve"] for s in load(n)["seeds"]], axis=0)
        ep = np.arange(1, len(c) + 1)
        l, = ax[0].plot(ep, c[:, 2], label=n)
        ax[0].plot(ep, c[:, 0], ls="--", color=l.get_color(), alpha=0.6)
        ax[1].plot(ep, c[:, 3], color=l.get_color(), label=n)
        ax[1].plot(ep, c[:, 1], ls="--", color=l.get_color(), alpha=0.6)
    ax[0].set(xlabel="epoch", ylabel="loss (solid val, dashed train)")
    ax[1].set(xlabel="epoch", ylabel="acc (solid val, dashed train)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / f"curves_{'_vs_'.join(names)[:80]}.png", dpi=150)


def plot_cm(cm, classes, title, path):
    cm = np.asarray(cm)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks(range(len(cm)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(cm)), classes)
    ax.set(xlabel="predicted", ylabel="true", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def confusion(n):
    r = load(n)
    plot_cm(np.sum([s["cm"] for s in r["seeds"]], axis=0), r["classes"], n, FIG / f"cm_{n}.png")


def steps():
    # macro-f1 and bad_squat recall after each adopted change
    runs = [("s0_mlp_raw_source_5seeds", "baseline\nMLP raw"), ("s2_mlp_raw_std", "+ std"),
            ("s2_mlp_angle_vel_std", "+ angle,\nvelocity"), ("s3_mlp_norm_angle_vel", "+ norm\ncoords"),
            ("s5_gru_ref", "GRU"), ("s5_gru_mirror", "+ mirror"), ("s6_gru_mirror_seq60", "2 s\nwindow"),
            ("s8_gru_mirror_seq60_own", "+ own\nvideos")]
    r = [load(n) for n, _ in runs]
    x = np.arange(len(runs))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.errorbar(x, [a["f1"][0] for a in r], yerr=[a["f1"][1] for a in r], marker="o", capsize=3, label="macro-F1")
    ax.plot(x, [a["recall"][0] for a in r], marker="s", ls="--", label="bad_squat recall")
    ax.set_xticks(x, [l for _, l in runs], fontsize=8)
    ax.set(ylim=(0, 0.8), ylabel="source-level 5-fold CV")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "steps.png", dpi=150)


if __name__ == "__main__":
    table()
    steps()
    for n in sys.argv[1:]:
        confusion(n)
    if len(sys.argv) > 2:
        curves(sys.argv[1:])
