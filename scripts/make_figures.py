
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS, EVAL, OUT = Path("runs"), Path("results/eval"), Path("results")
GAMES = ["Pong", "Breakout", "Seaquest", "SpaceInvaders"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
BIN = 100_000
EXCLUDE = {"spaceinvaders_s137_maxabs"}

# Mnih et al. 2013, Table 1
PAPER = {
    "Pong": {"Random": -20.4, "Human": -3, "DQN": 20, "DQN Best": 21},
    "Breakout": {"Random": 1.2, "Human": 31, "DQN": 168, "DQN Best": 225},
    "Seaquest": {"Random": 110, "Human": 28010, "DQN": 1705, "DQN Best": 1740},
    "SpaceInvaders": {"Random": 179, "Human": 3690, "DQN": 581, "DQN Best": 1075},
}

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888",
    "lines.linewidth": 1.6, "font.size": 9, "legend.frameon": False,
})


def binned_reward(run):
    log = pd.read_csv(RUNS / run / "train_log.csv")
    return log.groupby(log.step // BIN * BIN + BIN)["episode_reward"].mean()


def maxq(run):
    return pd.read_csv(EVAL / f"{run}_maxq.csv").set_index("step")["avg_max_q"]


def runs_of(game, mode="clip"):
    return sorted(p.parent.name for p in RUNS.glob(f"{game.lower()}_s*_{mode}*/ckpt_final.pt")
                  if p.parent.name not in EXCLUDE
                  and json.loads((p.parent / "config.json").read_text())["total_steps"] == 10_000_000)


def plot_band(ax, series, color, label):
    df = pd.concat(series, axis=1).dropna()
    x, m = df.index / 1e6, df.mean(axis=1)
    ax.plot(x, m, color=color, label=label)
    if df.shape[1] > 1:
        ax.fill_between(x, df.min(axis=1), df.max(axis=1), color=color, alpha=0.18, lw=0)


def fig_main():
    fig, axes = plt.subplots(2, 4, figsize=(12, 5), constrained_layout=True)
    for j, game in enumerate(GAMES):
        runs = runs_of(game)
        n = len(runs)
        label = f"{n} seed{'s' if n > 1 else ''}" + (" (mean, min–max)" if n > 1 else "")
        plot_band(axes[0, j], [binned_reward(r) for r in runs], COLORS[0], label)
        axes[0, j].axhline(PAPER[game]["DQN"], color="#666", ls="--", lw=1)
        axes[0, j].text(0.1, PAPER[game]["DQN"], "paper DQN", va="bottom", fontsize=8, color="#555")
        axes[0, j].set_title(game)
        axes[0, j].legend(loc="lower right", fontsize=8)
        plot_band(axes[1, j], [maxq(r) for r in runs], COLORS[0], label)
        axes[1, j].set_xlabel("training steps (M)")
        if game == "Seaquest":
            axes[1, j].set_yscale("log")
            axes[1, j].set_title("log scale (seed 194 diverged)", fontsize=8, color="#555")
    axes[0, 0].set_ylabel("avg. episode reward\n(training, per 100k steps)")
    axes[1, 0].set_ylabel("avg. max Q\n(held-out states)")
    fig.savefig(OUT / "fig_main.png", dpi=200)
    plt.close(fig)


def table():
    rows = []
    for game in GAMES:
        rnd = json.loads((EVAL / f"random_{game}.json").read_text())
        ours = [json.loads((EVAL / f"{r}.json").read_text()) for r in runs_of(game)]
        means = [o["mean"] for o in ours]
        row = {"Game": game, "Random (ours)": rnd["mean"], **{f"{k} (paper)": v for k, v in PAPER[game].items()},
               "DQN (ours)": np.mean(means), "DQN seeds": " / ".join(f"{m:.1f}" for m in means),
               "DQN Best (ours)": max(o["best"] for o in ours)}
        rows.append(row)
    extra = []
    for run in [r for g in GAMES for r in runs_of(g, "maxabs")]:
        if (EVAL / f"{run}.json").exists():
            o = json.loads((EVAL / f"{run}.json").read_text())
            extra.append({"Run": run, "Mean": o["mean"], "Std": o["std"], "Best": o["best"]})
    df = pd.DataFrame(rows).set_index("Game")
    md = df.to_markdown(floatfmt=".1f") + "\n"
    if extra:
        md += "\n" + pd.DataFrame(extra).set_index("Run").to_markdown(floatfmt=".1f") + "\n"
    (OUT / "table.md").write_text(md)
    df.drop(columns="DQN seeds").to_latex(OUT / "table.tex", float_format="%.1f")
    print(md)


fig_main()
def fig_scaling():
    games = [g for g in GAMES if runs_of(g, "maxabs")]
    if not games:
        return
    fig, axes = plt.subplots(1, len(games), figsize=(4 * len(games), 3.2), constrained_layout=True, squeeze=False)
    for ax, game in zip(axes[0], games):
        for mode, label, c in [("clip", "clip (paper)", COLORS[0]), ("maxabs", "max-abs scaling (ours)", COLORS[1])]:
            runs = runs_of(game, mode)
            plot_band(ax, [binned_reward(r) for r in runs], c, f"{label}, {len(runs)} seed(s)")
        ax.set_title(game)
        ax.set_xlabel("training steps (M)")
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("avg. episode reward (training)")
    fig.savefig(OUT / "fig_reward_scaling.png", dpi=200)
    plt.close(fig)


fig_scaling()
table()
