import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from network.evaluation import avg_max_q, collect_heldout, evaluate, load_q
from network.q_netwok import Qnetwork
from game_emulation.game_env import make_game_env

GAMES = ["Pong", "Breakout", "Seaquest", "SpaceInvaders"]
RUNS, HELDOUT, OUT = Path("runs"), Path("runs/heldout"), Path("results/eval")
HELDOUT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def n_actions(game):
    env = make_game_env(game)
    n = env.action_space.n
    env.close()
    return n


def save(path, rewards, **extra):
    res = {"mean": float(np.mean(rewards)), "std": float(np.std(rewards)), "best": float(np.max(rewards)),
           "episodes": rewards, **extra}
    path.write_text(json.dumps(res, indent=1))
    print(f"{path.stem}: mean {res['mean']:.1f} best {res['best']:.1f}")


for game in GAMES:
    if not (HELDOUT / f"{game}.npy").exists():
        np.save(HELDOUT / f"{game}.npy", collect_heldout(game, 5000))
    if not (OUT / f"random_{game}.json").exists():
        save(OUT / f"random_{game}.json", evaluate(Qnetwork(n_actions(game)).cuda(), game, eps=1.0))

for run in sorted(RUNS.glob("*/ckpt_final.pt")):
    run = run.parent
    if run.name == "pong_test" or (OUT / f"{run.name}.json").exists():
        continue
    cfg = json.loads((run / "config.json").read_text())
    game, n = cfg["game"], n_actions(cfg["game"])
    states = np.load(HELDOUT / f"{game}.npy")

    with open(OUT / f"{run.name}_maxq.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "step", "avg_max_q"])
        for c in sorted(run.glob("ckpt_0*.pt"))[3::4]:
            step = torch.load(c, map_location="cpu", weights_only=False)["step"]
            w.writerow([int(c.stem.split("_")[1]), step, avg_max_q(load_q(c, n), states)])

    save(OUT / f"{run.name}.json", evaluate(load_q(run / "ckpt_final.pt", n), game), run=run.name, config=cfg)
