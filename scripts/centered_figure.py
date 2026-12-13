import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from network.evaluation import avg_max_q, load_q  # noqa: E402

RUNS = {"centered (main runs)": ("runs/seaquest_s194_clip", "#257de0"),
        "non-centered": ("runs/seaquest_s194_noncentered", "#f47230")}
MAX_STEP = 1_000_000

states = np.load("runs/heldout/Seaquest.npy")
x = torch.as_tensor(states[:1000], device="cuda")
fig, (ax_q, ax_a) = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)

for label, (run, color) in RUNS.items():
    steps, qs, alive = [], [], []
    for c in sorted(Path(run).glob("ckpt_0*.pt")):
        step = torch.load(c, map_location="cpu", weights_only=False)["step"]
        if step > MAX_STEP:
            break
        q = load_q(c, 18)
        with torch.no_grad():
            h = q._model[:6](x.float() / 255.0)
        steps.append(step / 1e6)
        qs.append(avg_max_q(q, states))
        alive.append((h > 0).any(0).float().mean().item() * 100)
    ax_q.plot(steps, qs, color=color, label=label, marker="o", ms=3)
    ax_a.plot(steps, alive, color=color, label=label, marker="o", ms=3)
    print(label, [f"{s:.2f}:{v:.0f}" for s, v in zip(steps, qs)])

ax_q.set_yscale("log")
ax_q.set_ylabel("avg. max Q (held-out states, log)")
ax_a.set_ylabel("alive units in FC layer (%)")
ax_a.set_ylim(0, None)
for ax in (ax_q, ax_a):
    ax.set_xlabel("training steps (M)")
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
ax_q.legend(frameon=False)
fig.suptitle("Seaquest, seed 194: centered vs. non-centered RMSprop")
fig.savefig("results/fig_centered.png", dpi=200)
