import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from network.q_netwok import Qnetwork
from game_emulation.game_env import make_game_env

p = argparse.ArgumentParser()
p.add_argument("--game", default="Pong")
p.add_argument("--frames", type=int, default=200)
p.add_argument("ckpts", nargs="+")
args = p.parse_args()

env = make_game_env(args.game, 1)
obs, _ = env.reset()
states = []
for _ in range(args.frames):
    obs, *_ = env.step(env.action_space.sample())
    states.append(np.asarray(obs))
x = torch.as_tensor(np.stack(states))

for path in args.ckpts:
    q = Qnetwork(env.action_space.n)
    q.load_state_dict(torch.load(path, map_location="cpu")["model"])
    h, alive = x.float() / 255.0, []
    with torch.no_grad():
        for m in q._model:
            h = m(h)
            if isinstance(m, torch.nn.ReLU):
                alive.append(f"{(h.reshape(len(h), -1) > 0).any(0).float().mean():.3f}")
    print(f"{path}  alive per ReLU: {alive}")
