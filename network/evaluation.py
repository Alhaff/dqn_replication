import numpy as np
import torch

from network.q_netwok import Qnetwork
from game_emulation.game_env import make_game_env


def load_q(ckpt_path, n_actions, device="cuda"):
    q = Qnetwork(n_actions).to(device)
    q.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model"])
    q.eval()
    return q


def evaluate(q, game, episodes=30, eps=0.05, seed=0, device="cuda", mode=None):
    env = make_game_env(game, seed, mode)
    rng = np.random.default_rng(seed)

    rewards = []
    for _ in range(episodes):
        obs, _ = env.reset()
        total, done = 0.0, False
        while not done:
            if rng.random() < eps:
                action = env.action_space.sample()
            else:
                state = torch.as_tensor(np.asarray(obs), device=device)[None]
                action = q.frozen_forward(state).argmax(1).item()
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        rewards.append(total)
    env.close()
    return rewards


def collect_heldout(game, n_states, seed=0):
    env = make_game_env(game, seed)
    obs, _ = env.reset()
    states = []
    while len(states) < n_states:
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        states.append(np.asarray(obs))
        if terminated or truncated:
            obs, _ = env.reset()
    env.close()
    return np.stack(states)


def avg_max_q(q, states, device="cuda", batch=1000):
    total = 0.0
    for i in range(0, len(states), batch):
        x = torch.as_tensor(states[i:i + batch], device=device)
        total += q.frozen_forward(x).max(1).values.sum().item()
    return total / len(states)


if __name__ == "__main__":
    env = make_game_env("Seaquest")
    n = env.action_space.n
    env.close()
    dqn = load_q("runs/seaquest_s137_clip/ckpt_final.pt", n)
    evaluate(dqn, "Seaquest", episodes=1, seed=2, mode="human")
