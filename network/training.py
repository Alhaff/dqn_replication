import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import optim

from network.q_netwok import Qnetwork
from game_emulation.game_env import make_game_env
from game_emulation.expirience_buffer import ExpirienceBuffer


def epsilon(step: int, start: float = 1.0, end: float = 0.1, decay_steps: int = 1_000_000) -> float:
    return max(end, start - (start - end) * step / decay_steps)


def update(q, optimizer, buffer, batch_size, gamma, reward_mode, device):
    s, a, r, s2, done = (torch.as_tensor(x, device=device) for x in buffer.sample(batch_size, reward_mode))
    y = r + gamma * (~done).float() * q.frozen_forward(s2).max(1).values
    pred = q(s).gather(1, a[:, None]).squeeze(1)
    return q.backward(pred, y, optimizer)


def save_checkpoint(path, q, optimizer, step, cfg):
    torch.save({"model": q.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "config": cfg}, path)


def train(cfg: dict):
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    env = make_game_env(cfg["game"], cfg["seed"])
    buffer = ExpirienceBuffer(cfg["buffer_size"], cfg["seed"])
    q = Qnetwork(env.action_space.n).to(device)
    optimizer = optim.RMSprop(q.parameters(), lr=cfg["lr"], alpha=0.95, eps=0.01, centered=cfg["centered"])

    obs, _ = env.reset()
    episode, episode_reward, losses, updates = 0, 0.0, [], 0

    with open(out / "train_log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "episode", "episode_reward", "epsilon", "loss"])

        for step in range(cfg["total_steps"]):
            eps = epsilon(step, decay_steps=cfg["eps_decay_steps"])
            if step < cfg["learning_starts"] or rng.random() < eps:
                action = env.action_space.sample()
            else:
                state = torch.as_tensor(np.asarray(obs), device=device)[None]
                action = q.frozen_forward(state).argmax(1).item()

            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            buffer.add(obs[-1], action, reward, done)
            episode_reward += reward
            obs = next_obs

            if step >= cfg["learning_starts"] and step % cfg["train_every"] == 0:
                losses.append(update(q, optimizer, buffer, cfg["batch_size"], cfg["gamma"], cfg["reward_mode"], device))
                updates += 1
                if updates % cfg["ckpt_every"] == 0:
                    save_checkpoint(out / f"ckpt_{updates // cfg['ckpt_every']:04d}.pt", q, optimizer, step, cfg)

            if done:
                mean_loss = float(np.mean(losses)) if losses else float("nan")
                log.writerow([step, episode, episode_reward, eps, mean_loss])
                f.flush()
                print(f"step {step:>9}  ep {episode:>5}  reward {episode_reward:>7.1f}  eps {eps:.3f}  loss {mean_loss:.4f}")
                obs, _ = env.reset()
                episode, episode_reward, losses = episode + 1, 0.0, []

    save_checkpoint(out / "ckpt_final.pt", q, optimizer, cfg["total_steps"], cfg)
    env.close()


def parse_args() -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--game", default="Pong")
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--total-steps", type=int, default=10_000_000)
    p.add_argument("--buffer-size", type=int, default=250_000)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eps-decay-steps", type=int, default=1_000_000)
    p.add_argument("--learning-starts", type=int, default=50_000)
    p.add_argument("--train-every", type=int, default=1)
    p.add_argument("--ckpt-every", type=int, default=50_000, help="updates per epoch/checkpoint")
    p.add_argument("--reward-mode", choices=["clip", "maxabs"], default="clip")
    p.add_argument("--non-centered", dest="centered", action="store_false")
    p.add_argument("--out-dir", default="runs/dqn")
    return vars(p.parse_args())


if __name__ == "__main__":
    train(parse_args())
