# Setup

## Requirements

- Python **3.12** (the system Python 3.14 may lack prebuilt wheels for `ale-py` / `torch`)
- NVIDIA GPU with a recent driver (tested target: GTX 1650, 4 GB, driver with CUDA 13.x support)
- Free RAM: a few GB for the replay buffer (250k–500k transitions)

## Install

```bash
conda create -n dqn python=3.12 -y
conda activate dqn

# 1. PyTorch with CUDA, from PyTorch's own index
#    (plain `pip install torch` may give a CPU-only or mismatched build)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. Everything else
pip install -r requirements.txt
```

## Verify

GPU is visible to PyTorch (should print `True` and the GPU name):

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Atari environment works (should print `(210, 160, 3) Discrete(6)`):

```bash
python -c "import gymnasium as gym, ale_py; gym.register_envs(ale_py); e = gym.make('ALE/Pong-v5', frameskip=1, repeat_action_probability=0.0); print(e.reset(seed=0)[0].shape, e.action_space)"
```

## Notes

- Gymnasium 1.x needs `gym.register_envs(ale_py)` before `ALE/...` environments can be created.
- `ALE/*-v5` defaults to frame skip 4 and sticky actions (p = 0.25). The 2013 paper used neither,
  so create envs with `frameskip=1, repeat_action_probability=0.0` and do the frame skip in the wrapper.
- `ale-py` ≥ 0.9 ships the Atari ROMs; no separate ROM install is needed.
