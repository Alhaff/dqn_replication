import gymnasium as gym
import ale_py
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

gym.register_envs(ale_py)

FRAME_SKIP = {"SpaceInvaders": 3}
DEFAULT_FRAME_SKIP = 4
STACK = 4


def make_game_env(game: str, seed: int | None = None, render_mode: str | None = None) -> gym.Env:
    env = gym.make(
        f"ALE/{game}-v5",
        frameskip=1,
        repeat_action_probability=0.0,
        full_action_space=False,
        render_mode=render_mode
    )
    env = AtariPreprocessing(
        env,
        noop_max=0,
        frame_skip=FRAME_SKIP.get(game, DEFAULT_FRAME_SKIP),
        screen_size=84,
        terminal_on_life_loss=False,
        grayscale_obs=True,
        scale_obs=False
    )
    env = FrameStackObservation(env, STACK)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env
