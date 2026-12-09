import numpy as np

STACK = 4


class ExpirienceBuffer:
    def __init__(self, N: int, seed: int | None = None):
        self._N = N
        self._pos = 0
        self._size = 0
        self._frames = np.empty((N, 84,84), dtype=np.uint8)
        self._actions = np.empty(N, dtype=np.int64)
        self._rewards = np.empty(N, dtype=np.float32)
        self._dones = np.empty(N, dtype=np.bool_)
        self._max_abs_reward = 0.0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    @property
    def max_abs_reward(self) -> float:
        return self._max_abs_reward

    def add(self, frame: np.ndarray, action: int, reward: float, done: bool) -> None:
        i = self._pos
        self._frames[i] = frame
        self._actions[i] = action
        self._rewards[i] = reward
        self._dones[i] = done
        self._max_abs_reward = max(self._max_abs_reward, abs(float(reward)))
        self._pos = (self._pos + 1) % self._N
        self._size = min(self._size + 1, self._N)

    def sample(self, batch_size: int = 32, reward_mode: str = "clip"):
        """
        Get a random sample from the expirience.

        returns: state, action, reward, next_state, was the game ended(done)
        """
        t = self._sample_indices(batch_size)

        raw = t[:, None] + np.arange(-STACK + 1, 2)
        idx = raw % self._N

        before = self._dones[idx[:, :STACK - 1]] | ((raw[:, :STACK - 1] < 0) & (self._size < self._N))
        before = np.flip(np.logical_or.accumulate(np.flip(before, axis=1), axis=1), axis=1)
        first_slot = idx[np.arange(batch_size), before.sum(axis=1)]
        idx[:, :STACK - 1] = np.where(before, first_slot[:, None], idx[:, :STACK - 1])

        window = self._frames[idx]
        s, s_next = window[:, :STACK], window[:, 1:]
        return s, self._actions[t], self._transform_rewards(self._rewards[t], reward_mode), s_next, self._dones[t]

    def _sample_indices(self, batch_size: int) -> np.ndarray:
        out = np.empty(0, dtype=np.int64)
        while len(out) < batch_size:
            t = self._rng.integers(0, self._size, size=2 * batch_size)
            age = (t - self._pos) % self._N if self._size == self._N else t
            ok = age != self._size - 1
            if self._size == self._N:
                ok &= age >= STACK - 1
            out = np.concatenate([out, t[ok]])
        return out[:batch_size]

    def _transform_rewards(self, r: np.ndarray, mode: str) -> np.ndarray:
        if mode == "clip":
            return np.clip(r, -1.0, 1.0)
        if mode == "maxabs":
            m = self._max_abs_reward
            return (r / m).astype(np.float32) if m > 0 else np.zeros_like(r)
        if mode == "raw":
            return r.copy()
        raise ValueError(f"unknown reward_mode {mode!r}")
