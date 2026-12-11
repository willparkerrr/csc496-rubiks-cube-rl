
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from simulator import CubeEnv, ACTIONS, SOLVED


class RubiksCubeEnv(gym.Env):
    def __init__(
        self,
        scramble_depth=1,
        max_steps=30,
        seed=0,
        reward_shaping=False
    ):
        super().__init__()

        self.cube = CubeEnv(
            scramble_depth=scramble_depth,
            max_steps=max_steps,
            seed=seed
        )

        self.reward_shaping = reward_shaping

        self.action_space = spaces.Discrete(12)
        self.observation_space = spaces.MultiDiscrete([6] * 24)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self.cube.rng.seed(seed)

        state, scramble = self.cube.reset()

        observation = np.array(state, dtype=np.int64)

        return observation, {"scramble": scramble}

    def correct_stickers(self, state):
        return sum(
            current == target
            for current, target in zip(state, SOLVED)
        )

    def step(self, action):
        previous_correct = self.correct_stickers(
            self.cube.state
        )

        state, reward, done, info = self.cube.step(
            ACTIONS[int(action)]
        )

        terminated = info["solved"]
        truncated = (
            self.cube.steps >= self.cube.max_steps
            and not terminated
        )

        if self.reward_shaping:
            current_correct = self.correct_stickers(state)

            reward += 0.05 * (
                current_correct - previous_correct
            )

        observation = np.array(state, dtype=np.int64)

        return observation, reward, terminated, truncated, info
