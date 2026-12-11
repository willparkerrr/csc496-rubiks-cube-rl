
import os
import random
import torch
import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from cube_gym import RubiksCubeEnv

torch.set_num_threads(1)

OUTPUT = "results/mixed_curriculum"
os.makedirs(OUTPUT, exist_ok=True)


# Environment with mixed scramble difficulties
class MixedCubeEnv(RubiksCubeEnv):

    def __init__(self, seed=42):
        super().__init__(
            scramble_depth=3,
            max_steps=6,
            seed=seed,
            reward_shaping=False
        )
        self.depth_rng = random.Random(seed)

    def reset(self, seed=None, options=None):

        if seed is not None:
            self.depth_rng.seed(seed)

        depth = self.depth_rng.choices(
            [1, 2, 3],
            weights=[15, 25, 60],
            k=1
        )[0]

        self.cube.scramble_depth = depth

        return super().reset(
            seed=seed,
            options=options
        )


# Evaluate using the original 30-move limit
def evaluate(model, depth, episodes=200, seed=5000):

    env = RubiksCubeEnv(
        scramble_depth=depth,
        max_steps=30
    )

    successes = 0
    lengths = []

    for i in range(episodes):

        obs, _ = env.reset(seed=seed + i)
        done = False
        steps = 0

        while not done:

            action, _ = model.predict(
                obs, deterministic=True
            )

            obs, reward, terminated, truncated, info = (
                env.step(int(action))
            )

            steps += 1
            done = terminated or truncated

        if info["solved"]:
            successes += 1
            lengths.append(steps)

    env.close()

    return successes / episodes * 100


# Evaluate and preserve the best model,
# including the original starting checkpoint.
class TrainingCallback(BaseCallback):

    def __init__(self):
        super().__init__()
        self.history = []
        self.best_score = -1

    def record_results(self, step):

        rates = [
            evaluate(self.model, depth)
            for depth in [1, 2, 3]
        ]

        self.history.append([step] + rates)

        print(
            f"Steps: {step:>6} | "
            f"Depth 1: {rates[0]:.1f}% | "
            f"Depth 2: {rates[1]:.1f}% | "
            f"Depth 3: {rates[2]:.1f}%"
        )

        # Reward improvement without forgetting
        score = np.mean(rates)

        if score > self.best_score:

            self.best_score = score

            self.model.save(
                f"{OUTPUT}/best_model"
            )

            print("New best model!")

    def _on_training_start(self):
        self.record_results(0)

    def _on_step(self):

        if self.n_calls % 1000 == 0:
            self.record_results(self.num_timesteps)

        return True


env = Monitor(MixedCubeEnv(seed=42))

# Start from our successful depth-2 model
model = DQN.load(
    "results/curriculum_depth2/best_model",
    env=env,
    device="cpu",
    learning_rate=1e-5,
    exploration_initial_eps=0.2,
    exploration_final_eps=0.05,
    exploration_fraction=0.8
)

callback = TrainingCallback()

print("\n=== MIXED CURRICULUM TRAINING ===")

model.learn(
    total_timesteps=50000,
    callback=callback,
    reset_num_timesteps=True
)

model.save(f"{OUTPUT}/final_model")

# Save learning curve data
history = np.array(callback.history)

np.savetxt(
    f"{OUTPUT}/learning_history.csv",
    history,
    delimiter=",",
    header="timesteps,depth1,depth2,depth3",
    comments=""
)

# Plot learning curves
plt.figure(figsize=(10, 5))

for i in range(1, 4):
    plt.plot(
        history[:, 0],
        history[:, i],
        label=f"Depth {i}"
    )

plt.xlabel("Additional Training Timesteps")
plt.ylabel("Solve Rate (%)")
plt.title("Mixed Curriculum Learning")
plt.ylim(0, 105)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT}/learning_curve.png",
    dpi=200
)

plt.close()

# Load the best model
best_model = DQN.load(
    f"{OUTPUT}/best_model",
    device="cpu"
)

original_model = DQN.load(
    "results/curriculum_depth2/best_model",
    device="cpu"
)

# Use different seeds for the final test
print("\n=== FINAL TEST COMPARISON ===")
print("Depth | Original | Mixed Curriculum")

results = []

for depth in range(1, 9):

    before = evaluate(
        original_model,
        depth,
        episodes=500,
        seed=9000
    )

    after = evaluate(
        best_model,
        depth,
        episodes=500,
        seed=9000
    )

    results.append([depth, before, after])

    print(
        f"{depth:>5} | "
        f"{before:>7.1f}% | "
        f"{after:>7.1f}%"
    )

np.savetxt(
    f"{OUTPUT}/comparison.csv",
    results,
    delimiter=",",
    header="depth,original,mixed",
    comments=""
)

env.close()

print("\nTraining complete!")
