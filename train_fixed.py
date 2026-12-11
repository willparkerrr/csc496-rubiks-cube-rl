
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback

from cube_gym import RubiksCubeEnv

torch.set_num_threads(1)

OUTPUT = "results/fixed_depth2"
os.makedirs(OUTPUT, exist_ok=True)

# Train directly on two-move scrambles
env = Monitor(
    RubiksCubeEnv(
        scramble_depth=2,
        seed=42,
        reward_shaping=False
    )
)

eval_env = Monitor(
    RubiksCubeEnv(
        scramble_depth=2,
        seed=2000,
        reward_shaping=False
    )
)

# Start from a completely untrained network
model = DQN(
    "MlpPolicy",
    env,
    learning_rate=1e-4,
    buffer_size=300000,
    learning_starts=1000,
    batch_size=64,
    gamma=0.99,
    exploration_fraction=0.8,
    exploration_final_eps=0.1,
    policy_kwargs={"net_arch": [256, 256]},
    seed=42,
    device="cpu",
    verbose=0
)

callback = EvalCallback(
    eval_env,
    best_model_save_path=OUTPUT,
    log_path=OUTPUT,
    eval_freq=1000,
    n_eval_episodes=200,
    deterministic=True,
    verbose=1
)

model.learn(
    total_timesteps=36000,
    callback=callback
)

model.save(f"{OUTPUT}/final_model")

# Extract evaluation history
data = np.load(f"{OUTPUT}/evaluations.npz")

timesteps = data["timesteps"]
rewards = data["results"]
lengths = data["ep_lengths"]

successes = (rewards + 0.01 * lengths) > 0.5
solve_rates = successes.mean(axis=1) * 100

# Generate learning curve
plt.figure(figsize=(10, 5))
plt.plot(timesteps, solve_rates, marker="o")
plt.xlabel("Training Timesteps")
plt.ylabel("Solve Rate (%)")
plt.title("Fixed-Depth DQN Training")
plt.ylim(0, 105)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/learning_curve.png", dpi=200)
plt.close()

print("\n=== FIXED DQN RESULTS ===")

for t, rate in zip(timesteps, solve_rates):
    print(f"Steps: {t:>6} | Solve rate: {rate:.1f}%")

print(f"Best solve rate: {max(solve_rates):.1f}%")
print(f"Final solve rate: {solve_rates[-1]:.1f}%")

env.close()
eval_env.close()

print("Training complete!")
