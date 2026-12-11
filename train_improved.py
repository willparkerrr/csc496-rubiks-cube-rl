
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback

from cube_gym import RubiksCubeEnv

torch.set_num_threads(1)

os.makedirs("results/improved", exist_ok=True)

# Training environment
env = Monitor(
    RubiksCubeEnv(
        scramble_depth=1,
        seed=42,
        reward_shaping=False
    )
)

# Separate evaluation environment
eval_env = Monitor(
    RubiksCubeEnv(
        scramble_depth=1,
        seed=1000,
        reward_shaping=False
    )
)

# Evaluate periodically and save the best model
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="results/improved/",
    log_path="results/improved/",
    eval_freq=5000,
    n_eval_episodes=120,
    deterministic=True,
    verbose=1
)

model = DQN(
    "MlpPolicy",
    env,
    learning_rate=0.0001,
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

model.learn(
    total_timesteps=200000,
    callback=eval_callback
)

model.save("dqn_improved_final")

# Load evaluation history
data = np.load("results/improved/evaluations.npz")

timesteps = data["timesteps"]
rewards = data["results"]
lengths = data["ep_lengths"]

# Original reward:
# total_reward = solved_bonus - 0.01 * moves
successes = (rewards + 0.01 * lengths) > 0.5
solve_rates = successes.mean(axis=1) * 100

# Generate learning curve
plt.figure(figsize=(10, 5))
plt.plot(timesteps, solve_rates, marker="o", markersize=3)
plt.xlabel("Training Timesteps")
plt.ylabel("Solve Rate (%)")
plt.title("DQN Learning Curve - Scramble Depth 1")
plt.ylim(0, 105)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/improved/learning_curve.png", dpi=200)

print("\n=== TRAINING RESULTS ===")

for t, rate in zip(timesteps, solve_rates):
    print(f"Timesteps: {t:>7} | Solve rate: {rate:.1f}%")

print(f"\nBest solve rate: {max(solve_rates):.1f}%")
print(f"Final solve rate: {solve_rates[-1]:.1f}%")

env.close()
eval_env.close()

print("Training complete!")
