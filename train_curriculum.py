
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback

from cube_gym import RubiksCubeEnv

torch.set_num_threads(1)

DEPTH = 3
TRAIN_STEPS = 50000

output_dir = f"results/curriculum_depth{DEPTH}"
os.makedirs(output_dir, exist_ok=True)

# Create harder training environment
env = Monitor(
    RubiksCubeEnv(
        scramble_depth=DEPTH,
        seed=42,
        reward_shaping=False
    )
)

# Separate evaluation environment
eval_env = Monitor(
    RubiksCubeEnv(
        scramble_depth=DEPTH,
        seed=2000,
        reward_shaping=False
    )
)

# Load the successful depth-1 model
model = DQN.load(
    "results/curriculum_depth2/best_model",
    env=env,
    device="cpu",
    exploration_fraction=0.8,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.1
)
# Measure performance before further training
def evaluate(model, depth, episodes=200):
    test_env = RubiksCubeEnv(
        scramble_depth=depth,
        seed=3000
    )

    successes = 0

    for i in range(episodes):
        obs, _ = test_env.reset(seed=3000 + i)
        done = False

        while not done:
            action, _ = model.predict(
                obs, deterministic=True
            )

            obs, reward, terminated, truncated, info = (
                test_env.step(int(action))
            )

            done = terminated or truncated

        successes += int(info["solved"])

    test_env.close()
    return successes / episodes * 100


print("\n=== BEFORE CURRICULUM TRAINING ===")

for depth in [1, 2, 3, 4, 5, 6]:
    rate = evaluate(model, depth)
    print(f"Depth {depth}: {rate:.1f}%")


# Save the best model during depth-2 training
callback = EvalCallback(
    eval_env,
    best_model_save_path=output_dir,
    log_path=output_dir,
    eval_freq=1000,
    n_eval_episodes=200,
    deterministic=True,
    verbose=1
)

# Continue training the existing neural network
model.learn(
    total_timesteps=TRAIN_STEPS,
    callback=callback,
    reset_num_timesteps=True
)

model.save(f"{output_dir}/final_model")

# Generate learning curve
data = np.load(f"{output_dir}/evaluations.npz")

timesteps = data["timesteps"]
rewards = data["results"]
lengths = data["ep_lengths"]

successes = (rewards + 0.01 * lengths) > 0.5
solve_rates = successes.mean(axis=1) * 100

plt.figure(figsize=(10, 5))
plt.plot(timesteps, solve_rates, marker="o")
plt.xlabel("Additional Training Timesteps")
plt.ylabel("Solve Rate (%)")
plt.title(f"Curriculum Learning - Depth {DEPTH}")
plt.ylim(0, 105)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{output_dir}/learning_curve.png", dpi=200)
plt.close()

print("\n=== CURRICULUM TRAINING RESULTS ===")

for t, rate in zip(timesteps, solve_rates):
    print(f"Timesteps: {t:>7} | Solve rate: {rate:.1f}%")

print(f"\nBest solve rate: {max(solve_rates):.1f}%")
print(f"Final solve rate: {solve_rates[-1]:.1f}%")

# Evaluate the best checkpoint across depths
best_model = DQN.load(
    f"{output_dir}/best_model",
    device="cpu"
)

print("\n=== AFTER CURRICULUM TRAINING ===")

for depth in [1, 2, 3, 4, 5, 6]:
    rate = evaluate(best_model, depth)
    print(f"Depth {depth}: {rate:.1f}%")

env.close()
eval_env.close()

print("\nCurriculum training complete!")
