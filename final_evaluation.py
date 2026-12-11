
import os
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import DQN
from cube_gym import RubiksCubeEnv

torch.set_num_threads(1)

OUTPUT = "results/final"
os.makedirs(OUTPUT, exist_ok=True)

EPISODES = 500
DEPTHS = range(1, 9)
TEST_SEED = 12000


# Evaluate any agent, including random
def evaluate(model, depth):

    env = RubiksCubeEnv(
        scramble_depth=depth,
        max_steps=30,
        reward_shaping=False
    )

    rng = np.random.default_rng(TEST_SEED + depth)

    successes = 0
    solution_lengths = []
    returns = []

    for i in range(EPISODES):

        obs, _ = env.reset(seed=TEST_SEED + i)

        done = False
        steps = 0
        total_reward = 0

        while not done:

            if model is None:
                action = rng.integers(0, 12)
            else:
                action, _ = model.predict(
                    obs, deterministic=True
                )

            obs, reward, terminated, truncated, info = (
                env.step(int(action))
            )

            steps += 1
            total_reward += reward
            done = terminated or truncated

        if info["solved"]:
            successes += 1
            solution_lengths.append(steps)

        returns.append(total_reward)

    env.close()

    return {
        "solve_rate": successes / EPISODES * 100,
        "avg_moves": (
            float(np.mean(solution_lengths))
            if solution_lengths else float("nan")
        ),
        "avg_return": float(np.mean(returns))
    }


# Load our trained agents
models = {
    "Random": None,

    "Fixed DQN": DQN.load(
        "results/fixed_depth2/best_model",
        device="cpu"
    ),

    "Depth-1 DQN": DQN.load(
        "results/improved/best_model",
        device="cpu"
    ),

    "Curriculum DQN": DQN.load(
        "results/curriculum_depth2/best_model",
        device="cpu"
    )
}

results = {}

print("\n=== FINAL EXPERIMENTAL RESULTS ===")

for name, model in models.items():

    results[name] = []

    print(f"\n{name}")
    print("Depth | Solve Rate | Avg Moves | Avg Return")

    for depth in DEPTHS:

        metrics = evaluate(model, depth)
        results[name].append(metrics)

        print(
            f"{depth:>5} | "
            f"{metrics['solve_rate']:>9.1f}% | "
            f"{metrics['avg_moves']:>9.2f} | "
            f"{metrics['avg_return']:>10.3f}"
        )


# Export all results to CSV
with open(f"{OUTPUT}/results.csv", "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "agent",
        "scramble_depth",
        "solve_rate",
        "avg_moves",
        "avg_return"
    ])

    for name, metrics_list in results.items():

        for depth, metrics in zip(DEPTHS, metrics_list):

            writer.writerow([
                name,
                depth,
                metrics["solve_rate"],
                metrics["avg_moves"],
                metrics["avg_return"]
            ])


# Generate three comparison graphs
plots = [
    (
        "solve_rate",
        "Solve Rate (%)",
        "Solve Rate vs. Scramble Length",
        "solve_rate.png"
    ),
    (
        "avg_moves",
        "Average Moves on Successful Episodes",
        "Solution Length vs. Scramble Length",
        "avg_moves.png"
    ),
    (
        "avg_return",
        "Average Episode Return",
        "Average Return vs. Scramble Length",
        "avg_return.png"
    )
]

for metric, ylabel, title, filename in plots:

    plt.figure(figsize=(10, 6))

    for name, metrics_list in results.items():

        values = [m[metric] for m in metrics_list]

        plt.plot(
            list(DEPTHS),
            values,
            marker="o",
            linewidth=2,
            label=name
        )

    plt.xlabel("Scramble Length")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(list(DEPTHS))

    if metric == "solve_rate":
        plt.ylim(0, 105)

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(f"{OUTPUT}/{filename}", dpi=300)
    plt.close()

print("\nAll results and graphs saved to results/final/")
