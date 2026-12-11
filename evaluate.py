
from stable_baselines3 import DQN
from cube_gym import RubiksCubeEnv
from simulator import ACTIONS
import numpy as np

model = DQN.load(
    "results/improved/best_model",
    device="cpu"
)

env = RubiksCubeEnv(scramble_depth=1)

successes = 0
solution_lengths = []
episodes = 120

for i in range(episodes):
    obs, info = env.reset(seed=1000 + i)

    scramble = info["scramble"]
    moves = []
    done = False

    while not done:
        action, _ = model.predict(
            obs, deterministic=True
        )

        action = int(action)
        moves.append(ACTIONS[action])

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    if info["solved"]:
        successes += 1
        solution_lengths.append(len(moves))

    if i < 10:
        print(f"Scramble: {scramble}")
        print(f"Agent moves: {moves}")
        print(f"Solved: {info['solved']}")
        print()

print("=== EVALUATION RESULTS ===")
print(f"Total episodes: {episodes}")
print(f"Successful solves: {successes}")
print(f"Solve rate: {successes / episodes:.2%}")

if solution_lengths:
    print(f"Average moves: {np.mean(solution_lengths):.2f}")

env.close()
