
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from cube_gym import RubiksCubeEnv

torch.set_num_threads(1)

env = Monitor(
    RubiksCubeEnv(
        scramble_depth=1,
        seed=42,
        reward_shaping=True
    )
)

model = DQN(
    "MlpPolicy",
    env,
    learning_rate=1e-4,
    buffer_size=50000,
    learning_starts=1000,
    batch_size=64,
    gamma=0.99,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
    policy_kwargs={"net_arch": [256, 256]},
    seed=42,
    device="cpu",
    verbose=1
)

model.learn(total_timesteps=100_000)

model.save("dqn_shaped_depth1")

env.close()

print("Training complete!")
