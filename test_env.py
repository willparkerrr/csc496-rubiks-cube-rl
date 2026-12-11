
from gymnasium.utils.env_checker import check_env
from cube_gym import RubiksCubeEnv

env = RubiksCubeEnv()

check_env(env)

print("Gymnasium environment valid!")
