
from pathlib import Path

import highway_env
import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

from environments.highway_config import ENV_CONFIG

from stable_baselines3.common.vec_env import SubprocVecEnv
import torch

# Configuration
SEED = 42

# Change this value for each benchmark
N_ENVS = 8

# Short benchmark
TOTAL_TIMESTEPS = 200_000

# Keep rollout batch size constant
ROLLOUT_BATCH_SIZE = 4096
N_STEPS = ROLLOUT_BATCH_SIZE // N_ENVS

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models" / "ppo_highway"
LOG_DIR = BASE_DIR / "logs" / "ppo_highway"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


def main():


    torch.set_num_threads(1)

    env = make_vec_env(
        "racetrack-v1",
        n_envs=N_ENVS,
        seed=SEED,
        env_kwargs={"config": ENV_CONFIG},
        wrapper_class=OffRoadPenaltyWrapper,
        wrapper_kwargs={"penalty": 5.0},
        vec_env_cls=SubprocVecEnv
    )

    # Separate evaluation environment
    eval_env = make_vec_env(
        "racetrack-v1",
        n_envs=1,
        seed=SEED + 1000,
        env_kwargs={"config": ENV_CONFIG},
        wrapper_class=OffRoadPenaltyWrapper,
        wrapper_kwargs={"penalty": 5.0},
        vec_env_cls=SubprocVecEnv
    )

    # Evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(MODEL_DIR / "best"),
        log_path=str(LOG_DIR / "evaluations"),
        eval_freq=max(10_000 // N_ENVS, 1),
        n_eval_episodes=10,
        deterministic=True,
        render=False
    )

    # PPO model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=N_STEPS,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        seed=SEED,
        device="cpu",
        tensorboard_log=str(LOG_DIR)
    )

    print("Starting PPO training...")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=eval_callback,
        tb_log_name="PPO",
        progress_bar=True
    )

    # Save final model
    model.save(str(MODEL_DIR / "final_model"))

    print("Training completed!")
    print(f"Model saved at: {MODEL_DIR}")

    env.close()
    eval_env.close()


class OffRoadPenaltyWrapper(gym.Wrapper):
    """Adds an extra penalty on the exact step the vehicle leaves the road,
    on top of highway-env's built-in reward=0 for that step."""

    def __init__(self, env, penalty: float = 5.0):
        super().__init__(env)
        self.penalty = penalty

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = float(reward)
        if not self.env.unwrapped.vehicle.on_road:  # type: ignore[attr-defined]
            reward -= self.penalty
        return obs, reward, terminated, truncated, info

    
if __name__ == "__main__":
    main()
