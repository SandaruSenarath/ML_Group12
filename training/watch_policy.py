"""
watch_policy.py
----------------
Loads a trained PPO model and runs it in racetrack-v1 (with this project's
ENV_CONFIG) rendered live, so you can watch the trained policy drive.

Lives in training/, alongside train_ppo.py.

Usage:
    python watch_policy.py                       # uses best_model.zip, 5 episodes
    python watch_policy.py --model final_model    # watch the final model instead
    python watch_policy.py --episodes 10
    python watch_policy.py --video                # save .mp4 instead of a live window
"""

import argparse
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "ppo_highway"

# Make sure the project root (parent of training/ and environments/) is on
# sys.path, regardless of whether this script is run as
# `python training/watch_policy.py` or `python -m training.watch_policy`.
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import gymnasium as gym
import highway_env  # noqa: F401  (registers the highway-env environments)
from stable_baselines3 import PPO

from environments.highway_config import ENV_CONFIG

ENV_ID = "racetrack-v1"


def parse_args():
    parser = argparse.ArgumentParser(description="Watch the trained PPO racetrack policy.")
    parser.add_argument(
        "--model", default="best/best_model",
        help="Model to load, relative to models/ppo_highway/ (default: best/best_model). "
             "Use 'final_model' for the final checkpoint.",
    )
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to watch")
    parser.add_argument("--fps", type=float, default=15.0, help="Playback speed (frames per second)")
    parser.add_argument(
        "--video", action="store_true",
        help="Record .mp4 files to videos/ instead of opening a live window",
    )
    return parser.parse_args()


def build_env(video: bool):
    render_mode = "rgb_array" if video else "human"
    env = gym.make(ENV_ID, config=ENV_CONFIG, render_mode=render_mode)

    if video:
        from gymnasium.wrappers import RecordVideo
        video_dir = BASE_DIR / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        env = RecordVideo(env, video_folder=str(video_dir), episode_trigger=lambda e: True)

    return env


def main():
    args = parse_args()

    model_path = MODEL_DIR / args.model
    print(f"Loading PPO model from: {model_path}")
    model = PPO.load(str(model_path))

    env = build_env(args.video)

    for ep in range(1, args.episodes + 1):
        obs, info = env.reset()
        done = truncated = False
        total_reward = 0.0
        step = 0

        while not (done or truncated):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += float(reward)
            step += 1

            if not args.video:
                env.render()
                time.sleep(1.0 / args.fps)

        print(
            f"Episode {ep}/{args.episodes} | steps: {step} | reward: {total_reward:.2f} "
            f"| crashed: {info.get('crashed', 'n/a')}"
        )

    env.close()


if __name__ == "__main__":
    main()