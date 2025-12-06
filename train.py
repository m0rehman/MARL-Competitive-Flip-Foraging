"""
training script for competitive foraging agents

usage:
    python train.py --timesteps 500000 --save_dir models_lstm --log_dir logs_lstm
    python train.py --timesteps 500000 --save_dir models_mlp --log_dir logs_mlp --no-lstm
"""
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from environment import CompetitiveForagingEnv, ENV_CONFIG
import supersuit as ss
import os
import argparse
import json

try:
    from sb3_contrib import RecurrentPPO
    HAS_RECURRENT = True
except ImportError:
    HAS_RECURRENT = False
    print("warning: sb3-contrib not installed, falling back to mlp")


class TrainingCallback(BaseCallback):
    """logs metrics for learning curves"""
    
    def __init__(self, eval_freq=5000, log_dir="logs"):
        super().__init__()
        self.eval_freq = eval_freq
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        self.log_data = {
            "timesteps": [],
            "mean_reward": [],
            "mean_gems": [],
            "mean_flips": [],
            "episodes": [],
        }
        
        self.ep_rewards = []
        self.ep_gems = []
        self.ep_flips = []
        self.total_episodes = 0
        
        self.env_rewards = {}
        self.env_gems = {}
        self.env_flips = {}
    
    def _on_step(self):
        infos = self.locals.get('infos', [])
        rewards = self.locals.get('rewards', [])
        dones = self.locals.get('dones', [])
        
        if infos is None:
            infos = []
        if rewards is None:
            rewards = []
        if dones is None:
            dones = []
            
        for i, (info, rew, done) in enumerate(zip(infos, rewards, dones)):
            if i not in self.env_rewards:
                self.env_rewards[i] = 0
                self.env_gems[i] = 0
                self.env_flips[i] = 0
            
            self.env_rewards[i] += rew
            
            if isinstance(info, dict):
                self.env_gems[i] += info.get('gems', 0)
                if info.get('flipped', False):
                    self.env_flips[i] += 1
                    
                if done or 'terminal_observation' in info:
                    self.ep_rewards.append(self.env_rewards[i])
                    self.ep_gems.append(self.env_gems[i])
                    self.ep_flips.append(self.env_flips[i])
                    self.total_episodes += 1
                    
                    self.env_rewards[i] = 0
                    self.env_gems[i] = 0
                    self.env_flips[i] = 0
        
        if self.n_calls % self.eval_freq == 0:
            if len(self.ep_rewards) > 0:
                mean_reward = np.mean(self.ep_rewards[-100:])
                mean_gems = np.mean(self.ep_gems[-100:])
                mean_flips = np.mean(self.ep_flips[-100:])
            else:
                mean_reward = 0
                mean_gems = 0
                mean_flips = 0
            
            self.log_data["timesteps"].append(self.n_calls)
            self.log_data["mean_reward"].append(float(mean_reward))
            self.log_data["mean_gems"].append(float(mean_gems))
            self.log_data["mean_flips"].append(float(mean_flips))
            self.log_data["episodes"].append(self.total_episodes)
            
            print(f"step {self.n_calls:>7,} | ep {self.total_episodes:>5} | "
                  f"reward {mean_reward:>7.2f} | gems {mean_gems:>5.1f} | flips {mean_flips:>4.1f}")
            
            with open(f"{self.log_dir}/training_log.json", 'w') as f:
                json.dump(self.log_data, f, indent=2)
        
        return True
    
    def _on_training_end(self):
        with open(f"{self.log_dir}/training_log.json", 'w') as f:
            json.dump(self.log_data, f, indent=2)
        print(f"\nlog saved: {self.log_dir}/training_log.json")
        print(f"total episodes: {self.total_episodes}")


def train(timesteps=500000, save_dir="models", log_dir="logs", use_lstm=True):
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    policy_type = "lstm" if use_lstm and HAS_RECURRENT else "mlp"
    
    print(f"\n--- training {policy_type} policy ---")
    print(f"timesteps: {timesteps:,}")
    print(f"save dir: {save_dir}")
    print(f"log dir: {log_dir}")
    print()
    
    # create vectorized environment
    env = CompetitiveForagingEnv(**ENV_CONFIG)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, num_vec_envs=8, num_cpus=1, base_class="stable_baselines3")
    
    callback = TrainingCallback(eval_freq=5000, log_dir=log_dir)
    
    if use_lstm and HAS_RECURRENT:
        model = RecurrentPPO(
            "MlpLstmPolicy", env,
            learning_rate=3e-4,
            n_steps=128,
            batch_size=128,
            n_epochs=10,
            gamma=0.99,
            ent_coef=0.05,
            verbose=0,
            policy_kwargs={
                "lstm_hidden_size": 64,
                "n_lstm_layers": 1,
                "net_arch": dict(pi=[64], vf=[64])
            }
        )
    else:
        model = PPO(
            "MlpPolicy", env,
            learning_rate=3e-4,
            n_steps=256,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            ent_coef=0.05,
            verbose=0,
            policy_kwargs={"net_arch": [64, 64]}
        )
    
    model.learn(total_timesteps=timesteps, callback=callback, progress_bar=True)
    model.save(f"{save_dir}/ppo_model")
    
    print(f"\nmodel saved: {save_dir}/ppo_model.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=500000)
    parser.add_argument("--save_dir", type=str, default="models")
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--no-lstm", action="store_true", help="use mlp instead of lstm")
    args = parser.parse_args()
    
    train(args.timesteps, args.save_dir, args.log_dir, use_lstm=not args.no_lstm)
