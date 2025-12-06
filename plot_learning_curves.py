"""
plot learning curves from training logs

usage:
    python plot_learning_curves.py --logs logs_lstm/training_log.json logs_mlp/training_log.json --labels LSTM MLP

WARNING: Issues with wrappers, doesn't generate accurate plots
"""
import json
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os


def smooth(data, window=5):
    """simple moving average"""
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window)/window, mode='valid')


def plot_curves(log_files, labels, output_dir="figures"):
    os.makedirs(output_dir, exist_ok=True)
    
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.size'] = 12
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
    
    # figure 1: mean episode reward
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i, (log_file, label) in enumerate(zip(log_files, labels)):
        with open(log_file, 'r') as f:
            data = json.load(f)
        
        timesteps = np.array(data['timesteps']) / 1000
        rewards = smooth(data['mean_reward'], window=3)
        timesteps_smooth = timesteps[:len(rewards)]
        
        ax.plot(timesteps_smooth, rewards, color=colors[i], linewidth=2, label=label)
    
    ax.set_xlabel('Timesteps (thousands)')
    ax.set_ylabel('Mean Episode Reward')
    ax.set_title('Training Progress: Episode Reward', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/learning_curve_reward.png', dpi=150)
    print(f"saved {output_dir}/learning_curve_reward.png")
    plt.close()
    
    # figure 2: mean gems collected
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i, (log_file, label) in enumerate(zip(log_files, labels)):
        with open(log_file, 'r') as f:
            data = json.load(f)
        
        timesteps = np.array(data['timesteps']) / 1000
        gems = smooth(data['mean_gems'], window=3)
        timesteps_smooth = timesteps[:len(gems)]
        
        ax.plot(timesteps_smooth, gems, color=colors[i], linewidth=2, label=label)
    
    ax.set_xlabel('Timesteps (thousands)')
    ax.set_ylabel('Mean Gems Collected')
    ax.set_title('Training Progress: Gems per Episode', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/learning_curve_gems.png', dpi=150)
    print(f"saved {output_dir}/learning_curve_gems.png")
    plt.close()
    
    # figure 3: flip frequency
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i, (log_file, label) in enumerate(zip(log_files, labels)):
        with open(log_file, 'r') as f:
            data = json.load(f)
        
        timesteps = np.array(data['timesteps']) / 1000
        flips = smooth(data['mean_flips'], window=3)
        timesteps_smooth = timesteps[:len(flips)]
        
        ax.plot(timesteps_smooth, flips, color=colors[i], linewidth=2, label=label)
    
    ax.set_xlabel('Timesteps (thousands)')
    ax.set_ylabel('Mean Flips per Episode')
    ax.set_title('Training Progress: Flip Behavior', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/learning_curve_flips.png', dpi=150)
    print(f"saved {output_dir}/learning_curve_flips.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", nargs='+', required=True, help="log files to plot")
    parser.add_argument("--labels", nargs='+', required=True, help="labels for each log")
    parser.add_argument("--output", type=str, default="figures")
    args = parser.parse_args()
    
    if len(args.logs) != len(args.labels):
        print("error: number of logs must match number of labels")
        return
    
    plot_curves(args.logs, args.labels, args.output)


if __name__ == "__main__":
    main()
