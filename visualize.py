"""
create gif visualizations of agent gameplay

usage:
    python visualize.py --agent ppo --model models_lstm/ppo_model --opponent heuristic
"""
from environment import CompetitiveForagingEnv, ENV_CONFIG
from agents import NeverFlipAgent, HeuristicAgent, AggressiveHeuristicAgent, PPOAgent, RandomAgent
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter
import os
import argparse


def create_gif(agent_0, agent_1, output_path, seed=42, fps=5):
    """create gif of one episode"""
    env = CompetitiveForagingEnv(**ENV_CONFIG)
    obs, _ = env.reset(seed=seed)
    
    if hasattr(agent_0, 'reset'):
        agent_0.reset()
    if hasattr(agent_1, 'reset'):
        agent_1.reset()
    
    frames = []
    
    while True:
        frames.append({
            'positions': {k: v.copy() for k, v in env.agent_positions.items()},
            'colors': env.agent_colors.copy(),
            'blue': env.blue_gems.copy(),
            'red': env.red_gems.copy(),
            'flip_zones': [fz.copy() for fz in env.flip_zones],
            'cooldowns': env.flip_zone_cooldowns.copy(),
            'uses': env.flip_zone_uses.copy(),
            'step': env.timestep,
            'flips': env.total_flips,
            'collected': env.gems_collected.copy(),
            'ratio': env.current_red_ratio,
        })
        
        actions = {
            "agent_0": agent_0.predict(obs["agent_0"], deterministic=True)[0],
            "agent_1": agent_1.predict(obs["agent_1"], deterministic=True)[0],
        }
        obs, _, terms, _, infos = env.step(actions)
        frames[-1]['flip_happened'] = any(info.get('flipped') for info in infos.values())
        
        if all(terms.values()):
            break
    
    # add final frame
    frames.append({
        'positions': {k: v.copy() for k, v in env.agent_positions.items()},
        'colors': env.agent_colors.copy(),
        'blue': env.blue_gems.copy(),
        'red': env.red_gems.copy(),
        'flip_zones': [fz.copy() for fz in env.flip_zones],
        'cooldowns': env.flip_zone_cooldowns.copy(),
        'uses': env.flip_zone_uses.copy(),
        'step': env.timestep,
        'flips': env.total_flips,
        'collected': env.gems_collected.copy(),
        'flip_happened': False,
        'ratio': env.current_red_ratio,
    })
    
    fig, ax = plt.subplots(figsize=(8, 8))
    gs = env.grid_size
    
    def render(i):
        ax.clear()
        f = frames[min(i, len(frames)-1)]
        
        ax.set_xlim(-0.5, gs - 0.5)
        ax.set_ylim(-0.5, gs - 0.5)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3)
        
        c0 = 'BLUE' if f['colors']['agent_0'] == 0 else 'RED'
        c1 = 'BLUE' if f['colors']['agent_1'] == 0 else 'RED'
        score_diff = f['collected']['agent_0'] - f['collected']['agent_1']
        
        if score_diff == 0:
            lead = "TIE"
        elif score_diff > 0:
            lead = f"{agent_0.name} +{score_diff}"
        else:
            lead = f"{agent_1.name} +{-score_diff}"
        
        title = f"Step {f['step']} | Flips: {f['flips']} | {lead}\n"
        title += f"{agent_0.name}({c0}): {f['collected']['agent_0']} | "
        title += f"{agent_1.name}({c1}): {f['collected']['agent_1']}"
        ax.set_title(title, fontsize=11)
        
        # highlight flip frame
        ax.set_facecolor('#FFFF88' if f.get('flip_happened') else 'white')
        
        # draw gems
        for x, y in f['blue']:
            ax.add_patch(plt.Circle((y, x), 0.3, color='blue', alpha=0.7))
        for x, y in f['red']:
            ax.add_patch(plt.Circle((y, x), 0.3, color='red', alpha=0.7))
        
        # draw flip zones
        for j, fz in enumerate(f['flip_zones']):
            avail = f['cooldowns'][j] == 0 and f['uses'][j] < env.max_flips_per_zone
            ax.add_patch(plt.Rectangle((fz[1]-0.4, fz[0]-0.4), 0.8, 0.8, 
                                        facecolor='gold' if avail else 'gray', 
                                        edgecolor='black', alpha=0.7))
            ax.text(fz[1], fz[0], 'F', ha='center', va='center', fontweight='bold')
        
        # draw agents
        for agent in ['agent_0', 'agent_1']:
            pos = f['positions'][agent]
            color = 'blue' if f['colors'][agent] == 0 else 'red'
            label = '0' if agent == 'agent_0' else '1'
            ax.add_patch(plt.Rectangle((pos[1]-0.35, pos[0]-0.35), 0.7, 0.7, 
                                        facecolor=color, edgecolor='white', linewidth=2))
            ax.text(pos[1], pos[0], label, ha='center', va='center', 
                   color='white', fontweight='bold', fontsize=12)
        
        ax.text(0.02, 0.02, f"Blue: {len(f['blue'])} | Red: {len(f['red'])} | Ratio: {f.get('ratio', 0.7):.0%}", 
               transform=ax.transAxes, fontsize=9)
    
    anim = animation.FuncAnimation(fig, render, frames=len(frames), interval=1000/fps)
    anim.save(output_path, writer=PillowWriter(fps=fps))
    plt.close()
    
    final = frames[-1]
    if final['collected']['agent_0'] > final['collected']['agent_1']:
        winner = agent_0.name
    elif final['collected']['agent_1'] > final['collected']['agent_0']:
        winner = agent_1.name
    else:
        winner = "TIE"
    
    print(f"saved {output_path}: {len(frames)} frames, {final['flips']} flips, "
          f"{final['collected']['agent_0']}-{final['collected']['agent_1']} -> {winner}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", type=str, default="ppo", 
                        choices=["ppo", "heuristic", "neverflip", "aggressive", "random"])
    parser.add_argument("--opponent", type=str, default="heuristic", 
                        choices=["heuristic", "neverflip", "aggressive", "random"])
    parser.add_argument("--model", type=str, default="models/ppo_model")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--output", type=str, default="gifs")
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    
    agent_map = {
        "heuristic": HeuristicAgent(),
        "neverflip": NeverFlipAgent(),
        "aggressive": AggressiveHeuristicAgent(),
        "random": RandomAgent(),
    }
    
    if args.agent == "ppo":
        agent_0 = PPOAgent(args.model)
    else:
        agent_0 = agent_map[args.agent]
    
    agent_1 = agent_map.get(args.opponent, HeuristicAgent())
    
    print(f"creating gifs: {agent_0.name} vs {agent_1.name}")
    
    for i in range(args.episodes):
        seed = 100 + i * 50
        output = f"{args.output}/{args.agent}_vs_{args.opponent}_ep{i+1}.gif"
        create_gif(agent_0, agent_1, output, seed=seed)


if __name__ == "__main__":
    main()
