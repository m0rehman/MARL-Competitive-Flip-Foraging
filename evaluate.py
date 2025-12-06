"""
evaluation script for competitive foraging agents

usage:
    python evaluate.py --matches 500
    python evaluate.py --matches 500 --lstm models_lstm/ppo_model --mlp models_mlp/ppo_model
"""
from environment import CompetitiveForagingEnv, ENV_CONFIG
from agents import NeverFlipAgent, HeuristicAgent, AggressiveHeuristicAgent, PPOAgent, RandomAgent
import argparse
import numpy as np
import math

def run_match(agent_0, agent_1, env, seed):
    """run single match and return results"""
    obs, _ = env.reset(seed=seed)
    
    if hasattr(agent_0, 'reset'):
        agent_0.reset()
    if hasattr(agent_1, 'reset'):
        agent_1.reset()
    
    while True:
        actions = {
            "agent_0": agent_0.predict(obs["agent_0"], deterministic=True)[0],
            "agent_1": agent_1.predict(obs["agent_1"], deterministic=True)[0],
        }
        obs, _, terms, _, _ = env.step(actions)
        if all(terms.values()):
            break
    
    return env.gems_collected["agent_0"], env.gems_collected["agent_1"], env.total_flips


def run_matchup(agent_a, agent_b, num_matches=100):
    """run matches with position swapping for fairness"""
    env = CompetitiveForagingEnv(**ENV_CONFIG)
    
    wins_a, wins_b, ties = 0, 0, 0
    gems_a, gems_b = 0, 0
    total_flips = 0
    
    # first half: agent_a as agent_0
    for i in range(num_matches // 2):
        g0, g1, flips = run_match(agent_a, agent_b, env, seed=1000 + i)
        gems_a += g0
        gems_b += g1
        total_flips += flips
        if g0 > g1:
            wins_a += 1
        elif g1 > g0:
            wins_b += 1
        else:
            ties += 1
    
    # second half: swap positions
    for i in range(num_matches // 2):
        g0, g1, flips = run_match(agent_b, agent_a, env, seed=2000 + i)
        gems_b += g0
        gems_a += g1
        total_flips += flips
        if g0 > g1:
            wins_b += 1
        elif g1 > g0:
            wins_a += 1
        else:
            ties += 1
    
    return {
        "wins_a": wins_a, 
        "wins_b": wins_b, 
        "ties": ties,
        "avg_a": gems_a / num_matches, 
        "avg_b": gems_b / num_matches,
        "avg_flips": total_flips / num_matches
    }


def print_results_table(results, agent_names):
    """print tournament results as table"""
    print(f"\n{'agent a':<12} {'agent b':<12} {'a wins':>8} {'b wins':>8} {'ties':>6} {'a gems':>8} {'b gems':>8}")
    print("-" * 74)
    
    for (name_a, name_b), r in results.items():
        print(f"{name_a:<12} {name_b:<12} {r['wins_a']:>8} {r['wins_b']:>8} {r['ties']:>6} "
              f"{r['avg_a']:>8.1f} {r['avg_b']:>8.1f}")



def compute_significance(wins_a, wins_b, ties):
    """compute z-score for binomial test"""
    n = wins_a + wins_b  # exclude ties
    if n == 0:
        return 0, 1.0
    
    expected = n / 2
    observed = wins_a
    std = np.sqrt(n * 0.5 * 0.5)
    z = (observed - expected) / std if std > 0 else 0
    
    # two-tailed p-value approximation
    p = 2 * (1 - min(0.9999, 0.5 * (1 + math.erf(abs(z) / math.sqrt(2)))))
    
    return z, p

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matches", type=int, default=500)
    parser.add_argument("--lstm", type=str, default=None, help="path to lstm model")
    parser.add_argument("--mlp", type=str, default=None, help="path to mlp model")
    args = parser.parse_args()
    
    # setup agents
    agents = {
        "Random": RandomAgent(),
        "NeverFlip": NeverFlipAgent(),
        "Heuristic": HeuristicAgent(),
        "Aggressive": AggressiveHeuristicAgent(),
    }
    
    if args.lstm:
        try:
            agents["LSTM"] = PPOAgent(args.lstm)
            print(f"loaded lstm: {args.lstm}")
        except Exception as e:
            print(f"failed to load lstm: {e}")
    
    if args.mlp:
        try:
            agents["MLP"] = PPOAgent(args.mlp)
            print(f"loaded mlp: {args.mlp}")
        except Exception as e:
            print(f"failed to load mlp: {e}")
    
    print(f"\n--- evaluation: {args.matches} matches per matchup ---")
    
    results = {}
    
    # run ppo agents against baselines if loaded
    for ppo_name in ["LSTM", "MLP"]:
        if ppo_name not in agents:
            continue
        
        print(f"\n{ppo_name} vs baselines:")
        for baseline in ["Random", "NeverFlip", "Heuristic", "Aggressive"]:
            r = run_matchup(agents[ppo_name], agents[baseline], args.matches)
            results[(ppo_name, baseline)] = r
            win_rate = 100 * r["wins_a"] / args.matches
            print(f"  vs {baseline:<12}: {r['wins_a']:>4}-{r['wins_b']:>4}-{r['ties']:>3} ({win_rate:>5.1f}%)")
    
    # head to head if both loaded
    if "LSTM" in agents and "MLP" in agents:
        print(f"\nlstm vs mlp head to head:")
        r = run_matchup(agents["LSTM"], agents["MLP"], args.matches)
        results[("LSTM", "MLP")] = r
        
        z, p = compute_significance(r["wins_a"], r["wins_b"], r["ties"])
        
        print(f"  lstm wins: {r['wins_a']}")
        print(f"  mlp wins:  {r['wins_b']}")
        print(f"  ties:      {r['ties']}")
        print(f"  lstm avg gems: {r['avg_a']:.1f}")
        print(f"  mlp avg gems:  {r['avg_b']:.1f}")
        print(f"  z-score: {z:.2f}, p-value: {p:.4f}")
        
        if p < 0.05:
            winner = "lstm" if r["wins_a"] > r["wins_b"] else "mlp"
            print(f"  result: {winner} significantly better (p < 0.05)")
        else:
            print(f"  result: no significant difference")
    
    # baseline comparisons
    baseline_matchups = [
        ("Heuristic", "Random"),
        ("Heuristic", "NeverFlip"),
        ("Heuristic", "Aggressive"),
        ("Aggressive", "NeverFlip"),
    ]
    
    print("\nbaseline comparisons:")
    for name_a, name_b in baseline_matchups:
        if name_a in agents and name_b in agents:
            r = run_matchup(agents[name_a], agents[name_b], args.matches)
            results[(name_a, name_b)] = r
            win_rate = 100 * r["wins_a"] / args.matches
            print(f"  {name_a:<12} vs {name_b:<12}: {r['wins_a']:>4}-{r['wins_b']:>4} ({win_rate:>5.1f}%)")
    
    print()


if __name__ == "__main__":
    main()
