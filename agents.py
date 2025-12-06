"""
agents for competitive foraging environment
"""
import numpy as np
from stable_baselines3 import PPO

try:
    from sb3_contrib import RecurrentPPO
    HAS_RECURRENT = True
except ImportError:
    HAS_RECURRENT = False


class RandomAgent:
    """selects random actions"""
    name = "Random"
    
    def predict(self, obs, deterministic=False):
        return np.random.randint(0, 3), None
    
    def reset(self):
        pass


class NeverFlipAgent:
    """always goes to gems, never flips"""
    name = "NeverFlip"
    
    def predict(self, obs, deterministic=False):
        return 0, None
    
    def reset(self):
        pass


class HeuristicAgent:
    """
    flips when local wrong gems outnumber local correct gems
    adjusts threshold based on score differential
    """
    name = "Heuristic"
    
    def predict(self, obs, deterministic=False):
        metadata = obs[-12:]
        
        local_my = metadata[1]
        local_wrong = metadata[2]
        on_flip = metadata[3] > 0.5
        flip_avail = metadata[4] > 0.5
        score_diff = metadata[9]
        
        # more aggressive when losing
        flip_threshold = 0.05 if score_diff < -0.1 else 0.15
        
        if on_flip and local_wrong > local_my + flip_threshold:
            return 2, None  # flip
        
        go_flip_threshold = 0.1 if score_diff < -0.1 else 0.2
        if local_wrong > local_my + go_flip_threshold and flip_avail:
            return 1, None  # go_flip
        
        return 0, None  # go_gem
    
    def reset(self):
        pass


class AggressiveHeuristicAgent:
    """flips whenever possible if losing"""
    name = "Aggressive"
    
    def predict(self, obs, deterministic=False):
        metadata = obs[-12:]
        
        on_flip = metadata[3] > 0.5
        flip_avail = metadata[4] > 0.5
        score_diff = metadata[9]
        
        if on_flip and score_diff < 0:
            return 2, None
        
        if score_diff < -0.05 and flip_avail:
            return 1, None
        
        return 0, None
    
    def reset(self):
        pass


class PPOAgent:
    """wrapper for trained ppo or recurrent ppo model"""
    name = "PPO"
    
    def __init__(self, model_path: str):
        # try recurrent first, fall back to standard ppo
        try:
            if HAS_RECURRENT:
                self.model = RecurrentPPO.load(model_path)
                self.is_recurrent = True
                self.lstm_states = None
                self.episode_starts = np.array([True])
            else:
                raise Exception("recurrent not available")
        except:
            self.model = PPO.load(model_path)
            self.is_recurrent = False
    
    def predict(self, obs, deterministic=False):
        if self.is_recurrent:
            action, self.lstm_states = self.model.predict(
                obs, 
                state=self.lstm_states,
                episode_start=self.episode_starts,
                deterministic=deterministic
            )
            self.episode_starts = np.array([False])
            return int(action), None
        else:
            action, _ = self.model.predict(obs, deterministic=deterministic)
            return int(action), None
    
    def reset(self):
        """reset lstm states for new episode"""
        if self.is_recurrent:
            self.lstm_states = None
            self.episode_starts = np.array([True])
