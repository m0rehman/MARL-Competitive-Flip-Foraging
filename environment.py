"""
competitive foraging environment with strategic reward flipping

two agents compete to collect gems in a partially observable gridworld.
flip zones allow agents to swap both agents color assignments globally.
"""
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv
from typing import Dict, Optional, Tuple
import heapq


# environment configuration
ENV_CONFIG = dict(
    grid_size=12,
    obs_radius=3,
    max_steps=200,
    flip_cost=-0.15,
    flip_cooldown=12,
    max_flips_per_zone=6,
    base_red_ratio=0.7,
    ratio_variance=0.2,
    gem_reward=1.0,
    opponent_gem_penalty=-0.3,
    win_bonus=5.0,
    lose_penalty=-5.0,
)


def a_star(start: Tuple[int, int], goal: Tuple[int, int], grid_size: int) -> Optional[int]:
    """a star pathfinding, returns first action toward goal"""
    if start == goal:
        return None
    
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    counter = 0
    open_set = []
    
    for action, (dx, dy) in enumerate(directions):
        nx, ny = start[0] + dx, start[1] + dy
        if 0 <= nx < grid_size and 0 <= ny < grid_size:
            h = abs(nx - goal[0]) + abs(ny - goal[1])
            heapq.heappush(open_set, (1 + h, counter, (nx, ny), action))
            counter += 1
    
    visited = {start}
    
    while open_set:
        f, _, pos, first_action = heapq.heappop(open_set)
        if pos == goal:
            return first_action
        if pos in visited:
            continue
        visited.add(pos)
        g = f - (abs(pos[0] - goal[0]) + abs(pos[1] - goal[1]))
        for dx, dy in directions:
            nx, ny = pos[0] + dx, pos[1] + dy
            if 0 <= nx < grid_size and 0 <= ny < grid_size and (nx, ny) not in visited:
                heapq.heappush(open_set, (g + 1 + abs(nx - goal[0]) + abs(ny - goal[1]), counter, (nx, ny), first_action))
                counter += 1
    return None


class CompetitiveForagingEnv(ParallelEnv):
    """
    competitive multi-agent foraging environment
    
    actions:
        0: go_gem - pathfind to nearest correct color gem
        1: go_flip - pathfind to nearest available flip zone
        2: flip - activate flip zone if standing on one
    
    observation:
        7x7 spatial window with 4 channels plus 12 metadata values
    """
    
    metadata = {"render_modes": ["human"], "name": "competitive_foraging"}
    
    def __init__(self, render_mode: Optional[str] = None, **kwargs):
        super().__init__()
        
        config = {**ENV_CONFIG, **kwargs}
        self.grid_size = config['grid_size']
        self.obs_radius = config['obs_radius']
        self.max_steps = config['max_steps']
        self.flip_cost = config['flip_cost']
        self.flip_cooldown = config['flip_cooldown']
        self.max_flips_per_zone = config['max_flips_per_zone']
        self.base_red_ratio = config['base_red_ratio']
        self.ratio_variance = config['ratio_variance']
        self.gem_reward = config['gem_reward']
        self.opponent_gem_penalty = config['opponent_gem_penalty']
        self.win_bonus = config['win_bonus']
        self.lose_penalty = config['lose_penalty']
        self.render_mode = render_mode
        
        self.possible_agents = ["agent_0", "agent_1"]
        self.agents = self.possible_agents[:]
        
        self._action_spaces = {agent: spaces.Discrete(3) for agent in self.possible_agents}
        
        # observation: 7x7x4 spatial + 12 metadata
        obs_dim = 2 * self.obs_radius + 1
        obs_size = obs_dim * obs_dim * 4 + 12
        self._observation_spaces = {
            agent: spaces.Box(low=-1, high=1, shape=(obs_size,), dtype=np.float32)
            for agent in self.possible_agents
        }
        
        self.last_seen_opponent = {}
        
    def observation_space(self, agent):
        return self._observation_spaces[agent]
    
    def action_space(self, agent):
        return self._action_spaces[agent]
    
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        
        self.agent_positions = {
            "agent_0": np.array([0, 0]),
            "agent_1": np.array([self.grid_size - 1, self.grid_size - 1])
        }
        self.agent_colors = {"agent_0": 0, "agent_1": 1}
        
        self.flip_zones = [np.array([3, 3]), np.array([8, 8]), np.array([6, 5])]
        self.flip_zone_cooldowns = [0, 0, 0]
        self.flip_zone_uses = [0, 0, 0]
        
        # stochastic gem distribution
        self.current_red_ratio = np.clip(
            self.base_red_ratio + np.random.uniform(-self.ratio_variance, self.ratio_variance),
            0.5, 0.9
        )
        self._generate_gems()
        
        self.timestep = 0
        self.total_flips = 0
        self.gems_collected = {"agent_0": 0, "agent_1": 0}
        self.agents = self.possible_agents[:]
        
        self.last_seen_opponent = {
            "agent_0": {"pos": None, "time": 0},
            "agent_1": {"pos": None, "time": 0}
        }
        
        return {agent: self._get_observation(agent) for agent in self.agents}, {agent: {} for agent in self.agents}
    
    def _generate_gems(self):
        """generate gems with clustered placement"""
        self.blue_gems = set()
        self.red_gems = set()
        
        forbidden = {(0, 0), (self.grid_size-1, self.grid_size-1)}
        for fz in self.flip_zones:
            forbidden.add(tuple(fz))
        
        total_gems = 65
        num_red = int(total_gems * self.current_red_ratio)
        num_blue = total_gems - num_red
        
        # cluster centers with slight randomization
        red_centers = [
            (2 + np.random.randint(-1, 2), 2 + np.random.randint(-1, 2)),
            (3 + np.random.randint(-1, 2), 8 + np.random.randint(-1, 2)),
            (9 + np.random.randint(-1, 2), 9 + np.random.randint(-1, 2)),
            (8 + np.random.randint(-1, 2), 3 + np.random.randint(-1, 2)),
        ]
        
        blue_centers = [
            (1 + np.random.randint(-1, 2), 6 + np.random.randint(-1, 2)),
            (10 + np.random.randint(-1, 2), 5 + np.random.randint(-1, 2)),
        ]
        
        red_per_cluster = num_red // len(red_centers)
        for cx, cy in red_centers:
            self._place_cluster(cx, cy, red_per_cluster, self.red_gems, forbidden)
        
        blue_per_cluster = num_blue // len(blue_centers)
        for cx, cy in blue_centers:
            self._place_cluster(cx, cy, blue_per_cluster, self.blue_gems, forbidden)
    
    def _place_cluster(self, cx, cy, count, gem_set, forbidden):
        """place gems in a gaussian cluster around center"""
        placed = 0
        for _ in range(count * 50):
            x = cx + int(np.clip(np.random.randn() * 2.0, -4, 4))
            y = cy + int(np.clip(np.random.randn() * 2.0, -4, 4))
            if (0 <= x < self.grid_size and 0 <= y < self.grid_size and
                (x, y) not in self.blue_gems and (x, y) not in self.red_gems and 
                (x, y) not in forbidden):
                gem_set.add((x, y))
                placed += 1
                if placed >= count:
                    break
    
    def _get_observation(self, agent: str) -> np.ndarray:
        """build observation for agent"""
        pos = self.agent_positions[agent]
        other = "agent_1" if agent == "agent_0" else "agent_0"
        r = self.obs_radius
        obs_dim = 2 * r + 1
        window_area = obs_dim * obs_dim
        
        # spatial channels: blue gems, red gems, flip zones, opponent
        channels = np.zeros((obs_dim, obs_dim, 4), dtype=np.float32)
        opponent_visible = False
        local_blue = 0
        local_red = 0
        
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                wx, wy = pos[0] + dx, pos[1] + dy
                ox, oy = dx + r, dy + r
                if 0 <= wx < self.grid_size and 0 <= wy < self.grid_size:
                    if (wx, wy) in self.blue_gems:
                        channels[ox, oy, 0] = 1.0
                        local_blue += 1
                    if (wx, wy) in self.red_gems:
                        channels[ox, oy, 1] = 1.0
                        local_red += 1
                    for i, fz in enumerate(self.flip_zones):
                        if wx == fz[0] and wy == fz[1]:
                            avail = self.flip_zone_cooldowns[i] == 0 and self.flip_zone_uses[i] < self.max_flips_per_zone
                            channels[ox, oy, 2] = 1.0 if avail else 0.3
                    if wx == self.agent_positions[other][0] and wy == self.agent_positions[other][1]:
                        channels[ox, oy, 3] = 1.0
                        opponent_visible = True
                        self.last_seen_opponent[agent]["pos"] = self.agent_positions[other].copy()
                        self.last_seen_opponent[agent]["time"] = self.timestep
        
        my_color = self.agent_colors[agent]
        local_my_gems = local_blue if my_color == 0 else local_red
        local_wrong_gems = local_red if my_color == 0 else local_blue
        
        on_flip = any(np.array_equal(pos, fz) for fz in self.flip_zones)
        flip_avail = any(self.flip_zone_cooldowns[i] == 0 and self.flip_zone_uses[i] < self.max_flips_per_zone 
                        for i in range(len(self.flip_zones)))
        
        my_gems = self.gems_collected[agent]
        opp_gems = self.gems_collected[other]
        score_diff = (my_gems - opp_gems) / 30.0
        
        # last seen opponent direction
        last_seen = self.last_seen_opponent[agent]
        if last_seen["pos"] is not None:
            dx = (last_seen["pos"][0] - pos[0]) / self.grid_size
            dy = (last_seen["pos"][1] - pos[1]) / self.grid_size
        else:
            dx, dy = 0, 0
        
        metadata = np.array([
            float(my_color == 0),
            local_my_gems / window_area,
            local_wrong_gems / window_area,
            float(on_flip),
            float(flip_avail),
            float(opponent_visible),
            self.timestep / self.max_steps,
            my_gems / 30.0,
            opp_gems / 30.0,
            score_diff,
            dx,
            dy,
        ], dtype=np.float32)
        
        return np.concatenate([channels.flatten(), metadata])
    
    def step(self, actions: Dict[str, int]):
        rewards = {agent: 0.0 for agent in self.agents}
        infos = {agent: {"flipped": False, "gems": 0} for agent in self.agents}
        
        # process actions
        for agent in self.agents:
            action = actions[agent]
            pos = tuple(self.agent_positions[agent])
            
            if action == 0:  # go_gem
                my_gems = self.blue_gems if self.agent_colors[agent] == 0 else self.red_gems
                if my_gems:
                    target = min(my_gems, key=lambda g: abs(g[0]-pos[0]) + abs(g[1]-pos[1]))
                    move = a_star(pos, target, self.grid_size)
                    if move is not None:
                        self._move(agent, move)
                            
            elif action == 1:  # go_flip
                avail = [(i, tuple(fz)) for i, fz in enumerate(self.flip_zones) 
                        if self.flip_zone_cooldowns[i] == 0 and self.flip_zone_uses[i] < self.max_flips_per_zone]
                if avail:
                    target = min(avail, key=lambda x: abs(x[1][0]-pos[0]) + abs(x[1][1]-pos[1]))[1]
                    move = a_star(pos, target, self.grid_size)
                    if move is not None:
                        self._move(agent, move)
                            
            elif action == 2:  # flip
                for i, fz in enumerate(self.flip_zones):
                    if (tuple(self.agent_positions[agent]) == tuple(fz) and 
                        self.flip_zone_cooldowns[i] == 0 and 
                        self.flip_zone_uses[i] < self.max_flips_per_zone):
                        for a in self.agents:
                            self.agent_colors[a] = 1 - self.agent_colors[a]
                        self.flip_zone_cooldowns[i] = self.flip_cooldown
                        self.flip_zone_uses[i] += 1
                        rewards[agent] += self.flip_cost
                        infos[agent]["flipped"] = True
                        self.total_flips += 1
                        break
                else:
                    rewards[agent] -= 0.1  # invalid flip penalty
        
        # collect gems
        for agent in self.agents:
            other = "agent_1" if agent == "agent_0" else "agent_0"
            pos = tuple(self.agent_positions[agent])
            
            if self.agent_colors[agent] == 0 and pos in self.blue_gems:
                self.blue_gems.remove(pos)
                rewards[agent] += self.gem_reward
                rewards[other] += self.opponent_gem_penalty
                infos[agent]["gems"] = 1
                self.gems_collected[agent] += 1
            elif self.agent_colors[agent] == 1 and pos in self.red_gems:
                self.red_gems.remove(pos)
                rewards[agent] += self.gem_reward
                rewards[other] += self.opponent_gem_penalty
                infos[agent]["gems"] = 1
                self.gems_collected[agent] += 1
        
        # update cooldowns
        for i in range(len(self.flip_zone_cooldowns)):
            if self.flip_zone_cooldowns[i] > 0:
                self.flip_zone_cooldowns[i] -= 1
        
        self.timestep += 1
        done = (len(self.blue_gems) == 0 and len(self.red_gems) == 0) or self.timestep >= self.max_steps
        
        # end of episode bonuses
        if done:
            for agent in self.agents:
                other = "agent_1" if agent == "agent_0" else "agent_0"
                if self.gems_collected[agent] > self.gems_collected[other]:
                    rewards[agent] += self.win_bonus
                elif self.gems_collected[agent] < self.gems_collected[other]:
                    rewards[agent] += self.lose_penalty
        
        return (
            {agent: self._get_observation(agent) for agent in self.agents},
            rewards,
            {agent: done for agent in self.agents},
            {agent: self.timestep >= self.max_steps for agent in self.agents},
            infos
        )
    
    def _move(self, agent: str, action: int):
        """move agent in direction"""
        deltas = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        new_pos = self.agent_positions[agent] + np.array(deltas[action])
        if 0 <= new_pos[0] < self.grid_size and 0 <= new_pos[1] < self.grid_size:
            self.agent_positions[agent] = new_pos
    
    def render(self):
        if self.render_mode != "human":
            return
        print(f"\nstep {self.timestep} | flips: {self.total_flips} | ratio: {self.current_red_ratio:.0%} red")
        print(f"blue gems: {len(self.blue_gems)} | red gems: {len(self.red_gems)}")
        print(f"score: agent_0={self.gems_collected['agent_0']} vs agent_1={self.gems_collected['agent_1']}")
        display = np.full((self.grid_size, self.grid_size), '.', dtype=str)
        for x, y in self.blue_gems:
            display[x, y] = 'B'
        for x, y in self.red_gems:
            display[x, y] = 'R'
        for i, fz in enumerate(self.flip_zones):
            avail = self.flip_zone_cooldowns[i] == 0 and self.flip_zone_uses[i] < self.max_flips_per_zone
            display[fz[0], fz[1]] = 'F' if avail else 'x'
        for agent in self.agents:
            pos = self.agent_positions[agent]
            display[pos[0], pos[1]] = '0' if agent == "agent_0" else '1'
        for row in display:
            print(' '.join(row))
