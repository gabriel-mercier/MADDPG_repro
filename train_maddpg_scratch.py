"""
MADDPG (Multi-Agent Deep Deterministic Policy Gradient) from scratch.
Based on the original paper: "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments"
by Lowe et al., 2017 (https://arxiv.org/abs/1706.02275)

Key ideas from the paper:
- Centralized training with decentralized execution (CTDE)
- Each agent has its own actor (policy) that only uses local observations
- Each agent has its own critic that uses global information (all observations and actions)
- Soft target updates for stability
- Experience replay buffer
"""

import os
import argparse
import random
from copy import deepcopy
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from pettingzoo.mpe import simple_speaker_listener_v4
from agilerl.vector.pz_async_vec_env import AsyncPettingZooVecEnv

from metrics.logger import ExperimentLogger


def set_seed(seed: int):
    """Set seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# Neural Network Architectures
# =============================================================================

class Actor(nn.Module):
    """
    Actor network (policy) for MADDPG.
    Maps local observation to continuous action.
    Uses tanh activation to bound actions in [-1, 1].
    """
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
        # Initialize weights (from paper: uniform initialization)
        self._init_weights()
    
    def _init_weights(self):
        for layer in [self.fc1, self.fc2]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        # Output layer with smaller weights
        nn.init.uniform_(self.fc3.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.fc3.bias)
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        # Sigmoid to bound actions in [0, 1] (matching PettingZoo action space)
        return torch.sigmoid(self.fc3(x))


class Critic(nn.Module):
    """
    Critic network (Q-function) for MADDPG.
    Centralized critic: takes ALL observations and ALL actions as input.
    Q(o_1, o_2, ..., o_n, a_1, a_2, ..., a_n)
    """
    def __init__(self, total_obs_dim: int, total_action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(total_obs_dim + total_action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
        self._init_weights()
    
    def _init_weights(self):
        for layer in [self.fc1, self.fc2]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.uniform_(self.fc3.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.fc3.bias)
    
    def forward(self, obs_all: torch.Tensor, actions_all: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs_all: Concatenated observations from all agents [batch, total_obs_dim]
            actions_all: Concatenated actions from all agents [batch, total_action_dim]
        Returns:
            Q-value [batch, 1]
        """
        x = torch.cat([obs_all, actions_all], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# =============================================================================
# Replay Buffer
# =============================================================================

class MultiAgentReplayBuffer:
    """
    Experience replay buffer for multi-agent setting.
    Stores transitions for all agents together.
    """
    def __init__(self, capacity: int, agent_ids: list, obs_dims: dict, action_dims: dict, device: torch.device):
        self.capacity = capacity
        self.agent_ids = agent_ids
        self.obs_dims = obs_dims
        self.action_dims = action_dims
        self.device = device
        
        self.buffer = []
        self.position = 0
    
    def push(self, obs: dict, actions: dict, rewards: dict, next_obs: dict, dones: dict):
        """
        Store a transition.
        All inputs are dicts: {agent_id: value}
        """
        transition = {
            'obs': {a: np.array(obs[a], dtype=np.float32) for a in self.agent_ids},
            'actions': {a: np.array(actions[a], dtype=np.float32) for a in self.agent_ids},
            'rewards': {a: np.array(rewards[a], dtype=np.float32) for a in self.agent_ids},
            'next_obs': {a: np.array(next_obs[a], dtype=np.float32) for a in self.agent_ids},
            'dones': {a: np.array(dones[a], dtype=np.float32) for a in self.agent_ids},
        }
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
        
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> dict:
        """
        Sample a batch of transitions.
        Returns dict of tensors for each agent.
        """
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        
        batch = {
            'obs': {a: [] for a in self.agent_ids},
            'actions': {a: [] for a in self.agent_ids},
            'rewards': {a: [] for a in self.agent_ids},
            'next_obs': {a: [] for a in self.agent_ids},
            'dones': {a: [] for a in self.agent_ids},
        }
        
        for idx in indices:
            transition = self.buffer[idx]
            for a in self.agent_ids:
                batch['obs'][a].append(transition['obs'][a])
                batch['actions'][a].append(transition['actions'][a])
                batch['rewards'][a].append(transition['rewards'][a])
                batch['next_obs'][a].append(transition['next_obs'][a])
                batch['dones'][a].append(transition['dones'][a])
        
        # Convert to tensors
        for key in batch:
            for a in self.agent_ids:
                batch[key][a] = torch.tensor(np.array(batch[key][a]), dtype=torch.float32, device=self.device)
        
        return batch
    
    def __len__(self):
        return len(self.buffer)


# =============================================================================
# Ornstein-Uhlenbeck Noise (from DDPG paper)
# =============================================================================

class OUNoise:
    """
    Ornstein-Uhlenbeck process for temporally correlated exploration.
    dx_t = theta * (mu - x_t) * dt + sigma * dW_t
    """
    def __init__(self, action_dim: int, mu: float = 0.0, theta: float = 0.15, 
                 sigma: float = 0.2, dt: float = 0.01):
        self.action_dim = action_dim
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.dt = dt
        self.reset()
    
    def reset(self):
        self.state = np.ones(self.action_dim) * self.mu
    
    def sample(self) -> np.ndarray:
        dx = self.theta * (self.mu - self.state) * self.dt + \
             self.sigma * np.sqrt(self.dt) * np.random.randn(self.action_dim)
        self.state = self.state + dx
        return self.state
    
    def set_sigma(self, sigma: float):
        self.sigma = sigma


# =============================================================================
# MADDPG Agent
# =============================================================================

class MADDPGAgent:
    """
    Single agent within MADDPG framework.
    Has its own actor (local) and critic (centralized).
    """
    def __init__(
        self,
        agent_id: str,
        obs_dim: int,
        action_dim: int,
        total_obs_dim: int,
        total_action_dim: int,
        lr_actor: float = 0.01,
        lr_critic: float = 0.01,
        gamma: float = 0.95,
        tau: float = 0.01,
        hidden_dim: int = 64,
        device: torch.device = torch.device("cpu"),
    ):
        self.agent_id = agent_id
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.device = device
        
        # Actor (policy): local observation -> action
        self.actor = Actor(obs_dim, action_dim, hidden_dim).to(device)
        self.actor_target = Actor(obs_dim, action_dim, hidden_dim).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        
        # Critic (Q-function): all observations + all actions -> Q-value
        self.critic = Critic(total_obs_dim, total_action_dim, hidden_dim).to(device)
        self.critic_target = Critic(total_obs_dim, total_action_dim, hidden_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # Exploration noise
        self.noise = OUNoise(action_dim)
    
    def get_action(self, obs: np.ndarray, training: bool = True) -> np.ndarray:
        """
        Select action based on current policy.
        Adds exploration noise during training.
        """
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)
        if obs_tensor.dim() == 1:
            obs_tensor = obs_tensor.unsqueeze(0)
        
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(obs_tensor).cpu().numpy()
        self.actor.train()
        
        if training:
            noise = self.noise.sample()
            action = action + noise
        
        # Clip to valid action range [0, 1] with small epsilon for float32 safety
        action = np.clip(action, 1e-6, 1.0 - 1e-6).astype(np.float32)
        return action.squeeze()
    
    def soft_update(self):
        """Soft update target networks: θ_target = τ*θ + (1-τ)*θ_target"""
        for target_param, param in zip(self.actor_target.parameters(), self.actor.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
        
        for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
    
    def reset_noise(self):
        self.noise.reset()


class MADDPG:
    """
    Multi-Agent DDPG algorithm.
    Coordinates multiple MADDPGAgents with centralized training.
    """
    def __init__(
        self,
        agent_ids: list,
        obs_dims: dict,
        action_dims: dict,
        lr_actor: float = 0.01,
        lr_critic: float = 0.01,
        gamma: float = 0.95,
        tau: float = 0.01,
        hidden_dim: int = 64,
        device: torch.device = torch.device("cpu"),
    ):
        self.agent_ids = agent_ids
        self.obs_dims = obs_dims
        self.action_dims = action_dims
        self.device = device
        
        # Total dimensions for centralized critic
        self.total_obs_dim = sum(obs_dims.values())
        self.total_action_dim = sum(action_dims.values())
        
        # Create agents
        self.agents = {}
        for agent_id in agent_ids:
            self.agents[agent_id] = MADDPGAgent(
                agent_id=agent_id,
                obs_dim=obs_dims[agent_id],
                action_dim=action_dims[agent_id],
                total_obs_dim=self.total_obs_dim,
                total_action_dim=self.total_action_dim,
                lr_actor=lr_actor,
                lr_critic=lr_critic,
                gamma=gamma,
                tau=tau,
                hidden_dim=hidden_dim,
                device=device,
            )
    
    def get_actions(self, obs: dict, training: bool = True) -> dict:
        """Get actions for all agents."""
        actions = {}
        for agent_id in self.agent_ids:
            actions[agent_id] = self.agents[agent_id].get_action(obs[agent_id], training)
        return actions
    
    def update(self, batch: dict):
        """
        Update all agents using sampled batch.
        Implements centralized training with decentralized execution.
        """
        # Concatenate all observations and actions for centralized critic
        obs_all = torch.cat([batch['obs'][a] for a in self.agent_ids], dim=-1)
        next_obs_all = torch.cat([batch['next_obs'][a] for a in self.agent_ids], dim=-1)
        actions_all = torch.cat([batch['actions'][a] for a in self.agent_ids], dim=-1)
        
        # Compute target actions using target actors
        with torch.no_grad():
            target_actions = []
            for agent_id in self.agent_ids:
                agent = self.agents[agent_id]
                next_obs_a = batch['next_obs'][agent_id]
                target_action_a = agent.actor_target(next_obs_a)
                target_actions.append(target_action_a)
            target_actions_all = torch.cat(target_actions, dim=-1)
        
        # Update each agent
        for agent_id in self.agent_ids:
            agent = self.agents[agent_id]
            
            # =====================
            # Update Critic
            # =====================
            # Q(s, a) for current state-action
            q_value = agent.critic(obs_all, actions_all)
            
            # Target Q-value: r + γ * Q_target(s', a')
            with torch.no_grad():
                target_q = agent.critic_target(next_obs_all, target_actions_all)
                # Use agent's own reward and done flag
                rewards = batch['rewards'][agent_id].unsqueeze(-1)
                dones = batch['dones'][agent_id].unsqueeze(-1)
                target_q = rewards + agent.gamma * target_q * (1 - dones)
            
            # Critic loss: MSE
            critic_loss = F.mse_loss(q_value, target_q)
            
            agent.critic_optimizer.zero_grad()
            critic_loss.backward()
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), 0.5)
            agent.critic_optimizer.step()
            
            # =====================
            # Update Actor
            # =====================
            # Compute current actions for all agents, but only this agent uses fresh policy
            current_actions = []
            for a_id in self.agent_ids:
                if a_id == agent_id:
                    # Use fresh action from current policy (for gradient)
                    current_actions.append(agent.actor(batch['obs'][agent_id]))
                else:
                    # Use stored actions for other agents (no gradient)
                    current_actions.append(batch['actions'][a_id])
            
            current_actions_all = torch.cat(current_actions, dim=-1)
            
            # Actor loss: -Q(s, a) (maximize Q)
            actor_loss = -agent.critic(obs_all, current_actions_all).mean()
            
            agent.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 0.5)
            agent.actor_optimizer.step()
        
        # Soft update all target networks
        for agent_id in self.agent_ids:
            self.agents[agent_id].soft_update()
    
    def reset_noise(self):
        """Reset exploration noise for all agents."""
        for agent in self.agents.values():
            agent.reset_noise()
    
    def set_noise_sigma(self, sigma: float):
        """Set exploration noise level for all agents."""
        for agent in self.agents.values():
            agent.noise.set_sigma(sigma)
    
    def save(self, path: str):
        """Save all agent models."""
        state = {
            'agent_ids': self.agent_ids,
            'obs_dims': self.obs_dims,
            'action_dims': self.action_dims,
        }
        for agent_id in self.agent_ids:
            agent = self.agents[agent_id]
            state[f'{agent_id}_actor'] = agent.actor.state_dict()
            state[f'{agent_id}_actor_target'] = agent.actor_target.state_dict()
            state[f'{agent_id}_critic'] = agent.critic.state_dict()
            state[f'{agent_id}_critic_target'] = agent.critic_target.state_dict()
        torch.save(state, path)
    
    def load(self, path: str):
        """Load all agent models."""
        state = torch.load(path, map_location=self.device)
        for agent_id in self.agent_ids:
            agent = self.agents[agent_id]
            agent.actor.load_state_dict(state[f'{agent_id}_actor'])
            agent.actor_target.load_state_dict(state[f'{agent_id}_actor_target'])
            agent.critic.load_state_dict(state[f'{agent_id}_critic'])
            agent.critic_target.load_state_dict(state[f'{agent_id}_critic_target'])


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate(maddpg: MADDPG, env, max_steps: int = 25, num_episodes: int = 5) -> float:
    """
    Evaluate MADDPG agents without exploration noise.
    Returns average reward over episodes.
    """
    total_rewards = []
    
    for _ in range(num_episodes):
        obs, info = env.reset()
        episode_reward = {a: 0.0 for a in maddpg.agent_ids}
        
        for _ in range(max_steps):
            actions = maddpg.get_actions(obs, training=False)
            obs, rewards, terminations, truncations, info = env.step(actions)
            
            for a in maddpg.agent_ids:
                episode_reward[a] += rewards[a]
            
            if any(terminations.values()) or any(truncations.values()):
                break
        
        # Mean reward across agents (like AgileRL)
        total_rewards.append(np.mean(list(episode_reward.values())))
    
    return float(np.mean(total_rewards))


# =============================================================================
# Main Training Loop
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MADDPG from scratch")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--max_episodes", type=int, default=25000, help="Max episodes")
    args = parser.parse_args()

    SEED = args.seed
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters (matching original MADDPG paper and AgileRL config)
    INIT_HP = {
        "ALGO": "MADDPG_scratch",
        "BATCH_SIZE": 1024,
        "LR_ACTOR": 0.01,
        "LR_CRITIC": 0.01,
        "GAMMA": 0.95,
        "TAU": 0.01,
        "MEMORY_SIZE": 1_000_000,
        "HIDDEN_DIM": 64,
    }

    # Noise schedule (same as AgileRL version)
    NOISE_START = 0.2
    NOISE_END = 0.01
    NOISE_DECAY_EPISODES = 15_000

    num_envs = 16

    def make_env(seed=None):
        env = simple_speaker_listener_v4.parallel_env(
            max_cycles=25,
            continuous_actions=True,
        )
        if seed is not None:
            env.reset(seed=seed)
        return env

    # Vectorized environment for training
    env = AsyncPettingZooVecEnv([lambda i=i: make_env(SEED + i) for i in range(num_envs)])
    test_env = make_env(SEED + num_envs)

    state, info = env.reset(seed=SEED)
    agent_ids = env.agents

    # Get observation and action dimensions
    obs_dims = {a: env.single_observation_space(a).shape[0] for a in agent_ids}
    action_dims = {a: env.single_action_space(a).shape[0] for a in agent_ids}

    print(f"Agents: {agent_ids}")
    print(f"Observation dims: {obs_dims}")
    print(f"Action dims: {action_dims}")

    # Initialize MADDPG
    maddpg = MADDPG(
        agent_ids=agent_ids,
        obs_dims=obs_dims,
        action_dims=action_dims,
        lr_actor=INIT_HP["LR_ACTOR"],
        lr_critic=INIT_HP["LR_CRITIC"],
        gamma=INIT_HP["GAMMA"],
        tau=INIT_HP["TAU"],
        hidden_dim=INIT_HP["HIDDEN_DIM"],
        device=device,
    )

    # Replay buffer
    buffer = MultiAgentReplayBuffer(
        capacity=INIT_HP["MEMORY_SIZE"],
        agent_ids=agent_ids,
        obs_dims=obs_dims,
        action_dims=action_dims,
        device=device,
    )

    # Logger (compatible with compare_metrics.py)
    experiment_name = f"{INIT_HP['ALGO']}_NS{NOISE_START}_NE{NOISE_END}_NDE{NOISE_DECAY_EPISODES}_envs{num_envs}_seed{SEED}"
    logger = ExperimentLogger(
        log_dir="results",
        experiment_name=experiment_name,
        hyperparams=INIT_HP,
        use_tensorboard=True
    )
    logger.log({"event": "start", "device": str(device)})

    # Training parameters
    max_episodes = args.max_episodes
    learning_delay = 500
    total_steps = 0
    total_episodes = 0

    scores = np.zeros((num_envs, len(agent_ids)), dtype=np.float32)
    score_history = deque(maxlen=300)

    print(f"Training MADDPG from scratch on {device}...")
    pbar = tqdm(total=max_episodes, unit="ep")
    added_samples = 0
    last_update = 0

    # Set initial noise
    maddpg.set_noise_sigma(NOISE_START)

    while total_episodes < max_episodes:
        # Get actions with exploration noise
        actions = {}
        for a in agent_ids:
            # Handle vectorized observations
            agent = maddpg.agents[a]
            obs_a = state[a]  # Shape: [num_envs, obs_dim]
            
            # Get actions for all environments
            obs_tensor = torch.tensor(obs_a, dtype=torch.float32, device=device)
            agent.actor.eval()
            with torch.no_grad():
                action = agent.actor(obs_tensor).cpu().numpy()
            agent.actor.train()
            
            # Add noise independently for each environment
            noise = np.array([agent.noise.sample() for _ in range(num_envs)])
            action = action + noise
            # Clip with epsilon and cast to float32 for environment compatibility
            action = np.clip(action, 1e-6, 1.0 - 1e-6).astype(np.float32)
            actions[a] = action

        # Environment step
        next_state, rewards, terminations, truncations, info = env.step(actions)

        # Store transitions for each environment
        for env_idx in range(num_envs):
            obs_i = {a: state[a][env_idx] for a in agent_ids}
            action_i = {a: actions[a][env_idx] for a in agent_ids}
            reward_i = {a: rewards[a][env_idx] for a in agent_ids}
            next_obs_i = {a: next_state[a][env_idx] for a in agent_ids}
            done_i = {a: float(terminations[a][env_idx] or truncations[a][env_idx]) for a in agent_ids}
            
            buffer.push(obs_i, action_i, reward_i, next_obs_i, done_i)

        added_samples += num_envs

        # Learn
        if (added_samples - last_update) >= 100 and len(buffer) >= INIT_HP["BATCH_SIZE"] and buffer.position > learning_delay:
            batch = buffer.sample(INIT_HP["BATCH_SIZE"])
            maddpg.update(batch)
            last_update = added_samples

        state = next_state
        total_steps += num_envs

        # Accumulate episode scores
        scores += np.array(list(rewards.values())).transpose()

        term_array = np.array(list(terminations.values())).transpose()
        trunc_array = np.array(list(truncations.values())).transpose()

        reset_noise_indices = []
        episodes_finished_this_step = 0

        for idx, (d, t) in enumerate(zip(term_array, trunc_array)):
            if np.any(d) or np.any(t):
                score_history.append(float(np.mean(scores[idx])))
                scores[idx] = 0
                reset_noise_indices.append(idx)
                episodes_finished_this_step += 1

        if episodes_finished_this_step > 0:
            total_episodes += episodes_finished_this_step
            pbar.update(episodes_finished_this_step)

            # Decay exploration noise
            noise_decay = max(NOISE_END, NOISE_START - (NOISE_START - NOISE_END) * (total_episodes / NOISE_DECAY_EPISODES))
            maddpg.set_noise_sigma(noise_decay)

            avg_score = float(np.mean(score_history)) if score_history else 0.0
            pbar.set_description(f"Score: {avg_score:.2f} | Steps: {total_steps} | Noise: {noise_decay:.3f}")

            try:
                logger.log_episode(
                    episode=total_episodes,
                    episode_reward=float(avg_score),
                    total_steps=int(total_steps),
                    added_samples=int(added_samples)
                )
            except Exception:
                pass

        # Reset noise for environments that finished
        if reset_noise_indices:
            maddpg.reset_noise()

        # Evaluation and checkpoint
        if total_episodes > 0 and added_samples // num_envs % 250 == 0:
            fitness = evaluate(maddpg, test_env, max_steps=25, num_episodes=5)
            tqdm.write(f"\n[Eval @ Ep {total_episodes}] Fitness: {fitness:.2f}")

            save_path = f"./models/MADDPG_scratch/simple_v3_ep_{total_episodes}.pt"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            maddpg.save(save_path)

            try:
                logger.log_checkpoint(
                    save_path,
                    episode=total_episodes,
                    fitness=float(fitness),
                    total_steps=int(total_steps)
                )
            except Exception:
                pass

    env.close()
    test_env.close()
    pbar.close()

    try:
        logger.log({"event": "finished", "total_episodes": int(total_episodes), "total_steps": int(total_steps)})
        logger.close()
    except Exception:
        pass

    print("Training finished!")
