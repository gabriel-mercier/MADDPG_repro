"""
DQN (Deep Q-Network) pour simple_speaker_listener avec actions discrètes.
Utilise AgileRL DQN.
"""
import os
import argparse
import random
from copy import deepcopy
from collections import deque

import numpy as np
import torch
from tensordict import TensorDict
from tqdm import tqdm

from pettingzoo.mpe import simple_speaker_listener_v4
from agilerl.vector.pz_async_vec_env import AsyncPettingZooVecEnv

try:
    from agilerl.algorithms import DQN
except Exception:
    from agilerl.algorithms.dqn import DQN

from agilerl.components.replay_buffer import ReplayBuffer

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


@torch.no_grad()
def eval_dqn(dqn_agents, test_env, max_steps=25, loop=10):
    """
    Évalue les agents DQN sur test_env non vectorisé.
    """
    returns = []

    for _ in range(loop):
        state, info = test_env.reset()
        agent_ids = test_env.agents
        ep_scores = {a: 0.0 for a in agent_ids}

        for _t in range(max_steps):
            action = {}
            for a in agent_ids:
                a_act = dqn_agents[a].get_action(state[a])
                if isinstance(a_act, torch.Tensor):
                    a_act = a_act.cpu().numpy()
                if hasattr(a_act, '__len__') and len(a_act) == 1:
                    a_act = int(a_act[0])
                else:
                    a_act = int(a_act)
                action[a] = a_act

            next_state, reward, termination, truncation, info = test_env.step(action)

            for a in agent_ids:
                ep_scores[a] += float(reward[a])

            state = next_state
            if any(termination.values()) or any(truncation.values()):
                break

        returns.append(float(np.mean(list(ep_scores.values()))))

    return float(np.mean(returns))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DQN (discrete actions)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--max_episodes", type=int, default=25000, help="Max episodes")
    args = parser.parse_args()

    SEED = args.seed
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    NET_CONFIG = {
        "latent_dim": 64,
        "encoder_config": {"hidden_size": [64], "activation": "ReLU"},
        "head_config": {"hidden_size": [64], "activation": "ReLU"}, 
    }

    INIT_HP = {
        "ALGO": "DQN",
        "BATCH_SIZE": 256,
        "LR": 0.0005,
        "GAMMA": 0.99,
        "MEMORY_SIZE": 100_000,
        "TAU": 0.005,
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY": 0.995,
    }

    EPS_START = INIT_HP["EPS_START"]
    EPS_END = INIT_HP["EPS_END"]
    EPS_DECAY_EPISODES = 15_000

    num_envs = 16
    max_episodes = args.max_episodes

    def make_env(seed=None):
        env = simple_speaker_listener_v4.parallel_env(
            max_cycles=25,
            continuous_actions=False,  # Actions discrètes pour DQN
        )
        if seed is not None:
            env.reset(seed=seed)
        return env

    env = AsyncPettingZooVecEnv([lambda i=i: make_env(SEED + i) for i in range(num_envs)])
    test_env = make_env(SEED + num_envs)

    state, info = env.reset(seed=SEED)
    agent_ids = env.agents
    INIT_HP["AGENT_IDS"] = agent_ids

    obs_spaces = {a: env.single_observation_space(a) for a in agent_ids}
    act_spaces = {a: env.single_action_space(a) for a in agent_ids}

    print(f"Agents: {agent_ids}")
    print(f"Obs spaces: {obs_spaces}")
    print(f"Act spaces: {act_spaces}")

    # Créer les agents DQN
    dqn_agents = {}
    memories = {}

    for a in agent_ids:
        dqn_agents[a] = DQN(
            observation_space=obs_spaces[a],
            action_space=act_spaces[a],
            net_config=deepcopy(NET_CONFIG),
            batch_size=INIT_HP["BATCH_SIZE"],
            lr=INIT_HP["LR"],
            gamma=INIT_HP["GAMMA"],
            tau=INIT_HP["TAU"],
            double=True,  # Double DQN for stability
            device=device,
        )
        dqn_agents[a].set_training_mode(True)
        # Gradient clipping
        for param in dqn_agents[a].actor.parameters():
            if param.grad is not None:
                param.register_hook(lambda grad: torch.clamp(grad, -1.0, 1.0))

        memories[a] = ReplayBuffer(
            max_size=INIT_HP["MEMORY_SIZE"],
            device=device,
        )

    print(f"Created {len(dqn_agents)} DQN agent(s) for training: {agent_ids}")

    # Logger
    experiment_name = f"{INIT_HP['ALGO']}_eps{EPS_START}_envs{num_envs}_seed{SEED}"
    logger = ExperimentLogger(log_dir="results", experiment_name=experiment_name, hyperparams=INIT_HP, use_tensorboard=True)
    logger.log({"event": "start", "device": str(device)})

    # Training
    learning_delay = 500
    total_steps = 0
    total_episodes = 0

    scores = np.zeros((num_envs, len(agent_ids)), dtype=np.float32)
    score_history = deque(maxlen=300)

    print(f"Training on {device}...")
    pbar = tqdm(total=max_episodes, unit="ep")
    added_samples = 0
    last_update = 0

    # Epsilon pour exploration
    epsilon = EPS_START

    while total_episodes < max_episodes:
        action = {}
        for a in agent_ids:
            # Get greedy actions from network
            greedy_act = dqn_agents[a].get_action(state[a])
            if isinstance(greedy_act, torch.Tensor):
                greedy_act = greedy_act.cpu().numpy()
            
            # Per-environment epsilon-greedy (avoid correlated exploration)
            a_act = np.array([
                act_spaces[a].sample() if random.random() < epsilon else int(greedy_act[i])
                for i in range(num_envs)
            ])
            action[a] = a_act

        next_state, reward, termination, truncation, info = env.step(action)

        done = {aid: (termination[aid] | truncation[aid]) for aid in termination.keys()}

        # Store transitions
        for a in agent_ids:
            transition = TensorDict({
                'obs': torch.tensor(state[a], dtype=torch.float32),
                'action': torch.tensor(action[a], dtype=torch.long).unsqueeze(-1),
                'reward': torch.tensor(reward[a], dtype=torch.float32).unsqueeze(-1),
                'next_obs': torch.tensor(next_state[a], dtype=torch.float32),
                'done': torch.tensor(done[a], dtype=torch.float32).unsqueeze(-1),
            }, batch_size=[num_envs])
            memories[a].add(transition)

        added_samples += num_envs

        can_learn = (
            (added_samples - last_update) >= num_envs
            and added_samples > learning_delay
        )
        if can_learn:
            for a in agent_ids:
                if len(memories[a]) >= INIT_HP["BATCH_SIZE"]:
                    batch = memories[a].sample(INIT_HP["BATCH_SIZE"])
                    dqn_agents[a].learn(batch)  # learn() already calls soft_update()
            last_update = added_samples

        state = next_state
        total_steps += num_envs

        # Accumulate episode scores
        scores += np.array(list(reward.values())).transpose()

        term_array = np.array(list(termination.values())).transpose()
        trunc_array = np.array(list(truncation.values())).transpose()

        episodes_finished_this_step = 0

        for idx, (d, t) in enumerate(zip(term_array, trunc_array)):
            if np.any(d) or np.any(t):
                score_history.append(float(np.mean(scores[idx])))
                scores[idx] = 0
                episodes_finished_this_step += 1

        if episodes_finished_this_step > 0:
            total_episodes += episodes_finished_this_step
            pbar.update(episodes_finished_this_step)

            # Decay epsilon
            epsilon = max(EPS_END, EPS_START - (EPS_START - EPS_END) * (total_episodes / EPS_DECAY_EPISODES))

            avg_score = float(np.mean(score_history)) if score_history else 0.0
            pbar.set_description(f"Score: {avg_score:.2f} | Steps: {total_steps} | Eps: {epsilon:.3f}")

            try:
                logger.log_episode(episode=total_episodes, episode_reward=float(avg_score), total_steps=int(total_steps), added_samples=int(added_samples))
            except Exception:
                pass

        # Eval + save
        if total_episodes > 0 and added_samples // num_envs % 250 == 0:
            fitness = eval_dqn(dqn_agents, test_env, max_steps=25, loop=5)
            tqdm.write(f"\n[Eval @ Ep {total_episodes}] Fitness: {fitness:.2f}")

            os.makedirs("./models/DQN", exist_ok=True)
            for a in agent_ids:
                save_path = f"./models/DQN/speaker_listener_{a}_ep_{total_episodes}.pt"
                if hasattr(dqn_agents[a], "save_checkpoint"):
                    dqn_agents[a].save_checkpoint(save_path)
                else:
                    torch.save(dqn_agents[a], save_path)

            try:
                logger.log_checkpoint(save_path, episode=total_episodes, fitness=float(fitness), total_steps=int(total_steps))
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
