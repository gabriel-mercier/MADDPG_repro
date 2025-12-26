import os
import argparse
import random
from copy import deepcopy
from collections import deque
import time

import numpy as np
import torch
from tensordict import TensorDict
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

# AgileRL: DDPG + replay mono-agent
try:
    from agilerl.algorithms import DDPG
except Exception:
    from agilerl.algorithms.ddpg import DDPG

from agilerl.components.replay_buffer import ReplayBuffer


def clip_to_space(x: np.ndarray, space):
    """Box: clip aux bornes (sécurise env.step)"""
    return np.clip(x, space.low, space.high)


@torch.no_grad()
def eval_iddpg(ddpg_agents, test_env, max_steps=25, loop=10):
    """
    Évalue IDDPG sur test_env non vectorisé.
    Retourne une 'fitness' = moyenne (sur loop) de la reward moyenne sur les agents.
    """
    returns = []

    for _ in range(loop):
        state, info = test_env.reset()
        agent_ids = test_env.agents
        done = {a: False for a in agent_ids}
        ep_scores = {a: 0.0 for a in agent_ids}

        for _t in range(max_steps):
            action = {}
            for a in agent_ids:
                a_act = ddpg_agents[a].get_action(state[a], training=False)
                a_act = a_act.cpu().numpy()
                a_act = a_act.flatten()
                a_act = clip_to_space(a_act, test_env.action_space(a))
                action[a] = a_act

            next_state, reward, termination, truncation, info = test_env.step(action)
            done = {a: bool(termination[a] or truncation[a]) for a in agent_ids}

            for a in agent_ids:
                ep_scores[a] += float(reward[a])

            state = next_state
            if any(done.values()):
                break

        returns.append(float(np.mean(list(ep_scores.values()))))

    return float(np.mean(returns))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train IDDPG")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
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
        "ALGO": "IDDPG",
        "BATCH_SIZE": 1024,
        "O_U_NOISE": True,
        "EXPL_NOISE": 0.1,
        "MEAN_NOISE": 0.0,
        "THETA": 0.15,
        "DT": 0.01,
        "LR_ACTOR": 0.01,
        "LR_CRITIC": 0.01,
        "GAMMA": 0.95,
        "MEMORY_SIZE": 1_000_000,
        "TAU": 0.01,
    }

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

    # Each vectorized env gets a different seed derived from SEED
    env = AsyncPettingZooVecEnv([lambda i=i: make_env(SEED + i) for i in range(num_envs)])
    test_env = make_env(SEED + num_envs)  # Different seed for test env

    state, info = env.reset(seed=SEED)
    agent_ids = env.agents
    INIT_HP["AGENT_IDS"] = agent_ids

    # Spaces
    obs_spaces = {a: env.single_observation_space(a) for a in agent_ids}
    act_spaces = {a: env.single_action_space(a) for a in agent_ids}

    print(f"Agents: {agent_ids}")

    # --- 2x DDPG + 2 replay buffers ---
    ddpg_agents = {}
    memories = {}

    for a in agent_ids:
        ddpg_agents[a] = DDPG(
            observation_space=obs_spaces[a],
            action_space=act_spaces[a],
            net_config=deepcopy(NET_CONFIG),
            batch_size=INIT_HP["BATCH_SIZE"],
            lr_actor=INIT_HP["LR_ACTOR"],
            lr_critic=INIT_HP["LR_CRITIC"],
            gamma=INIT_HP["GAMMA"],
            tau=INIT_HP["TAU"],
            O_U_noise=INIT_HP["O_U_NOISE"],
            expl_noise=INIT_HP["EXPL_NOISE"],
            mean_noise=INIT_HP["MEAN_NOISE"],
            theta=INIT_HP["THETA"],
            dt=INIT_HP["DT"],
            vect_noise_dim=num_envs,
            device=device,
        )
        ddpg_agents[a].set_training_mode(True)

        memories[a] = ReplayBuffer(
            max_size=INIT_HP["MEMORY_SIZE"],
            device=device,
        )

    print(f"Created {len(ddpg_agents)} DDPG agent(s) for training: {agent_ids}")

    # Logger setup
    experiment_name = f"{INIT_HP['ALGO']}_NS{NOISE_START}_NE{NOISE_END}_NDE{NOISE_DECAY_EPISODES}_envs{num_envs}_seed{SEED}"
    logger = ExperimentLogger(log_dir="results", experiment_name=experiment_name, hyperparams=INIT_HP, use_tensorboard=True)
    logger.log({"event": "start", "device": str(device)})

    # Training bookkeeping
    max_episodes = 25_000
    learning_delay = 500
    total_steps = 0
    total_episodes = 0

    scores = np.zeros((num_envs, len(agent_ids)), dtype=np.float32)
    score_history = deque(maxlen=300)

    print(f"Training on {device}...")
    pbar = tqdm(total=max_episodes, unit="ep")
    added_samples = 0
    last_update = 0

    while total_episodes < max_episodes:
        action = {}
        for a in agent_ids:
            a_act = ddpg_agents[a].get_action(state[a], training=True)
            a_act = np.asarray(a_act)
            #a_act = clip_to_space(a_act, act_spaces[a])
            action[a] = a_act

        next_state, reward, termination, truncation, info = env.step(action)

        done = {aid: (termination[aid] | truncation[aid]) for aid in termination.keys()}

        for a in agent_ids:
            transition = TensorDict({
                'obs': torch.tensor(state[a], dtype=torch.float32),
                'action': torch.tensor(action[a], dtype=torch.float32),
                'reward': torch.tensor(reward[a], dtype=torch.float32).unsqueeze(-1),
                'next_obs': torch.tensor(next_state[a], dtype=torch.float32),
                'done': torch.tensor(done[a], dtype=torch.float32).unsqueeze(-1),
            }, batch_size=[num_envs])
            memories[a].add(transition)

        added_samples += num_envs

        can_learn = (
            (added_samples - last_update) >= 100
            and added_samples > learning_delay
        )
        if can_learn:
            for a in agent_ids:
                if len(memories[a]) >= INIT_HP["BATCH_SIZE"]:
                    batch = memories[a].sample(INIT_HP["BATCH_SIZE"])
                    ddpg_agents[a].learn(batch)
            last_update = added_samples

        state = next_state
        total_steps += num_envs

        # accumulate episode scores
        scores += np.array(list(reward.values())).transpose()

        term_array = np.array(list(termination.values())).transpose()
        trunc_array = np.array(list(truncation.values())).transpose()

        reset_noise_indices = []
        episodes_finished_this_step = 0

        for idx, (d, t) in enumerate(zip(term_array, trunc_array)):
            if np.any(d) or np.any(t):
                # sum over agents (like MADDPG)
                score_history.append(float(np.mean(scores[idx])))
                scores[idx] = 0
                reset_noise_indices.append(idx)
                episodes_finished_this_step += 1

        if episodes_finished_this_step > 0:
            total_episodes += episodes_finished_this_step
            pbar.update(episodes_finished_this_step)

            noise_decay = max(NOISE_END, NOISE_START - (NOISE_START - NOISE_END) * (total_episodes / NOISE_DECAY_EPISODES))
            for a in agent_ids:
                ddpg_agents[a].expl_noise.fill(noise_decay)

            avg_score = float(np.mean(score_history)) if score_history else 0.0
            pbar.set_description(f"Score: {avg_score:.2f} | Steps: {total_steps} | Noise: {noise_decay:.3f}")

            try:
                logger.log_episode(episode=total_episodes, episode_reward=float(avg_score), total_steps=int(total_steps), added_samples=int(added_samples))
            except Exception:
                pass

        # reset noise for envs that ended episodes
        if reset_noise_indices:
            for a in agent_ids:
                ddpg_agents[a].reset_action_noise(reset_noise_indices)

        # --- eval + save ---
        if total_episodes > 0 and added_samples // num_envs % 250 == 0:
            fitness = eval_iddpg(ddpg_agents, test_env, max_steps=25, loop=5)
            tqdm.write(f"\n[Eval @ Ep {total_episodes}] Fitness: {fitness:.2f}")

            os.makedirs("./models/IDDPG", exist_ok=True)
            for a in agent_ids:
                save_path = f"./models/IDDPG/speaker_listener_{a}_ep_{total_episodes}.pt"
                if hasattr(ddpg_agents[a], "save_checkpoint"):
                    ddpg_agents[a].save_checkpoint(save_path)
                else:
                    torch.save(ddpg_agents[a], save_path)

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
