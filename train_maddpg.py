import os
import argparse
import random
from copy import deepcopy
from collections import deque
import numpy as np
import torch
from agilerl.algorithms.core.registry import HyperparameterConfig, RLParameter
from agilerl.components.multi_agent_replay_buffer import MultiAgentReplayBuffer
from agilerl.utils.utils import create_population
from agilerl.vector.pz_async_vec_env import AsyncPettingZooVecEnv
from tqdm import tqdm
from pettingzoo.mpe import simple_speaker_listener_v4
import time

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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MADDPG")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()

    SEED = args.seed
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Network config - paper uses 64 units, 2 layers for both actor and critic
    NET_CONFIG = {
        "latent_dim": 64,
        "encoder_config": {"hidden_size": [64], "activation": "ReLU"},
        "head_config": {"hidden_size": [64], "activation": "ReLU"}, 
    }

    INIT_HP = {
        "POPULATION_SIZE": 1,
        "ALGO": "MADDPG",
        "CHANNELS_LAST": False,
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
    INIT_HP["AGENT_IDS"] = env.agents
    observation_spaces = [env.single_observation_space(agent) for agent in env.agents]
    action_spaces = [env.single_action_space(agent) for agent in env.agents]

    print(f"Agents: {INIT_HP['AGENT_IDS']}")

    agents = create_population(
        INIT_HP["ALGO"],
        observation_spaces,
        action_spaces,
        NET_CONFIG,
        INIT_HP,
        hp_config=None,
        population_size=INIT_HP["POPULATION_SIZE"],
        num_envs=num_envs,
        device=device,
    )
    print(f"Created {len(agents)} agent(s) for training.")
    agent = agents[0]
    agent.set_training_mode(True)

    experiment_name = f"{INIT_HP['ALGO']}_NS{NOISE_START}_NE{NOISE_END}_NDE{NOISE_DECAY_EPISODES}_envs{num_envs}_seed{SEED}"
    logger = ExperimentLogger(log_dir="results", experiment_name=experiment_name, hyperparams=INIT_HP, use_tensorboard=True)
    logger.log({"event": "start", "device": str(device)})

    
    field_names = ["obs", "action", "reward", "next_obs", "done"]
    memory = MultiAgentReplayBuffer(
        INIT_HP["MEMORY_SIZE"],
        field_names=field_names,
        agent_ids=INIT_HP["AGENT_IDS"],
        device=device,
    )

    max_episodes = 25_000
    learning_delay = 500
    total_steps = 0
    total_episodes = 0
    
    scores = np.zeros((num_envs, len(INIT_HP["AGENT_IDS"])))
    score_history = deque(maxlen=300)
    
    print(f"Training on {device}...")
    pbar = tqdm(total=max_episodes, unit="ep")
    added_samples = 0
    last_update = 0
    
    while total_episodes < max_episodes:
        action, raw_action = agent.get_action(obs=state, training=True, infos=info)
        
        next_state, reward, termination, truncation, info = env.step(action)
        
        if raw_action is None:
            raw_action = action
            
        done = {a: (termination[a] | truncation[a]) for a in termination}

        
        memory.save_to_memory(
            state,
            raw_action,
            reward,
            next_state,
            done, 
            is_vectorised=True,
        )
        
        added_samples += num_envs

        if (added_samples - last_update) >= 100 and len(memory) >= agent.batch_size and memory.counter > learning_delay:
            experiences = memory.sample(agent.batch_size)
            agent.learn(experiences)
            last_update = added_samples
            

        state = next_state
        total_steps += num_envs
        
        scores += np.array(list(reward.values())).transpose() 
        
        term_array = np.array(list(termination.values())).transpose()
        trunc_array = np.array(list(truncation.values())).transpose()
        
        reset_noise_indices = []
        episodes_finished_this_step = 0
        for idx, (d, t) in enumerate(zip(term_array, trunc_array)):
            if np.any(d) or np.any(t):
                
                score_history.append(np.mean(scores[idx]))
                
                scores[idx] = 0 
                reset_noise_indices.append(idx)
                episodes_finished_this_step += 1
        
        if episodes_finished_this_step > 0:
            total_episodes += episodes_finished_this_step
            pbar.update(episodes_finished_this_step)
            
            # Decay exploration noise
            noise_decay = max(NOISE_END, NOISE_START - (NOISE_START - NOISE_END) * (total_episodes / NOISE_DECAY_EPISODES))
            for noise_tensor in agent.expl_noise:
                noise_tensor.fill_(noise_decay)
            
            avg_score = np.mean(score_history) if score_history else 0
            pbar.set_description(f"Score: {avg_score:.2f} | Steps: {total_steps} | Noise: {noise_decay:.3f}")

            try:
                logger.log_episode(episode=total_episodes, episode_reward=float(avg_score), total_steps=int(total_steps), added_samples=int(added_samples))
            except Exception:
                pass
        
        if reset_noise_indices:
            agent.reset_action_noise(reset_noise_indices)
            
        if total_episodes > 0 and added_samples//num_envs % 250 == 0:
            fitness = agent.test(test_env, max_steps=25, loop=5)
            tqdm.write(f"\n[Eval @ Ep {total_episodes}] Fitness: {fitness:.2f}")
            
            save_path = f"./models/MADDPG/simple_v3_ep_{total_episodes}.pt"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            agent.save_checkpoint(save_path)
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