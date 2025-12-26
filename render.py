import os
import glob
import argparse
from copy import deepcopy

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw
from pettingzoo.mpe import simple_speaker_listener_v4

# Import des algorithmes AgileRL
from agilerl.algorithms.maddpg import MADDPG
try:
    from agilerl.algorithms import DDPG
except Exception:
    from agilerl.algorithms.ddpg import DDPG
try:
    from agilerl.algorithms import DQN
except Exception:
    from agilerl.algorithms.dqn import DQN


def _label_with_episode_number(frame: np.ndarray, episode_num: int, model_type: str) -> Image.Image:
    """Add a label with episode number and model type on the frame."""
    im = Image.fromarray(frame)
    drawer = ImageDraw.Draw(im)

    text_color = (255, 255, 255) if np.mean(frame) < 128 else (0, 0, 0)
    drawer.text((im.size[0] / 25, im.size[1] / 25), f"{model_type} - Episode: {episode_num + 1}", fill=text_color)
    return im


def clip_to_space(x: np.ndarray, space):
    """Clip action to space bounds (ensures valid env.step input)."""
    return np.clip(x, space.low, space.high)


def make_render_env(continuous_actions: bool = True):
    """Create render environment with continuous or discrete actions."""
    return simple_speaker_listener_v4.parallel_env(
        max_cycles=25,
        continuous_actions=continuous_actions,
        render_mode="rgb_array",
    )


def find_latest_model(model_dir: str, pattern: str) -> str:
    """Find the latest checkpoint (max episode) in a directory."""
    files = glob.glob(os.path.join(model_dir, pattern))
    if not files:
        raise FileNotFoundError(f"No model found in {model_dir} with pattern {pattern}")
    
    # Extraire le numéro d'épisode et trouver le max
    def get_episode_num(path):
        basename = os.path.basename(path)
        try:
            # Pattern: *_ep_XXXX.pt
            ep_str = basename.split("_ep_")[-1].replace(".pt", "")
            return int(ep_str)
        except (ValueError, IndexError):
            return 0
    
    latest = max(files, key=get_episode_num)
    return latest


def load_maddpg(model_path: str, device: torch.device):
    """Load a MADDPG model."""
    print(f"Loading MADDPG checkpoint: {model_path}")
    return MADDPG.load(model_path, device)


def load_iddpg(model_dir: str, agent_ids: list, episode: int, env, device: torch.device):
    """Load IDDPG models (one DDPG per agent)."""
    ddpg_agents = {}
    
    NET_CONFIG = {
        "latent_dim": 64,
        "encoder_config": {"hidden_size": [64], "activation": "ReLU"},
        "head_config": {"hidden_size": [64], "activation": "ReLU"},
    }
    
    for agent in agent_ids:
        if episode is None:
            # Find the latest checkpoint for this agent
            pattern = f"speaker_listener_{agent}_ep_*.pt"
            model_path = find_latest_model(model_dir, pattern)
        else:
            model_path = os.path.join(model_dir, f"speaker_listener_{agent}_ep_{episode}.pt")
        
        print(f"Loading IDDPG checkpoint for {agent}: {model_path}")
        
        # Create a temporary DDPG then load the checkpoint
        obs_space = env.observation_space(agent)
        act_space = env.action_space(agent)
        
        ddpg_agents[agent] = DDPG(
            observation_space=obs_space,
            action_space=act_space,
            net_config=deepcopy(NET_CONFIG),
            device=device,
        )
        ddpg_agents[agent].load_checkpoint(model_path)
        ddpg_agents[agent].set_training_mode(False)
    
    return ddpg_agents


def load_dqn(model_dir: str, agent_ids: list, episode: int, env, device: torch.device):
    """Load DQN models (one DQN per agent)."""
    dqn_agents = {}
    
    NET_CONFIG = {
        "latent_dim": 64,
        "encoder_config": {"hidden_size": [64], "activation": "ReLU"},
        "head_config": {"hidden_size": [64], "activation": "ReLU"},
    }
    
    for agent in agent_ids:
        if episode is None:
            # Find the latest checkpoint for this agent
            pattern = f"speaker_listener_{agent}_ep_*.pt"
            model_path = find_latest_model(model_dir, pattern)
        else:
            model_path = os.path.join(model_dir, f"speaker_listener_{agent}_ep_{episode}.pt")
        
        print(f"Loading DQN checkpoint for {agent}: {model_path}")
        
        # Create a temporary DQN then load the checkpoint
        obs_space = env.observation_space(agent)
        act_space = env.action_space(agent)
        
        dqn_agents[agent] = DQN(
            observation_space=obs_space,
            action_space=act_space,
            net_config=deepcopy(NET_CONFIG),
            device=device,
        )
        dqn_agents[agent].load_checkpoint(model_path)
        dqn_agents[agent].set_training_mode(False)
    
    return dqn_agents


def run_maddpg_episode(env, maddpg, agent_ids, max_steps):
    """Run an episode with MADDPG."""
    obs, info = env.reset()
    agent_reward = {aid: 0.0 for aid in agent_ids}
    frames = []
    
    for _ in range(max_steps):
        action, _ = maddpg.get_action(obs=obs, training=False, infos=info)
        
        frame = env.render()
        frames.append(frame)
        
        step_actions = {aid: np.asarray(a).squeeze() for aid, a in action.items()}
        obs, reward, termination, truncation, info = env.step(step_actions)
        
        for aid, r in reward.items():
            agent_reward[aid] += float(r)
        
        if any(termination.values()) or any(truncation.values()):
            break
    
    return frames, agent_reward


def run_iddpg_episode(env, ddpg_agents, agent_ids, max_steps):
    """Run an episode with IDDPG."""
    obs, info = env.reset()
    agent_reward = {aid: 0.0 for aid in agent_ids}
    frames = []
    
    for _ in range(max_steps):
        action = {}
        for agent in agent_ids:
            a_act = ddpg_agents[agent].get_action(obs[agent], training=False)
            a_act = a_act.cpu().numpy().flatten()
            a_act = clip_to_space(a_act, env.action_space(agent))
            action[agent] = a_act
        
        frame = env.render()
        frames.append(frame)
        
        obs, reward, termination, truncation, info = env.step(action)
        
        for aid, r in reward.items():
            agent_reward[aid] += float(r)
        
        if any(termination.values()) or any(truncation.values()):
            break
    
    return frames, agent_reward


def run_dqn_episode(env, dqn_agents, agent_ids, max_steps):
    """Run an episode with DQN."""
    obs, info = env.reset()
    agent_reward = {aid: 0.0 for aid in agent_ids}
    frames = []
    
    for _ in range(max_steps):
        action = {}
        for agent in agent_ids:
            a_act = dqn_agents[agent].get_action(obs[agent])
            if isinstance(a_act, torch.Tensor):
                a_act = a_act.cpu().numpy()
            if hasattr(a_act, '__len__') and len(a_act) == 1:
                a_act = int(a_act[0])
            else:
                a_act = int(a_act)
            action[agent] = a_act
        
        frame = env.render()
        frames.append(frame)
        
        obs, reward, termination, truncation, info = env.step(action)
        
        for aid, r in reward.items():
            agent_reward[aid] += float(r)
        
        if any(termination.values()) or any(truncation.values()):
            break
    
    return frames, agent_reward


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render trained agents (MADDPG, MADDPG_scratch, IDDPG, DQN)")
    parser.add_argument("--model", type=str, default="MADDPG", choices=["MADDPG", "MADDPG_scratch", "IDDPG", "DQN"],
                        help="Model type to use (MADDPG, MADDPG_scratch, IDDPG, DQN)")
    parser.add_argument("--episode", type=int, default=None,
                        help="Episode number of the checkpoint to load (if None, uses the latest)")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Full path to the model (for MADDPG only)")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to render")
    parser.add_argument("--max_steps", type=int, default=25, help="Max steps per episode")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Model type: {args.model}")

    # DQN uses discrete actions, others use continuous actions
    continuous_actions = args.model != "DQN"
    env = make_render_env(continuous_actions=continuous_actions)
    obs, info = env.reset()
    agent_ids = env.agents

    print(f"Agents: {agent_ids}")
    print(f"Continuous actions: {continuous_actions}")

    # Load model according to type
    if args.model == "MADDPG":
        if args.model_path:
            model_path = args.model_path
        elif args.episode:
            model_path = f"./models/MADDPG/simple_v3_ep_{args.episode}.pt"
        else:
            model_path = find_latest_model("./models/MADDPG", "simple_v3_ep_*.pt")
        maddpg = load_maddpg(model_path, device)
        run_episode = lambda: run_maddpg_episode(env, maddpg, agent_ids, args.max_steps)

    elif args.model == "MADDPG_scratch":
        # Import custom MADDPG from scratch
        from train_maddpg_scratch import MADDPG as MADDPGScratch
        obs_dims = {a: env.observation_space(a).shape[0] for a in agent_ids}
        action_dims = {a: env.action_space(a).shape[0] for a in agent_ids}
        
        if args.model_path:
            model_path = args.model_path
        elif args.episode:
            model_path = f"./models/MADDPG_scratch/simple_v3_ep_{args.episode}.pt"
        else:
            model_path = find_latest_model("./models/MADDPG_scratch", "simple_v3_ep_*.pt")
        
        print(f"Loading MADDPG_scratch checkpoint: {model_path}")
        maddpg_scratch = MADDPGScratch(agent_ids, obs_dims, action_dims, device=device)
        maddpg_scratch.load(model_path)
        
        def run_maddpg_scratch_episode():
            obs, info = env.reset()
            agent_reward = {aid: 0.0 for aid in agent_ids}
            frames = []
            for _ in range(args.max_steps):
                actions = maddpg_scratch.get_actions(obs, training=False)
                frame = env.render()
                frames.append(frame)
                obs, reward, termination, truncation, info = env.step(actions)
                for aid, r in reward.items():
                    agent_reward[aid] += float(r)
                if any(termination.values()) or any(truncation.values()):
                    break
            return frames, agent_reward
        
        run_episode = run_maddpg_scratch_episode
        
    elif args.model == "IDDPG":
        ddpg_agents = load_iddpg("./models/IDDPG", agent_ids, args.episode, env, device)
        run_episode = lambda: run_iddpg_episode(env, ddpg_agents, agent_ids, args.max_steps)
        
    elif args.model == "DQN":
        dqn_agents = load_dqn("./models/DQN", agent_ids, args.episode, env, device)
        run_episode = lambda: run_dqn_episode(env, dqn_agents, agent_ids, args.max_steps)

    # Run episodes
    all_frames = []
    rewards = []
    indi_agent_rewards = {aid: [] for aid in agent_ids}

    for ep in range(args.episodes):
        ep_frames, agent_reward = run_episode()
        
        # Add labels to frames
        for frame in ep_frames:
            all_frames.append(_label_with_episode_number(frame, ep, args.model))
        
        score = sum(agent_reward.values())
        rewards.append(score)
        for aid in agent_ids:
            indi_agent_rewards[aid].append(agent_reward[aid])

        print("-" * 15, f"Episode: {ep}", "-" * 15)
        print("Episodic Reward (sum agents):", rewards[-1])
        for aid in agent_ids:
            print(f"{aid} reward:", indi_agent_rewards[aid][-1])

    env.close()

    # Final statistics
    print("\n" + "=" * 40)
    print(f"Model: {args.model}")
    print(f"Average reward over {args.episodes} episodes: {np.mean(rewards):.2f} (+/- {np.std(rewards):.2f})")
    for aid in agent_ids:
        print(f"  {aid} average: {np.mean(indi_agent_rewards[aid]):.2f}")
    print("=" * 40)

    # Save GIF
    os.makedirs("./videos", exist_ok=True)
    out_gif = f"./videos/simple_speaker_listener_{args.model.lower()}.gif"
    imageio.mimsave(out_gif, all_frames, duration=1 / 20)
    print(f"Saved GIF to: {out_gif}")
