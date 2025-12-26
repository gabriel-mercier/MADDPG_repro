import os
import glob

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw
from pettingzoo.mpe import simple_speaker_listener_v4
from agilerl.algorithms.maddpg import MADDPG


def _label_with_episode_number(frame: np.ndarray, episode_num: int) -> Image.Image:
    im = Image.fromarray(frame)
    drawer = ImageDraw.Draw(im)

    text_color = (255, 255, 255) if np.mean(frame) < 128 else (0, 0, 0)
    drawer.text((im.size[0] / 25, im.size[1] / 25), f"Episode: {episode_num + 1}", fill=text_color)
    return im


def make_render_env():
    return simple_speaker_listener_v4.parallel_env(
            max_cycles=50,
            continuous_actions=True,
            render_mode="rgb_array",
        )

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = make_render_env()
    obs, info = env.reset()

    agent_ids = env.agents

    model_path = "./models/MADDPG/simple_v3_ep_24960.pt"

    print(f"Loading checkpoint: {model_path}")

    maddpg = MADDPG.load(model_path, device)

    episodes = 5
    max_steps = 25  
    frames = []
    rewards = []
    indi_agent_rewards = {aid: [] for aid in agent_ids}

    for ep in range(episodes):
        obs, info = env.reset()
        agent_reward = {aid: 0.0 for aid in agent_ids}

        for _ in range(max_steps):
            # Ici, obs sont des vecteurs (CHANNELS_LAST=False dans ton training), donc rien à permuter. :contentReference[oaicite:2]{index=2}
            action, _ = maddpg.get_action(obs=obs, training=False, infos=info)

            frame = env.render()
            frames.append(_label_with_episode_number(frame, episode_num=ep))

            # PettingZoo attend un dict {agent_id: action}
            step_actions = {aid: np.asarray(a).squeeze() for aid, a in action.items()}
            obs, reward, termination, truncation, info = env.step(step_actions)

            for aid, r in reward.items():
                agent_reward[aid] += float(r)

            if any(termination.values()) or any(truncation.values()):
                break

        score = sum(agent_reward.values())
        rewards.append(score)
        for aid in agent_ids:
            indi_agent_rewards[aid].append(agent_reward[aid])

        print("-" * 15, f"Episode: {ep}", "-" * 15)
        print("Episodic Reward (sum agents):", rewards[-1])
        for aid in agent_ids:
            print(f"{aid} reward:", indi_agent_rewards[aid][-1])

    env.close()

    # --------- Sauvegarde GIF ---------
    os.makedirs("./videos", exist_ok=True)
    out_gif = "./videos/simple_spread_maddpg.gif"
    # duration = secondes par frame (ex: 1/30 pour ~30 FPS). Ici 1/20 ~ 20 FPS.
    imageio.mimsave(out_gif, frames, duration=1 / 20)
    print(f"Saved GIF to: {out_gif}")
