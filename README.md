# Multi-Agent Deep Reinforcement Learning for Speaker-Listener

A benchmark comparing **Multi-Agent Deep Reinforcement Learning** algorithms on the **Simple Speaker Listener** environment from PettingZoo (MPE - Multi-Agent Particle Environments).

## 📋 Description

This project implements and compares several RL algorithms for solving a cooperative communication task where:
- A **speaker** observes a target landmark but cannot move
- A **listener** can move but cannot see the target
- The speaker must communicate the target's position to the listener so it can navigate there

### Implemented Algorithms

| Algorithm | Type | Actions | Description |
|-----------|------|---------|-------------|
| **MADDPG** | Multi-Agent | Continuous | Multi-Agent DDPG with centralized critic (AgileRL) |
| **MADDPG_scratch** | Multi-Agent | Continuous | MADDPG implemented from scratch (original paper) |
| **IDDPG** | Independent | Continuous | Independent DDPG per agent |
| **DQN** | Independent | Discrete | Deep Q-Network per agent |

## 🏗️ Project Structure

```
MADDPG/
├── main.py                 # Main script to run multiple seeds
├── train_maddpg.py         # MADDPG training (using AgileRL)
├── train_maddpg_scratch.py # MADDPG from scratch (original paper)
├── train_iddpg.py          # IDDPG training (Independent DDPG)
├── train_dqn.py            # DQN training (discrete actions)
├── render.py               # Visualization and GIF generation
├── requirements.txt        # Python dependencies
├── metrics/
│   └── logger.py           # Experiment logger (JSONL + TensorBoard)
├── tools/
│   └── compare_metrics.py  # Results comparison and visualization
├── models/                 # Trained model checkpoints
├── results/                # Experiment logs and plots
└── videos/                 # Visualization GIFs
```

## 🚀 Installation

### Prerequisites
- Python 3.10 or 3.11
- CUDA (optional, for GPU support)

### Install Dependencies

```bash
pip install -r requirements.txt
```

## 💻 Usage

### Train a Single Algorithm

```bash
# MADDPG (using AgileRL)
python train_maddpg.py --seed 0

# MADDPG from scratch (original paper implementation)
python train_maddpg_scratch.py --seed 0

# IDDPG (Independent DDPG)
python train_iddpg.py --seed 0

# DQN
python train_dqn.py --seed 0 --max_episodes 25000
```

### Multi-Seed Training with main.py

```bash
# Train all algorithms with 5 seeds
python main.py --algo all --seeds 0 1 2 3 4

# Train only MADDPG with 10 seeds
python main.py --algo maddpg --num-seeds 10

# Train continuous action algorithms
python main.py --algo continuous --seeds 0 1 2

# Train discrete action algorithms
python main.py --algo discrete --seeds 0 1 2
```

### Compare Results

```bash
python tools/compare_metrics.py
```

This script generates:
- Learning curve plots (mean ± standard deviation)
- Summary CSV file with performance metrics

### Visualize Trained Agents

```bash
# Render MADDPG (default)
python render.py --model MADDPG

# Render IDDPG
python render.py --model IDDPG

# Render DQN
python render.py --model DQN

# Specify a checkpoint episode
python render.py --model MADDPG --episode 24960

# Custom number of episodes and steps
python render.py --model IDDPG --episodes 10 --max_steps 50
```

**Options:**
| Argument | Description | Default |
|----------|-------------|---------|
| `--model` | Model type (MADDPG, IDDPG, DQN) | MADDPG |
| `--episode` | Checkpoint episode number (auto-detects latest if omitted) | None |
| `--episodes` | Number of episodes to render | 5 |
| `--max_steps` | Max steps per episode | 25 |
| `--model_path` | Custom model path (MADDPG only) | None |

Generates a GIF in `./videos/` named `simple_speaker_listener_<model>.gif`.

## ⚙️ Main Hyperparameters

### MADDPG / IDDPG
| Parameter | Value | Description |
|-----------|-------|-------------|
| `BATCH_SIZE` | 1024 | Batch size |
| `LR_ACTOR` | 0.01 | Actor learning rate |
| `LR_CRITIC` | 0.01 | Critic learning rate |
| `GAMMA` | 0.95 | Discount factor |
| `TAU` | 0.01 | Target network soft update |
| `MEMORY_SIZE` | 1M | Replay buffer size |
| `NOISE_START` | 0.2 | Initial exploration noise |
| `NOISE_END` | 0.01 | Final exploration noise |
| `NOISE_DECAY_EPISODES` | 15000 | Noise decay duration |

### DQN
| Parameter | Value | Description |
|-----------|-------|-------------|
| `BATCH_SIZE` | 256 | Batch size |
| `LR` | 0.0005 | Learning rate |
| `GAMMA` | 0.99 | Discount factor |
| `TAU` | 0.005 | Soft update coefficient |
| `EPS_START` | 1.0 | Initial epsilon (ε-greedy) |
| `EPS_END` | 0.05 | Final epsilon |

### Network Architecture
- 2 hidden layers with 64 units each
- ReLU activation

## 📊 Metrics and Logging

The project uses a custom logging system (`ExperimentLogger`) that records:
- **JSONL files**: Detailed logs for each episode
- **TensorBoard**: Real-time visualization
- **Metadata**: Hyperparameters, Git commit, environment info

Log structure:
```
results/
├── <experiment_name>/
│   ├── <experiment_name>.jsonl      # Training logs
│   └── <experiment_name>_meta.json  # Metadata
└── compare_*.png                     # Comparison plots
```

## 📈 Results

Results are saved in `results/` with the following naming convention:
```
{ALGO}_NS{noise_start}_NE{noise_end}_NDE{decay}_envs{n}_seed{s}
```

Example: `MADDPG_NS0.2_NE0.01_NDE15000_envs16_seed0`

## 🔧 Main Dependencies

- **[AgileRL](https://github.com/AgileRL/AgileRL)** v2.2.1: Evolutionary RL framework
- **[PettingZoo](https://pettingzoo.farama.org/)**: Multi-agent environments
- **PyTorch**: Deep learning backend
- **TensorBoard**: Metrics visualization

## 📚 References

- [MADDPG Paper](https://arxiv.org/abs/1706.02275) - Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments
- [PettingZoo MPE](https://pettingzoo.farama.org/environments/mpe/simple_speaker_listener/) - Environment documentation

## 👤 Author

Gabriel Mercier - 2024/2025

## 📝 License

This project was developed for academic purposes.
