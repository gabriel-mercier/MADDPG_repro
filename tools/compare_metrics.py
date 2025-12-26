import os
import glob
import json
import argparse
import re
import time
import math
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_jsonl(path):
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def extract_group_prefix(name):
    """
    Extract the group prefix from a run name for averaging across seeds.
    E.g., 'MADDPG_NS0.2_NE0.01_NDE15000_envs16_seed3' -> 'MADDPG_NS0.2_NE0.01_NDE15000_envs16'
    Also handles timestamp-based names: 'MADDPG_NS0.2_..._1766692076' -> 'MADDPG_NS0.2_...'
    """
    # Try seed pattern first: _seed<number> at end
    match = re.match(r'^(.+)_seed\d+$', name)
    if match:
        return match.group(1)
    # Try timestamp pattern: _<10+ digit number> at end
    match = re.match(r'^(.+)_\d{10,}$', name)
    if match:
        return match.group(1)
    # No pattern found, return as-is
    return name


def collect_runs(results_dir):
    runs = {}
    patterns = [os.path.join(results_dir, '*.jsonl'), os.path.join(results_dir, '*', '*.jsonl')]
    files = []
    for p in patterns:
        files.extend(glob.glob(p))

    for fp in sorted(files):
        name = os.path.basename(fp).rsplit('.', 1)[0]
        events = list(read_jsonl(fp))
        runs[name] = {'path': fp, 'events': events}
    return runs


def group_runs_by_prefix(runs):
    """Group runs by their prefix (algo + hyperparams, excluding seed/timestamp)."""
    groups = defaultdict(list)
    for name, data in runs.items():
        prefix = extract_group_prefix(name)
        groups[prefix].append((name, data))
    return groups


def extract_episode_series(events):
    eps = []
    rewards = []
    for e in events:
        if e.get('event') == 'episode' and 'episode' in e and 'episode_reward' in e:
            eps.append(int(e['episode']))
            rewards.append(float(e['episode_reward']))
    return np.array(eps), np.array(rewards)


def extract_fitness_series(events):
    """Extract fitness (test score) from checkpoint events."""
    eps = []
    fitness = []
    for e in events:
        if e.get('event') == 'checkpoint' and 'episode' in e and 'fitness' in e:
            eps.append(int(e['episode']))
            fitness.append(float(e['fitness']))
    return np.array(eps), np.array(fitness)


def interpolate_to_common_episodes(all_series, common_eps=None):
    """
    Interpolate multiple (eps, values) series to common episode points.
    Returns: common_eps, list of interpolated value arrays
    """
    if not all_series:
        return np.array([]), []
    
    # Find common episode range
    min_ep = max(s[0].min() for s in all_series if len(s[0]) > 0)
    max_ep = min(s[0].max() for s in all_series if len(s[0]) > 0)
    
    if common_eps is None:
        # Use episodes from the first series that fall in [min_ep, max_ep]
        base_eps = all_series[0][0]
        common_eps = base_eps[(base_eps >= min_ep) & (base_eps <= max_ep)]
    
    if len(common_eps) == 0:
        return np.array([]), []
    
    interpolated = []
    for eps, values in all_series:
        interp_values = np.interp(common_eps, eps, values)
        interpolated.append(interp_values)
    
    return common_eps, interpolated


def compute_mean_std(interpolated_values):
    """Compute mean and std across multiple runs."""
    if not interpolated_values:
        return np.array([]), np.array([])
    stacked = np.stack(interpolated_values, axis=0)
    mean = np.mean(stacked, axis=0)
    std = np.std(stacked, axis=0)
    return mean, std


def smooth(x, window):
    if window <= 1:
        return x
    w = np.ones(window) / window
    return np.convolve(x, w, mode='valid')


def summarize_runs(runs, smooth_w=1, last_n=100, out_dir='results', aggregate=True):
    """
    Summarize and plot runs.
    If aggregate=True, group runs by prefix and show mean ± std.
    If aggregate=False, show individual runs (legacy behavior).
    """
    summary = []
    timestamp = int(time.time())
    
    if aggregate:
        groups = group_runs_by_prefix(runs)
    else:
        groups = {name: [(name, data)] for name, data in runs.items()}
    
    colors = plt.cm.tab10.colors
    
    # =========== Plot 1: Training rewards ===========
    plt.figure(figsize=(12, 7))
    
    for idx, (prefix, group_runs) in enumerate(sorted(groups.items())):
        color = colors[idx % len(colors)]
        
        all_reward_series = []
        for name, data in group_runs:
            eps, rewards = extract_episode_series(data['events'])
            if len(eps) > 0:
                if smooth_w > 1 and len(rewards) >= smooth_w:
                    rewards_s = smooth(rewards, smooth_w)
                    eps_s = eps[smooth_w-1:]
                else:
                    rewards_s = rewards
                    eps_s = eps
                all_reward_series.append((eps_s, rewards_s))
        
        if not all_reward_series:
            continue
        
        n_runs = len(all_reward_series)
        
        if n_runs == 1:
            # Single run: just plot the line
            eps_s, rewards_s = all_reward_series[0]
            plt.plot(eps_s, rewards_s, color=color, label=f"{prefix} (n=1)")
            
            auc = float(np.trapz(rewards_s, eps_s)) if len(eps_s) > 1 else float('nan')
            final_mean = float(np.mean(rewards_s[-last_n:])) if len(rewards_s) >= 1 else float('nan')
            summary.append((prefix, auc, final_mean, len(eps_s), n_runs))
        else:
            # Multiple runs: interpolate, compute mean ± std
            common_eps, interpolated = interpolate_to_common_episodes(all_reward_series)
            
            if len(common_eps) == 0:
                continue
            
            mean, std = compute_mean_std(interpolated)
            
            # Plot mean line
            plt.plot(common_eps, mean, color=color, label=f"{prefix} (n={n_runs})", linewidth=2)
            # Plot std shading
            plt.fill_between(common_eps, mean - std, mean + std, color=color, alpha=0.2)
            
            auc = float(np.trapz(mean, common_eps)) if len(common_eps) > 1 else float('nan')
            final_mean = float(np.mean(mean[-last_n:])) if len(mean) >= 1 else float('nan')
            summary.append((prefix, auc, final_mean, len(common_eps), n_runs))

    plt.xlabel('Episode')
    plt.ylabel('Episode reward (training)')
    plt.title('Training Learning Curves' + (' (mean ± std)' if aggregate else ''))
    plt.grid(True, alpha=0.3)
    plt.ylim(bottom=-100, top=0)
    plt.legend(fontsize='small', loc='lower right')
    os.makedirs(out_dir, exist_ok=True)
    out_img = os.path.join(out_dir, f'compare_{timestamp}.png')
    plt.savefig(out_img, bbox_inches='tight', dpi=150)
    plt.close()

    # =========== Plot 2: Test fitness ===========
    plt.figure(figsize=(12, 7))
    has_fitness_data = False
    
    for idx, (prefix, group_runs) in enumerate(sorted(groups.items())):
        color = colors[idx % len(colors)]
        
        # Collect all fitness series for this group
        all_fitness_series = []
        for name, data in group_runs:
            eps, fitness = extract_fitness_series(data['events'])
            if len(eps) > 0:
                all_fitness_series.append((eps, fitness))
        
        if not all_fitness_series:
            continue
        
        has_fitness_data = True
        n_runs = len(all_fitness_series)
        
        if n_runs == 1:
            eps, fitness = all_fitness_series[0]
            plt.plot(eps, fitness, marker='o', markersize=3, color=color, 
                    label=f"{prefix} (n=1)")
        else:
            common_eps, interpolated = interpolate_to_common_episodes(all_fitness_series)
            
            if len(common_eps) == 0:
                continue
            
            mean, std = compute_mean_std(interpolated)
            
            plt.plot(common_eps, mean, marker='o', markersize=3, color=color, 
                    label=f"{prefix} (n={n_runs})", linewidth=2)
            plt.fill_between(common_eps, mean - std, mean + std, color=color, alpha=0.2)

    if has_fitness_data:
        plt.xlabel('Episode')
        plt.ylabel('Fitness (test score)')
        plt.ylim(bottom=-200, top=0)
        plt.title('Evaluation Fitness Curves' + (' (mean ± std)' if aggregate else ''))
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize='small', loc='lower right')
        out_fitness_img = os.path.join(out_dir, f'fitness_{timestamp}.png')
        plt.savefig(out_fitness_img, bbox_inches='tight', dpi=150)
        plt.close()
    else:
        out_fitness_img = None
        plt.close()

    # Write CSV summary
    out_csv = os.path.join(out_dir, f'summary_{timestamp}.csv')
    with open(out_csv, 'w', encoding='utf-8') as f:
        f.write('name,auc,final_mean,last_episode,num_runs\n')
        for name, auc, final_mean, n_eps, n_runs in summary:
            f.write(f'{name},{auc},{final_mean},{n_eps},{n_runs}\n')

    return out_img, out_fitness_img, out_csv, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='results', help='results directory')
    parser.add_argument('--smooth', type=int, default=1, help='smoothing window')
    parser.add_argument('--last-n', type=int, default=1_000, help='mean over last N episodes')
    parser.add_argument('--no-aggregate', action='store_true', 
                        help='disable aggregation: show individual runs instead of mean±std')
    args = parser.parse_args()

    runs = collect_runs(args.results)
    if not runs:
        print('No runs found in', args.results)
        return 1

    aggregate = not args.no_aggregate
    out_img, out_fitness_img, out_csv, summary = summarize_runs(
        runs, smooth_w=args.smooth, last_n=args.last_n, 
        out_dir=args.results, aggregate=aggregate
    )
    
    print('Saved training figure to', out_img)
    if out_fitness_img:
        print('Saved fitness figure to', out_fitness_img)
    print('Saved summary to', out_csv)
    print('\nSummary:')
    for row in summary:
        if len(row) == 5:
            name, auc, final_mean, n_eps, n_runs = row
            print(f'- {name}: runs={n_runs}, episodes={n_eps}, auc={auc:.2f}, final_mean={final_mean:.2f}')
        else:
            name, auc, final_mean, n = row
            print(f'- {name}: episodes={n}, auc={auc:.2f}, final_mean={final_mean:.2f}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
