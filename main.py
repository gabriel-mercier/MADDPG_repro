#!/usr/bin/env python
"""
Main script to run multiple training seeds for MADDPG, IDDPG, REINFORCE, and A2C.
"""

import argparse
import subprocess
import sys


ALGO_SCRIPTS = {
    "maddpg": "train_maddpg.py",
    "iddpg": "train_iddpg.py",
    "dqn": "train_dqn.py",
}

ALL_ALGOS = list(ALGO_SCRIPTS.keys())
CONTINUOUS_ALGOS = ["maddpg", "iddpg"]
DISCRETE_ALGOS = ["dqn"]


def run_training(script: str, seed: int, extra_args: list = None):
    """Run a training script with a specific seed."""
    cmd = [sys.executable, script, "--seed", str(seed)]
    if extra_args:
        cmd.extend(extra_args)
    
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    
    result = subprocess.run(cmd)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description="Run multiple training seeds")
    parser.add_argument(
        "--algo",
        type=str,
        nargs="+",
        choices=ALL_ALGOS + ["all", "continuous", "discrete"],
        default=["all"],
        help=f"Which algorithm(s) to train: {ALL_ALGOS}, 'all', 'continuous', or 'discrete' (default: all)"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="List of seeds to run (default: 0 1 2 3 4)"
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=None,
        help="Number of seeds to run starting from 0 (alternative to --seeds)"
    )
    args, extra_args = parser.parse_known_args()

    # Handle num-seeds shortcut
    if args.num_seeds is not None:
        seeds = list(range(args.num_seeds))
    else:
        seeds = args.seeds

    # Handle algorithm selection
    if "all" in args.algo:
        algos = ALL_ALGOS
    elif "continuous" in args.algo:
        algos = CONTINUOUS_ALGOS
    elif "discrete" in args.algo:
        algos = DISCRETE_ALGOS
    else:
        algos = args.algo
    
    scripts = [(algo, ALGO_SCRIPTS[algo]) for algo in algos]

    print(f"Will run {len(scripts)} algorithm(s) with {len(seeds)} seed(s) each")
    print(f"Algorithms: {[algo for algo, _ in scripts]}")
    print(f"Seeds: {seeds}")
    print(f"Extra args: {extra_args if extra_args else 'None'}")

    total_runs = len(scripts) * len(seeds)
    current_run = 0
    failed_runs = []

    for algo, script in scripts:
        for seed in seeds:
            current_run += 1
            print(f"\n[Run {current_run}/{total_runs}] {algo.upper()} ({script}) with seed={seed}")
            
            ret = run_training(script, seed, extra_args)
            
            if ret != 0:
                failed_runs.append((algo, script, seed, ret))
                print(f"WARNING: {algo} with seed={seed} failed with code {ret}")

    print(f"\n{'='*60}")
    print(f"FINISHED: {total_runs - len(failed_runs)}/{total_runs} runs completed successfully")
    if failed_runs:
        print("Failed runs:")
        for algo, script, seed, ret in failed_runs:
            print(f"  - {algo} seed={seed} (exit code {ret})")
    print(f"{'='*60}")

    return 1 if failed_runs else 0


if __name__ == "__main__":
    raise SystemExit(main())
