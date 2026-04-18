#!/usr/bin/env python3
"""
Main Runner — Mitigating Cyber-Physical Attacks in Smart Grids
Paper: "A Learner Verifier Architecture"

Runs 6 algorithms × 5 IEEE bus systems:
  Proposed : SafeRL-CVG (Algorithm 2 — Verifier-Guided Retraining)
  Baselines: PPO-Lagrangian, CPO, RCPO, TRPO-Lagrangian, FOCOPS

Each run: Train → (Verify + Retrain for SafeRL-CVG) → Evaluate
Total budget: ~6 hours for all 30 runs.

Usage:
  python main.py                        # Full run (6×5 = 30)
  python main.py --algo SafeRL-CVG      # Single algorithm
  python main.py --bus 14               # Single bus system
  python main.py --quick                # Quick test (fewer episodes)
  python main.py --plot-only            # Generate plots from saved results
"""
# ─── Suppress noisy warnings BEFORE any imports ───
import warnings
import os
os.environ["NUMBA_DISABLE_JIT"] = "1"          # disable numba entirely
os.environ["PANDAPOWER_SUPPRESS_WARNINGS"] = "1"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*numba.*")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import argparse
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from config.config import ALL_ALGORITHMS, IEEE_CASES, PROPOSED_NAME, RESULTS_DIR
from training.trainer import run_all_experiments, build_comparison_table
from utils.plotting import generate_all_plots


def parse_args():
    parser = argparse.ArgumentParser(
        description="Smart Grid Safe RL — Learner Verifier Architecture"
    )
    parser.add_argument("--algo", type=str, default=None,
                        choices=ALL_ALGORITHMS,
                        help="Run a single algorithm (default: all)")
    parser.add_argument("--bus", type=int, default=None,
                        choices=IEEE_CASES,
                        help="Run on a single IEEE bus system (default: all)")
    parser.add_argument("--episodes", type=int, default=None,
                        help="Number of training episodes (default: 100)")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Max steps per episode (default: 500)")
    parser.add_argument("--eval-episodes", type=int, default=None,
                        help="Number of evaluation episodes (default: 100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--quick", action="store_true",
                        help="Quick test mode (10 episodes, 100 steps)")
    parser.add_argument("--plot-only", action="store_true",
                        help="Only generate plots from existing results")
    parser.add_argument("--table-only", action="store_true",
                        help="Only print comparison table from existing results")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 70)
    print(" Mitigating Cyber-Physical Attacks in Smart Grids")
    print(" A Learner Verifier Architecture")
    print("=" * 70)
    print(f" Proposed : {PROPOSED_NAME}")
    print(f" Baselines: PPO-Lagrangian, CPO, RCPO, TRPO-Lagrangian, FOCOPS")
    print(f" IEEE Bus : {IEEE_CASES}")
    print(f" Results  : {RESULTS_DIR}")
    print("=" * 70)

    # ─── Plot-only mode ───
    if args.plot_only:
        generate_all_plots()
        return

    # ─── Table-only mode ───
    if args.table_only:
        import json
        combined_path = os.path.join(RESULTS_DIR, "all_results.json")
        if os.path.exists(combined_path):
            with open(combined_path, "r") as f:
                all_results = json.load(f)
            build_comparison_table(all_results)
        else:
            print("No results found. Run training first.")
        return

    # ─── Quick test mode ───
    n_episodes = args.episodes
    max_steps = args.max_steps
    eval_episodes = args.eval_episodes

    if args.quick:
        n_episodes = n_episodes or 10
        max_steps = max_steps or 100
        eval_episodes = eval_episodes or 5
        print("\n  *** QUICK TEST MODE ***")

    # ─── Algorithm / bus selection ───
    algorithms = [args.algo] if args.algo else ALL_ALGORITHMS
    bus_cases = [args.bus] if args.bus else IEEE_CASES

    n_runs = len(algorithms) * len(bus_cases)
    print(f"\n  Total runs: {n_runs} ({len(algorithms)} algos x {len(bus_cases)} bus systems)")

    # ─── Run experiments ───
    all_results = run_all_experiments(
        algorithms=algorithms,
        bus_cases=bus_cases,
        n_episodes=n_episodes,
        max_steps=max_steps,
        eval_episodes=eval_episodes,
        seed=args.seed,
    )

    # ─── Comparison Table ───
    print("\n" + "=" * 70)
    print(" COMPARISON TABLE (Table 6)")
    print("=" * 70)
    build_comparison_table(all_results)

    # ─── Generate plots ───
    generate_all_plots()

    print("\n" + "=" * 70)
    print(" ALL DONE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
