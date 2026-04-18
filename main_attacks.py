#!/usr/bin/env python3
"""
Per-Attack Training Runner
==========================
Trains all 6 algorithms against each of the 8 individual attack scenarios
across all 5 IEEE bus systems.

  8 attacks × 6 algos × 5 buses = 240 runs  (~4.5 h total)

Budget per run: 20 episodes × 100 steps + 5 eval episodes.
Only SafeRL-CVG gets verification + retraining (Algorithm 2).
Full resume: skips any run where results.json already exists.

Usage
-----
  python main_attacks.py                              # full 240-run sweep
  python main_attacks.py --attack FDIA               # one attack, all algos/buses
  python main_attacks.py --attack CVC --algo SafeRL-CVG --bus 39
  python main_attacks.py --plot-only                 # regenerate plots only
"""
import os
import sys
import time
import json
import argparse
import warnings

os.environ["NUMBA_DISABLE_JIT"] = "1"
os.environ["PANDAPOWER_SUPPRESS_WARNINGS"] = "1"
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np

from config.config import (
    ALL_ALGORITHMS, IEEE_CASES, PROPOSED_NAME,
    ALL_ATTACK_SCENARIOS, ATTACK_RUN_CONFIG, RESULTS_DIR,
)
from training.trainer import Trainer


# ── helpers ──────────────────────────────────────────────────────────────────

def _safe(attack_name: str) -> str:
    """Filesystem-safe version of an attack name."""
    return attack_name.replace(".", "_").replace(" ", "_")


def _result_path(attack_name: str, algo: str, bus: int) -> str:
    return os.path.join(
        RESULTS_DIR, "per_attack", _safe(attack_name),
        f"{algo}_IEEE{bus}", "results.json",
    )


def _load_existing(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def _json_convert(obj):
    if isinstance(obj, (np.integer,)):   return int(obj)
    if isinstance(obj, (np.floating,)):  return float(obj)
    if isinstance(obj, np.ndarray):      return obj.tolist()
    return obj


# ── main experiment loop ──────────────────────────────────────────────────────

def run_per_attack_experiments(
    attack_scenarios=None,
    algorithms=None,
    bus_cases=None,
    seed: int = 42,
) -> dict:
    if attack_scenarios is None:
        attack_scenarios = ALL_ATTACK_SCENARIOS
    if algorithms is None:
        algorithms = ALL_ALGORITHMS
    if bus_cases is None:
        bus_cases = IEEE_CASES

    total     = len(attack_scenarios) * len(algorithms) * len(bus_cases)
    completed = 0
    total_start = time.time()

    per_attack_dir = os.path.join(RESULTS_DIR, "per_attack")
    os.makedirs(per_attack_dir, exist_ok=True)
    log_path = os.path.join(per_attack_dir, "training_log.txt")

    print("=" * 70)
    print(f" Per-Attack Training  —  {total} runs")
    print(f"   {len(attack_scenarios)} attacks × {len(algorithms)} algos "
          f"× {len(bus_cases)} bus systems")
    print(f"   Budget: {ATTACK_RUN_CONFIG['n_episodes']} eps / "
          f"{ATTACK_RUN_CONFIG['max_steps']} steps / "
          f"{ATTACK_RUN_CONFIG['eval_episodes']} eval eps")
    print("=" * 70)

    all_results: dict = {}

    with open(log_path, "w", buffering=1) as log:
        log.write("=" * 70 + "\n")
        log.write(f" Per-Attack Training — {total} runs\n")
        log.write("=" * 70 + "\n\n")

        for attack_name in attack_scenarios:
            print(f"\n{'#'*70}\n ATTACK SCENARIO: {attack_name}\n{'#'*70}")
            log.write(f"\n{'#'*70}\n ATTACK SCENARIO: {attack_name}\n{'#'*70}\n")

            for algo_name in algorithms:
                for bus_count in bus_cases:
                    run_key   = f"{attack_name}/{algo_name}_IEEE{bus_count}"
                    res_path  = _result_path(attack_name, algo_name, bus_count)

                    # ── Resume: skip if already done ──
                    if os.path.exists(res_path):
                        msg = f" SKIP: {run_key}"
                        print(msg); log.write(msg + "\n")
                        all_results[run_key] = _load_existing(res_path)
                        completed += 1
                        continue

                    # ── Run ──
                    hdr = f"\n RUN: {run_key}"
                    print(hdr); log.write(hdr + "\n")

                    try:
                        trainer = Trainer(
                            algo_name=algo_name,
                            bus_count=bus_count,
                            attack_name=attack_name,
                            n_episodes=ATTACK_RUN_CONFIG["n_episodes"],
                            max_steps=ATTACK_RUN_CONFIG["max_steps"],
                            eval_episodes=ATTACK_RUN_CONFIG["eval_episodes"],
                            seed=seed,
                        )
                        result = trainer.train()
                        all_results[run_key] = result

                    except Exception as exc:
                        import traceback
                        err = f"  ERROR in {run_key}: {exc}"
                        print(err); log.write(err + "\n")
                        traceback.print_exc()
                        all_results[run_key] = {"error": str(exc)}

                    completed += 1
                    elapsed   = time.time() - total_start
                    remaining = total - completed
                    runs_done = sum(1 for v in all_results.values()
                                   if "error" not in v and v)
                    per_run   = elapsed / max(runs_done, 1)
                    eta       = per_run * remaining
                    stats = (f"  Progress {completed}/{total} | "
                             f"Elapsed {elapsed/60:.1f} min | "
                             f"ETA {eta/60:.1f} min ({remaining} left)\n")
                    print(stats); log.write(stats)

    # ── Save combined JSON ────────────────────────────────────────────────────
    combined_path = os.path.join(per_attack_dir, "all_results.json")
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2, default=_json_convert)

    total_time = time.time() - total_start
    print(f"\n{'='*70}")
    print(f" DONE — {total} runs in {total_time/3600:.2f} h")
    print(f" Combined results: {combined_path}")
    print(f"{'='*70}")

    return all_results


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Per-Attack RL Training — 8 attacks × 6 algos × 5 buses"
    )
    p.add_argument("--attack", default=None, choices=ALL_ATTACK_SCENARIOS,
                   help="Train against a single attack type (default: all 8)")
    p.add_argument("--algo",   default=None, choices=ALL_ALGORITHMS,
                   help="Single algorithm (default: all 6)")
    p.add_argument("--bus",    default=None, type=int, choices=IEEE_CASES,
                   help="Single IEEE bus system (default: all 5)")
    p.add_argument("--seed",   default=42, type=int)
    p.add_argument("--plot-only", action="store_true",
                   help="Skip training; only regenerate plots from saved results")
    return p.parse_args()


def main():
    args = parse_args()

    if args.plot_only:
        from utils.attack_plots import generate_all_attack_plots
        generate_all_attack_plots()
        return

    attacks = [args.attack] if args.attack else ALL_ATTACK_SCENARIOS
    algos   = [args.algo]   if args.algo   else ALL_ALGORITHMS
    buses   = [args.bus]    if args.bus    else IEEE_CASES

    n_runs = len(attacks) * len(algos) * len(buses)
    print(f"\n  Scheduled: {n_runs} runs  "
          f"({len(attacks)} attacks × {len(algos)} algos × {len(buses)} buses)")

    all_results = run_per_attack_experiments(
        attack_scenarios=attacks,
        algorithms=algos,
        bus_cases=buses,
        seed=args.seed,
    )

    from utils.attack_plots import generate_all_attack_plots
    generate_all_attack_plots()

    print("\n" + "=" * 70)
    print(" ALL DONE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
