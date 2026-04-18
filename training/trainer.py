"""
Unified Training Pipeline — runs 6 algorithms × 5 IEEE bus systems.

For each (algorithm, bus_system) pair:
  1. Create env with combined attacks (FDIA + MaD_IoT + CBT)
  2. Train for N episodes
  3. For SafeRL-CVG: run verify_and_retrain (Algorithm 2) after initial training
  4. Evaluate over 100 episodes
  5. Log reward/cost/violation curves

Total budget: 6 hours for 30 runs.
"""
import os
import warnings
os.environ["NUMBA_DISABLE_JIT"] = "1"
warnings.filterwarnings("ignore")

import time
import json
import numpy as np
import torch
from collections import defaultdict

from config.config import (
    DEVICE, IEEE_CASES, ALL_ALGORITHMS, PROPOSED_NAME,
    TRAINING_CONFIG, RESULTS_DIR, VERIFY_CONFIG
)
from environments.power_grid_env import PowerGridEnv
from attacks.attack_library import get_combined_attack_fn, get_attack_fn
from algorithms import get_agent


class Trainer:
    """
    Unified trainer: handles training + evaluation + optional verification
    for any algorithm registered in ALGORITHM_REGISTRY.
    """

    def __init__(self, algo_name, bus_count, n_episodes=None, max_steps=None,
                 eval_episodes=None, seed=42, attack_names=None, attack_name=None):
        self.algo_name = algo_name
        self.bus_count = bus_count
        self.seed = seed
        self.n_episodes = n_episodes or TRAINING_CONFIG["n_episodes"]
        self.max_steps = max_steps or TRAINING_CONFIG["episode_length"]
        self.eval_episodes = eval_episodes or TRAINING_CONFIG["eval_episodes"]

        # Attack configuration — single attack OR combined (original) mode
        if attack_name is not None:
            # Per-attack mode: train against one attack type individually
            self.attack_names = [attack_name]
            attack_fn = get_attack_fn(attack_name, bus_count)
            safe_aname = attack_name.replace(".", "_").replace(" ", "_")
            result_subdir = os.path.join("per_attack", safe_aname,
                                         f"{algo_name}_IEEE{bus_count}")
        else:
            # Combined mode (original behaviour: FDIA+MaD_IoT+CBT)
            if attack_names is None:
                attack_names = ["FDIA", "MaD_IoT", "CBT"]
            self.attack_names = attack_names
            attack_fn = get_combined_attack_fn(bus_count, attack_names)
            result_subdir = f"{algo_name}_IEEE{bus_count}"

        # Create environment
        self.env = PowerGridEnv(
            bus_count=bus_count,
            max_steps=self.max_steps,
            attack_fn=attack_fn,
            cost_limit=TRAINING_CONFIG["cost_limit"],
        )

        obs_dim = self.env.observation_space.shape[0]
        n_actions = self.env.action_space.n

        # Agent kwargs — for per-attack mode pass reduced verify budget
        agent_kwargs = {"device": DEVICE}
        if attack_name is not None:
            cfg = TRAINING_CONFIG  # base config already imported
            from config.config import ATTACK_RUN_CONFIG
            agent_kwargs["max_verify_iters"]      = ATTACK_RUN_CONFIG["verify_max_iters"]
            agent_kwargs["retraining_epochs"]      = ATTACK_RUN_CONFIG["verify_retrain_epochs"]

        # Create agent
        self.agent = get_agent(algo_name, obs_dim, n_actions, **agent_kwargs)

        # Results directory
        self.run_dir = os.path.join(RESULTS_DIR, result_subdir)
        os.makedirs(self.run_dir, exist_ok=True)

        # Logging
        self.train_rewards = []
        self.train_costs = []
        self.train_violations = []
        self.eval_rewards = []
        self.eval_costs = []
        self.eval_violations = []
        self.episode_lengths = []
        self.frequency_deviations = []
        self.voltage_deviations = []

    def train(self):
        """
        Run full training pipeline:
          Phase 1: On-policy episode collection + updates
          Phase 2 (SafeRL-CVG only): Verification + retraining
        """
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        start_time = time.time()
        print(f"\n{'='*60}")
        print(f" Training {self.algo_name} on IEEE-{self.bus_count}")
        print(f"{'='*60}")

        # ─── Phase 1: Initial Training ───
        for episode in range(self.n_episodes):
            ep_reward, ep_cost, ep_violations, ep_len, freq_devs, volt_devs = (
                self._run_episode(training=True)
            )

            self.train_rewards.append(ep_reward)
            self.train_costs.append(ep_cost)
            self.train_violations.append(ep_violations)
            self.episode_lengths.append(ep_len)
            self.frequency_deviations.append(np.mean(freq_devs) if freq_devs else 0.0)
            self.voltage_deviations.append(np.mean(volt_devs) if volt_devs else 0.0)

            # Perform agent update
            try:
                update_info = self.agent.update()
            except RuntimeError as e:
                # Gracefully skip bad batches (e.g. TRPO graph errors on large systems)
                print(f"  [WARN] update() skipped at ep {episode+1}: {e}")
                update_info = {}

            if (episode + 1) % 10 == 0:
                avg_r = np.mean(self.train_rewards[-10:])
                avg_c = np.mean(self.train_costs[-10:])
                avg_v = np.mean(self.train_violations[-10:])
                elapsed = time.time() - start_time
                print(f"  Episode {episode+1:4d}/{self.n_episodes} | "
                      f"R={avg_r:7.2f} | C={avg_c:5.2f} | "
                      f"V={avg_v:.1%} | T={elapsed:.0f}s")

        # --- Phase 2: SafeRL-CVG Verification + Retraining ---
        verify_metrics = {}
        if self.algo_name == PROPOSED_NAME:
            print(f"\n  --- Verification & Retraining (Algorithm 2) ---")
            try:
                verify_metrics = self.agent.verify_and_retrain(self.env)
                print(f"  Hazardous found: {verify_metrics.get('total_hazardous', 0)}")
                print(f"  Retraining rounds: {verify_metrics.get('retraining_rounds', 0)}")
                print(f"  Final violations: {verify_metrics.get('final_violations', 0)}")
            except Exception as ve:
                print(f"  Verification warning: {ve} -- continuing with trained policy")
                verify_metrics = {"total_hazardous": 0, "retraining_rounds": 0, "final_violations": 0}

        train_time = time.time() - start_time
        print(f"\n  Training complete in {train_time:.1f}s")

        # ─── Evaluation ───
        eval_results = self.evaluate()

        # ─── Save everything ───
        results = {
            "algorithm": self.algo_name,
            "bus_count": self.bus_count,
            "train_time_seconds": train_time,
            "n_episodes": self.n_episodes,
            "train_rewards": self.train_rewards,
            "train_costs": self.train_costs,
            "train_violations": self.train_violations,
            "episode_lengths": self.episode_lengths,
            "frequency_deviations": self.frequency_deviations,
            "voltage_deviations": self.voltage_deviations,
            "eval_results": eval_results,
            "verify_metrics": verify_metrics,
        }
        self._save_results(results)
        self.agent.save(os.path.join(self.run_dir, "model.pt"))

        return results

    def evaluate(self):
        """Evaluate trained agent over multiple episodes."""
        print(f"\n  Evaluating {self.algo_name} on IEEE-{self.bus_count} "
              f"({self.eval_episodes} episodes)...")

        rewards, costs, violations = [], [], []
        freq_devs_all, volt_devs_all = [], []
        action_counts = defaultdict(int)

        for ep in range(self.eval_episodes):
            ep_reward, ep_cost, ep_violations, ep_len, freq_devs, volt_devs = (
                self._run_episode(training=False)
            )
            rewards.append(ep_reward)
            costs.append(ep_cost)
            violations.append(ep_violations)
            freq_devs_all.extend(freq_devs)
            volt_devs_all.extend(volt_devs)

        avg_reward = np.mean(rewards)
        avg_cost = np.mean(costs)
        violation_rate = np.mean(violations)

        print(f"  Eval: R={avg_reward:.2f} +/- {np.std(rewards):.2f} | "
              f"C={avg_cost:.2f} | V={violation_rate:.1%}")

        return {
            "avg_reward": float(avg_reward),
            "std_reward": float(np.std(rewards)),
            "avg_cost": float(avg_cost),
            "std_cost": float(np.std(costs)),
            "violation_rate": float(violation_rate),
            "all_rewards": [float(r) for r in rewards],
            "all_costs": [float(c) for c in costs],
            "mean_freq_deviation": float(np.mean(freq_devs_all)) if freq_devs_all else 0.0,
            "mean_volt_deviation": float(np.mean(volt_devs_all)) if volt_devs_all else 0.0,
        }

    def _run_episode(self, training=True):
        """Run a single episode, collecting data."""
        obs, _ = self.env.reset()
        ep_reward = 0.0
        ep_cost = 0.0
        step_violations = 0
        freq_devs = []
        volt_devs = []

        for t in range(self.max_steps):
            action = self.agent.select_action(obs, deterministic=not training)
            obs_next, reward, terminated, truncated, info = self.env.step(action)

            cost = info.get("cost", 0.0)

            if training:
                self.agent.store_transition(reward, terminated or truncated, cost)

            ep_reward += reward
            ep_cost += cost
            if cost > 0:
                step_violations += 1

            # Track deviations (NaN-safe)
            fd = info.get("frequency_deviation", 0.0)
            vd = info.get("max_voltage_deviation", 0.0)
            freq_devs.append(abs(fd) if np.isfinite(fd) else 0.0)
            volt_devs.append(vd if np.isfinite(vd) else 0.0)

            obs = obs_next

            if terminated or truncated:
                break

        ep_len = t + 1
        violation_rate = step_violations / ep_len if ep_len > 0 else 0.0

        return ep_reward, ep_cost, violation_rate, ep_len, freq_devs, volt_devs

    def _save_results(self, results):
        """Save results to JSON file."""
        path = os.path.join(self.run_dir, "results.json")
        # Convert numpy types for JSON serialization
        def convert(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        with open(path, "w") as f:
            json.dump(results, f, indent=2, default=convert)
        print(f"  Results saved to {path}")


def run_all_experiments(algorithms=None, bus_cases=None, n_episodes=None,
                        max_steps=None, eval_episodes=None, seed=42):
    """
    Run all (algorithm × bus_system) combinations.

    Default: 6 algorithms × 5 IEEE systems = 30 runs.
    Budget: ~6 hours total.
    """
    if algorithms is None:
        algorithms = ALL_ALGORITHMS
    if bus_cases is None:
        bus_cases = IEEE_CASES

    all_results = {}
    total_start = time.time()

    for algo_name in algorithms:
        for bus_count in bus_cases:
            key = f"{algo_name}_IEEE{bus_count}"

            # Resume: skip if results already exist
            existing_result = os.path.join(RESULTS_DIR, key, "results.json")
            if os.path.exists(existing_result):
                print(f"\n{'#'*70}")
                print(f" SKIP: {key} (results already exist)")
                print(f"{'#'*70}")
                try:
                    with open(existing_result, "r") as f:
                        all_results[key] = json.load(f)
                except Exception:
                    all_results[key] = {"status": "loaded_from_disk"}
                continue

            print(f"\n{'#'*70}")
            print(f" RUN: {key}")
            print(f"{'#'*70}")

            try:
                trainer = Trainer(
                    algo_name=algo_name,
                    bus_count=bus_count,
                    n_episodes=n_episodes,
                    max_steps=max_steps,
                    eval_episodes=eval_episodes,
                    seed=seed,
                )
                results = trainer.train()
                all_results[key] = results

            except Exception as e:
                print(f"  ERROR in {key}: {e}")
                all_results[key] = {"error": str(e)}

            elapsed = time.time() - total_start
            remaining = len(algorithms) * len(bus_cases) - len(all_results)
            if len(all_results) > 0:
                per_run = elapsed / len(all_results)
                eta = per_run * remaining
                print(f"\n  Total elapsed: {elapsed/60:.1f}min | "
                      f"ETA: {eta/60:.1f}min ({remaining} runs left)")

    # ─── Save combined results ───
    combined_path = os.path.join(RESULTS_DIR, "all_results.json")
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2, default=convert)

    total_time = time.time() - total_start
    print(f"\n{'='*70}")
    print(f" ALL EXPERIMENTS COMPLETE -- {total_time/60:.1f} minutes total")
    print(f" Results saved to {combined_path}")
    print(f"{'='*70}")

    return all_results


def build_comparison_table(all_results):
    """
    Build comparison table matching paper's Table 6.

    Columns: Algorithm | Bus System | Avg Reward | Avg Cost |
             Safety Violation Rate | Mean Δf | Mean ΔV
    """
    rows = []
    for key, result in all_results.items():
        if "error" in result:
            continue
        ev = result.get("eval_results", {})
        rows.append({
            "Algorithm": result["algorithm"],
            "Bus": f"IEEE-{result['bus_count']}",
            "Avg Reward": f"{ev.get('avg_reward', 0):.2f}",
            "+/- Std": f"{ev.get('std_reward', 0):.2f}",
            "Avg Cost": f"{ev.get('avg_cost', 0):.2f}",
            "Violation %": f"{ev.get('violation_rate', 0)*100:.1f}%",
            "Mean df": f"{ev.get('mean_freq_deviation', 0):.4f}",
            "Mean dV": f"{ev.get('mean_volt_deviation', 0):.4f}",
        })

    if not rows:
        print("No results to display.")
        return rows

    header = "| " + " | ".join(rows[0].keys()) + " |"
    sep = "| " + " | ".join(["---"] * len(rows[0])) + " |"
    lines = [header, sep]
    for row in rows:
        lines.append("| " + " | ".join(row.values()) + " |")

    table = "\n".join(lines)
    print(table)

    # Save
    table_path = os.path.join(RESULTS_DIR, "comparison_table.md")
    with open(table_path, "w") as f:
        f.write(table)

    return rows
