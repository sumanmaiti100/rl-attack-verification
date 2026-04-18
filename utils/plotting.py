"""
Plotting utilities — generates paper-matching figures.

Generates:
  - Fig 7:  Rewards during training (all algos, per bus system)
  - Fig 8:  Frequency deviation Δf over time
  - Fig 9:  Voltage deviation ΔV over time
  - Fig 10: Action distribution bar chart
  - Fig 14: Safety violation rate comparison
  - Table 6: Comparison table (reward, cost, violation rate)
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config.config import (
    RESULTS_DIR, ALL_ALGORITHMS, IEEE_CASES, PROPOSED_NAME,
    PLOT_CONFIG, BASELINE_NAMES
)


# ─── Color / Style ───
COLORS = {
    "SafeRL-CVG": "#e74c3c",       # Red (proposed)
    "PPO-Lagrangian": "#3498db",    # Blue
    "CPO": "#2ecc71",              # Green
    "RCPO": "#9b59b6",            # Purple
    "TRPO-Lagrangian": "#f39c12",  # Orange
    "FOCOPS": "#1abc9c",           # Teal
}

LINE_STYLES = {
    "SafeRL-CVG": "-",
    "PPO-Lagrangian": "--",
    "CPO": "-.",
    "RCPO": ":",
    "TRPO-Lagrangian": "--",
    "FOCOPS": "-.",
}

MARKERS = {
    "SafeRL-CVG": "o",
    "PPO-Lagrangian": "s",
    "CPO": "^",
    "RCPO": "D",
    "TRPO-Lagrangian": "v",
    "FOCOPS": "P",
}


def _smooth(data, window=50):
    """Exponential moving average smoothing."""
    if len(data) < window:
        window = max(1, len(data) // 2)
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="valid")


def _load_results(algo_name, bus_count):
    """Load results JSON for a specific run."""
    path = os.path.join(RESULTS_DIR, f"{algo_name}_IEEE{bus_count}", "results.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def plot_training_rewards(bus_count, save=True, show=False):
    """
    Fig 7: Training reward curves for all algorithms on one bus system.
    """
    fig, ax = plt.subplots(figsize=PLOT_CONFIG["figsize"], dpi=PLOT_CONFIG["dpi"])

    for algo in ALL_ALGORITHMS:
        results = _load_results(algo, bus_count)
        if results is None:
            continue
        rewards = results["train_rewards"]
        smoothed = _smooth(rewards, PLOT_CONFIG["smooth_window"])
        ax.plot(smoothed,
                color=COLORS.get(algo, "gray"),
                linestyle=LINE_STYLES.get(algo, "-"),
                label=algo, linewidth=2)

    ax.set_xlabel("Episode", fontsize=PLOT_CONFIG["font_size"])
    ax.set_ylabel("Episode Reward", fontsize=PLOT_CONFIG["font_size"])
    ax.set_title(f"Training Rewards — IEEE {bus_count}-Bus", fontsize=PLOT_CONFIG["font_size"] + 2)
    ax.legend(fontsize=PLOT_CONFIG["font_size"] - 2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, f"fig7_rewards_IEEE{bus_count}.png")
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved: {path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_frequency_deviation(bus_count, save=True, show=False):
    """
    Fig 8: Frequency deviation Δf during training for all algorithms.
    """
    fig, ax = plt.subplots(figsize=PLOT_CONFIG["figsize"], dpi=PLOT_CONFIG["dpi"])

    for algo in ALL_ALGORITHMS:
        results = _load_results(algo, bus_count)
        if results is None:
            continue
        freq = results.get("frequency_deviations", [])
        if not freq:
            continue
        smoothed = _smooth(freq, PLOT_CONFIG["smooth_window"])
        ax.plot(smoothed,
                color=COLORS.get(algo, "gray"),
                linestyle=LINE_STYLES.get(algo, "-"),
                label=algo, linewidth=2)

    ax.set_xlabel("Episode", fontsize=PLOT_CONFIG["font_size"])
    ax.set_ylabel("|Δf| (Hz)", fontsize=PLOT_CONFIG["font_size"])
    ax.set_title(f"Frequency Deviation — IEEE {bus_count}-Bus", fontsize=PLOT_CONFIG["font_size"] + 2)
    ax.legend(fontsize=PLOT_CONFIG["font_size"] - 2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, f"fig8_freq_IEEE{bus_count}.png")
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved: {path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_voltage_deviation(bus_count, save=True, show=False):
    """
    Fig 9: Voltage deviation ΔV during training for all algorithms.
    """
    fig, ax = plt.subplots(figsize=PLOT_CONFIG["figsize"], dpi=PLOT_CONFIG["dpi"])

    for algo in ALL_ALGORITHMS:
        results = _load_results(algo, bus_count)
        if results is None:
            continue
        volt = results.get("voltage_deviations", [])
        if not volt:
            continue
        smoothed = _smooth(volt, PLOT_CONFIG["smooth_window"])
        ax.plot(smoothed,
                color=COLORS.get(algo, "gray"),
                linestyle=LINE_STYLES.get(algo, "-"),
                label=algo, linewidth=2)

    ax.set_xlabel("Episode", fontsize=PLOT_CONFIG["font_size"])
    ax.set_ylabel("Max |ΔV| (p.u.)", fontsize=PLOT_CONFIG["font_size"])
    ax.set_title(f"Voltage Deviation — IEEE {bus_count}-Bus", fontsize=PLOT_CONFIG["font_size"] + 2)
    ax.legend(fontsize=PLOT_CONFIG["font_size"] - 2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, f"fig9_voltage_IEEE{bus_count}.png")
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved: {path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_safety_violations(save=True, show=False):
    """
    Fig 14: Safety violation rate comparison (bar chart, all algos × all bus systems).
    """
    fig, ax = plt.subplots(figsize=(14, 8), dpi=PLOT_CONFIG["dpi"])

    x = np.arange(len(IEEE_CASES))
    width = 0.12  # bar width
    n_algos = len(ALL_ALGORITHMS)

    for i, algo in enumerate(ALL_ALGORITHMS):
        violations = []
        for bus in IEEE_CASES:
            results = _load_results(algo, bus)
            if results is not None:
                ev = results.get("eval_results", {})
                violations.append(ev.get("violation_rate", 0.0) * 100)
            else:
                violations.append(0.0)

        offset = (i - n_algos / 2 + 0.5) * width
        bars = ax.bar(x + offset, violations, width,
                      color=COLORS.get(algo, "gray"),
                      label=algo, edgecolor="white", linewidth=0.5)

    ax.set_xlabel("IEEE Bus System", fontsize=PLOT_CONFIG["font_size"])
    ax.set_ylabel("Safety Violation Rate (%)", fontsize=PLOT_CONFIG["font_size"])
    ax.set_title("Safety Violation Comparison", fontsize=PLOT_CONFIG["font_size"] + 2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"IEEE-{b}" for b in IEEE_CASES])
    ax.legend(fontsize=PLOT_CONFIG["font_size"] - 2)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "fig14_violations.png")
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved: {path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_reward_comparison(save=True, show=False):
    """
    Table 6 as bar chart: Average evaluation reward across bus systems.
    """
    fig, ax = plt.subplots(figsize=(14, 8), dpi=PLOT_CONFIG["dpi"])

    x = np.arange(len(IEEE_CASES))
    width = 0.12
    n_algos = len(ALL_ALGORITHMS)

    for i, algo in enumerate(ALL_ALGORITHMS):
        rewards = []
        stds = []
        for bus in IEEE_CASES:
            results = _load_results(algo, bus)
            if results is not None:
                ev = results.get("eval_results", {})
                rewards.append(ev.get("avg_reward", 0.0))
                stds.append(ev.get("std_reward", 0.0))
            else:
                rewards.append(0.0)
                stds.append(0.0)

        offset = (i - n_algos / 2 + 0.5) * width
        ax.bar(x + offset, rewards, width, yerr=stds,
               color=COLORS.get(algo, "gray"),
               label=algo, edgecolor="white", linewidth=0.5,
               capsize=3)

    ax.set_xlabel("IEEE Bus System", fontsize=PLOT_CONFIG["font_size"])
    ax.set_ylabel("Average Reward", fontsize=PLOT_CONFIG["font_size"])
    ax.set_title("Reward Comparison (Evaluation)", fontsize=PLOT_CONFIG["font_size"] + 2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"IEEE-{b}" for b in IEEE_CASES])
    ax.legend(fontsize=PLOT_CONFIG["font_size"] - 2)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "reward_comparison.png")
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved: {path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_cost_comparison(save=True, show=False):
    """
    Average evaluation cost across bus systems.
    """
    fig, ax = plt.subplots(figsize=(14, 8), dpi=PLOT_CONFIG["dpi"])

    x = np.arange(len(IEEE_CASES))
    width = 0.12
    n_algos = len(ALL_ALGORITHMS)

    for i, algo in enumerate(ALL_ALGORITHMS):
        costs = []
        for bus in IEEE_CASES:
            results = _load_results(algo, bus)
            if results is not None:
                ev = results.get("eval_results", {})
                costs.append(ev.get("avg_cost", 0.0))
            else:
                costs.append(0.0)

        offset = (i - n_algos / 2 + 0.5) * width
        ax.bar(x + offset, costs, width,
               color=COLORS.get(algo, "gray"),
               label=algo, edgecolor="white", linewidth=0.5)

    ax.set_xlabel("IEEE Bus System", fontsize=PLOT_CONFIG["font_size"])
    ax.set_ylabel("Average Cost", fontsize=PLOT_CONFIG["font_size"])
    ax.set_title("Cost Comparison (Evaluation)", fontsize=PLOT_CONFIG["font_size"] + 2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"IEEE-{b}" for b in IEEE_CASES])
    ax.legend(fontsize=PLOT_CONFIG["font_size"] - 2)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "cost_comparison.png")
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved: {path}")
    if show:
        plt.show()
    plt.close(fig)


def generate_all_plots():
    """Generate all paper figures from saved results."""
    print("\n" + "=" * 60)
    print(" Generating Plots")
    print("=" * 60)

    for bus in IEEE_CASES:
        plot_training_rewards(bus)
        plot_frequency_deviation(bus)
        plot_voltage_deviation(bus)

    plot_safety_violations()
    plot_reward_comparison()
    plot_cost_comparison()

    print("\n  All plots generated!")
