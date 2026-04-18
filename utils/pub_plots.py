"""
Publication-quality figures:
  1. Reward curves with variance bands  (all algos × all bus systems, 1×5 panel)
  2. Cost curves with variance bands    (all algos × all bus systems, 1×5 panel)
  3. Eval reward bar + error bars
  4. Eval cost bar + error bars

Attack scenario note:
  Training is run under a *simultaneous* combination of three attacks:
    FDIA  (False Data Injection Attack)
    MaD-IoT  (High-wattage IoT load manipulation)
    CBT  (Circuit Breaker Tampering)
  All costs and rewards shown are therefore under this joint attack scenario —
  NOT averaged over individual attack types. The cost limit d=25.0 is the
  per-episode safety threshold used by all constrained-RL methods.

SafeRL-CVG is rendered bold/thick to distinguish the proposed method.
Output: results/pub_rewards.pdf + .png
        results/pub_costs.pdf   + .png
        results/pub_eval_reward.pdf + .png
        results/pub_eval_cost.pdf   + .png
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

# Make sure project root is on path when run standalone
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config.config import RESULTS_DIR, ALL_ALGORITHMS, IEEE_CASES, PROPOSED_NAME, TRAINING_CONFIG

COST_LIMIT = TRAINING_CONFIG["cost_limit"]

# ───────────────────────────────────────────────────────────────────────────────
#  Global typography — publication style
# ───────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif"],
    "font.size":          11,
    "axes.titlesize":     12,
    "axes.labelsize":     11,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "legend.fontsize":    9,
    "legend.framealpha":  0.85,
    "legend.edgecolor":   "0.7",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.linestyle":     "--",
    "grid.linewidth":     0.5,
    "grid.alpha":         0.4,
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
})

# ───────────────────────────────────────────────────────────────────────────────
#  Per-algorithm visual identity
# ───────────────────────────────────────────────────────────────────────────────
STYLE = {
    #  algo              color        linestyle  linewidth  marker  zorder  alpha_band
    "SafeRL-CVG":      ("#c0392b",   "-",        3.5,       "o",    6,      0.20),
    "PPO-Lagrangian":  ("#2980b9",   "--",       1.8,       "s",    3,      0.12),
    "CPO":             ("#27ae60",   "-.",       1.8,       "^",    3,      0.12),
    "RCPO":            ("#8e44ad",   ":",        1.8,       "D",    3,      0.12),
    "TRPO-Lagrangian": ("#e67e22",   (0,(5,2)),  1.8,       "v",    3,      0.12),
    "FOCOPS":          ("#16a085",   (0,(3,1,1,1)), 1.8,   "P",    3,      0.12),
}

MARKER_EVERY = 12   # plot a marker every N smoothed samples
SMOOTH_MEAN  = 10   # rolling mean window
SMOOTH_STD   = 10   # rolling std window


# ───────────────────────────────────────────────────────────────────────────────
#  Helpers
# ───────────────────────────────────────────────────────────────────────────────
def _load(algo, bus):
    path = os.path.join(RESULTS_DIR, f"{algo}_IEEE{bus}", "results.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _rolling_mean_std(data, win):
    """Return (x_indices, rolling_mean, rolling_std) with equal length."""
    arr = np.array(data, dtype=float)
    n = len(arr)
    if n < 2:
        return np.arange(n), arr.copy(), np.zeros(n)
    hw = win // 2
    means, stds = [], []
    for i in range(n):
        lo = max(0, i - hw)
        hi = min(n, i + hw + 1)
        chunk = arr[lo:hi]
        means.append(chunk.mean())
        stds.append(chunk.std(ddof=0))
    return np.arange(n), np.array(means), np.array(stds)


def _add_curve(ax, data, algo):
    """Draw one smoothed curve + shaded variance band onto ax."""
    color, ls, lw, marker, zo, ab = STYLE.get(
        algo, ("#555555", "-", 1.5, ".", 2, 0.10)
    )
    x, mu, sigma = _rolling_mean_std(data, SMOOTH_MEAN)
    _, _,  sig2  = _rolling_mean_std(data, SMOOTH_STD)

    # shade ± 1σ
    ax.fill_between(x, mu - sig2, mu + sig2,
                    color=color, alpha=ab, linewidth=0)

    # main line  (proposed = thicker + marker)
    mk = marker if algo == PROPOSED_NAME else "None"
    me = MARKER_EVERY if algo == PROPOSED_NAME else 1
    ax.plot(x, mu,
            color=color, linestyle=ls, linewidth=lw,
            marker=mk, markevery=me, markersize=5,
            zorder=zo, label=algo)


def _bus_label(bus):
    return f"IEEE-{bus}"


# ───────────────────────────────────────────────────────────────────────────────
#  Figure 1 — Reward with variance
# ───────────────────────────────────────────────────────────────────────────────
def plot_pub_rewards(save=True):
    ncols = len(IEEE_CASES)
    fig, axes = plt.subplots(1, ncols,
                             figsize=(3.5 * ncols, 3.8),
                             sharey=False)
    fig.subplots_adjust(wspace=0.32, bottom=0.30)

    for ax, bus in zip(axes, IEEE_CASES):
        for algo in ALL_ALGORITHMS:
            res = _load(algo, bus)
            if res is None:
                continue
            _add_curve(ax, res["train_rewards"], algo)

        ax.set_title(_bus_label(bus), fontweight="bold")
        ax.set_xlabel("Episode")
        if ax is axes[0]:
            ax.set_ylabel("Episode Reward")
        # clean x ticks
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=4))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))

    # ── unified legend at bottom ──
    handles, labels = axes[0].get_legend_handles_labels()
    # collect from all axes to catch algos missing from ax[0]
    all_h, all_l = {}, {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            all_h[l] = h
            all_l[l] = l
    # keep ALL_ALGORITHMS order
    ordered_h = [all_h[a] for a in ALL_ALGORITHMS if a in all_h]
    ordered_l = [a for a in ALL_ALGORITHMS if a in all_h]
    # manually bold the proposed entry in legend
    leg = fig.legend(ordered_h, ordered_l,
                     loc="lower center",
                     ncol=len(ordered_l),
                     bbox_to_anchor=(0.5, 0.01),
                     frameon=True,
                     handlelength=2.5,
                     columnspacing=1.2)
    for text in leg.get_texts():
        if text.get_text() == PROPOSED_NAME:
            text.set_fontweight("bold")

    fig.suptitle("Training Reward Curves with Variance  (shading = ±1σ)  —  joint FDIA+MaD-IoT+CBT attack",
                 fontsize=13, fontweight="bold", y=1.01)

    if save:
        base = os.path.join(RESULTS_DIR, "pub_rewards")
        fig.savefig(base + ".png")
        fig.savefig(base + ".pdf")
        print(f"  Saved: {base}.png / .pdf")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────────
#  Figure 2 — Cost with variance
# ───────────────────────────────────────────────────────────────────────────────
def plot_pub_costs(save=True):
    ncols = len(IEEE_CASES)
    fig, axes = plt.subplots(1, ncols,
                             figsize=(3.5 * ncols, 3.8),
                             sharey=False)
    fig.subplots_adjust(wspace=0.32, bottom=0.30)

    for ax, bus in zip(axes, IEEE_CASES):
        for algo in ALL_ALGORITHMS:
            res = _load(algo, bus)
            if res is None:
                continue
            costs = res.get("train_costs", [])
            if not costs:
                continue
            _add_curve(ax, costs, algo)

        # cost limit horizontal line
        ax.axhline(COST_LIMIT, color="#c0392b", linewidth=1.4,
                   linestyle=(0, (4, 2)), alpha=0.85,
                   label=f"Cost limit (d={COST_LIMIT:.0f})" if ax is axes[0] else "_nolegend_")

        ax.set_title(_bus_label(bus), fontweight="bold")
        ax.set_xlabel("Episode")
        if ax is axes[0]:
            ax.set_ylabel("Episode Cost")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=4))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))

    # ── unified legend (algorithms + cost-limit indicator) ──
    all_h, all_l = {}, {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l != "_nolegend_":
                all_h[l] = h
    ordered_h = [all_h[a] for a in ALL_ALGORITHMS if a in all_h]
    ordered_l = [a for a in ALL_ALGORITHMS if a in all_h]
    # append cost-limit entry from axes[0]
    cl_key = f"Cost limit (d={COST_LIMIT:.0f})"
    if cl_key in all_h:
        ordered_h.append(all_h[cl_key])
        ordered_l.append(cl_key)

    leg = fig.legend(ordered_h, ordered_l,
                     loc="lower center",
                     ncol=min(len(ordered_l), 4),
                     bbox_to_anchor=(0.5, 0.00),
                     frameon=True,
                     handlelength=2.5,
                     columnspacing=1.2)
    for text in leg.get_texts():
        if text.get_text() == PROPOSED_NAME:
            text.set_fontweight("bold")
        if text.get_text() == cl_key:
            text.set_color("#c0392b")

    fig.suptitle("Training Cost Curves with Variance  (shading = ±1σ)  —  joint FDIA+MaD-IoT+CBT attack",
                 fontsize=13, fontweight="bold", y=1.01)

    if save:
        base = os.path.join(RESULTS_DIR, "pub_costs")
        fig.savefig(base + ".png")
        fig.savefig(base + ".pdf")
        print(f"  Saved: {base}.png / .pdf")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────────
#  Figure 3 — Eval reward bar + error bars  (grouped by bus, all algos)
# ───────────────────────────────────────────────────────────────────────────────
def plot_pub_eval_reward(save=True):
    n_bus   = len(IEEE_CASES)
    n_algo  = len(ALL_ALGORITHMS)
    width   = 0.13
    x       = np.arange(n_bus)

    fig, ax = plt.subplots(figsize=(11, 4.5))

    for i, algo in enumerate(ALL_ALGORITHMS):
        color = STYLE.get(algo, ("#555", "-", 1.5, ".", 2, 0.1))[0]
        rewards, stds = [], []
        for bus in IEEE_CASES:
            res = _load(algo, bus)
            ev  = res.get("eval_results", {}) if res else {}
            rewards.append(ev.get("avg_reward", 0.0))
            stds.append(ev.get("std_reward",   0.0))

        offset  = (i - n_algo / 2 + 0.5) * width
        lw_edge = 2.0 if algo == PROPOSED_NAME else 0.6
        bars = ax.bar(x + offset, rewards, width,
                      yerr=stds, capsize=3,
                      color=color, label=algo,
                      edgecolor="black", linewidth=lw_edge,
                      error_kw=dict(elinewidth=1.0, ecolor="black", capthick=1.0))
        # hatch the proposed algo bars for extra distinction
        if algo == PROPOSED_NAME:
            for bar in bars:
                bar.set_hatch("///")

    ax.set_xlabel("IEEE Bus System", labelpad=6)
    ax.set_ylabel("Average Evaluation Reward")
    ax.set_title("Evaluation Reward with Standard Deviation",
                 fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f"IEEE-{b}" for b in IEEE_CASES])
    ax.axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.5)
    ax.set_title("Evaluation Reward with Standard Deviation  —  joint FDIA+MaD-IoT+CBT attack",
                 fontweight="bold", pad=10)

    leg = ax.legend(loc="lower left", ncol=2, frameon=True)
    for text in leg.get_texts():
        if text.get_text() == PROPOSED_NAME:
            text.set_fontweight("bold")

    plt.tight_layout()
    if save:
        base = os.path.join(RESULTS_DIR, "pub_eval_reward")
        fig.savefig(base + ".png")
        fig.savefig(base + ".pdf")
        print(f"  Saved: {base}.png / .pdf")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────────
#  Figure 4 — Eval cost bar + error bars  (grouped by bus, all algos)
# ───────────────────────────────────────────────────────────────────────────────
def plot_pub_eval_cost(save=True):
    n_bus   = len(IEEE_CASES)
    n_algo  = len(ALL_ALGORITHMS)
    width   = 0.13
    x       = np.arange(n_bus)

    fig, ax = plt.subplots(figsize=(11, 4.5))

    for i, algo in enumerate(ALL_ALGORITHMS):
        color = STYLE.get(algo, ("#555", "-", 1.5, ".", 2, 0.1))[0]
        costs, stds = [], []
        for bus in IEEE_CASES:
            res = _load(algo, bus)
            ev  = res.get("eval_results", {}) if res else {}
            costs.append(ev.get("avg_cost",  0.0))
            stds.append(ev.get("std_cost",   0.0))

        offset  = (i - n_algo / 2 + 0.5) * width
        lw_edge = 2.0 if algo == PROPOSED_NAME else 0.6
        bars = ax.bar(x + offset, costs, width,
                      yerr=stds, capsize=3,
                      color=color, label=algo,
                      edgecolor="black", linewidth=lw_edge,
                      error_kw=dict(elinewidth=1.0, ecolor="black", capthick=1.0))
        if algo == PROPOSED_NAME:
            for bar in bars:
                bar.set_hatch("///")

    ax.set_xlabel("IEEE Bus System", labelpad=6)
    ax.set_ylabel("Average Evaluation Cost")
    ax.set_title("Evaluation Cost with Standard Deviation  —  joint FDIA+MaD-IoT+CBT attack",
                 fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f"IEEE-{b}" for b in IEEE_CASES])

    # cost limit line
    ax.axhline(COST_LIMIT, color="#c0392b", linewidth=1.8,
               linestyle=(0, (4, 2)), alpha=0.9,
               label=f"Cost limit  d={COST_LIMIT:.0f}")
    ax.text(x[-1] + 0.5 * width * n_algo, COST_LIMIT * 1.03,
            f"d = {COST_LIMIT:.0f}", color="#c0392b",
            fontsize=9, va="bottom", ha="right")

    leg = ax.legend(loc="upper left", ncol=2, frameon=True)
    for text in leg.get_texts():
        if text.get_text() == PROPOSED_NAME:
            text.set_fontweight("bold")

    plt.tight_layout()
    if save:
        base = os.path.join(RESULTS_DIR, "pub_eval_cost")
        fig.savefig(base + ".png")
        fig.savefig(base + ".pdf")
        print(f"  Saved: {base}.png / .pdf")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────────
#  Entry point
# ───────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating publication-quality figures...")
    plot_pub_rewards()
    plot_pub_costs()
    plot_pub_eval_reward()
    plot_pub_eval_cost()
    print("Done.")
