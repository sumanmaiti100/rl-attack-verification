"""
Per-Attack Publication-Quality Plots
=====================================
For each of the 8 attack scenarios, generates:
  train_{attack}.pdf/png  — 2×5 panel (reward + cost curves, all 6 algos, all 5 buses)
  safety_{attack}.pdf/png — 2×5 panel (|Δf| + |ΔV| curves, all 6 algos, all 5 buses)

Summary figures (all attacks combined):
  summary_eval_reward.pdf/png — eval reward, grouped by attack, bars per algo
  summary_eval_cost.pdf/png   — eval cost,   grouped by attack, bars per algo

SafeRL-CVG is bold/thick in every figure.
All training curves show ±1σ rolling variance bands.
Cost plots include the safety threshold line d=25.
"""
import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config.config import (
    RESULTS_DIR, ALL_ALGORITHMS, IEEE_CASES, PROPOSED_NAME,
    ALL_ATTACK_SCENARIOS, TRAINING_CONFIG,
)

COST_LIMIT = TRAINING_CONFIG["cost_limit"]

OUTPUT_DIR = os.path.join(RESULTS_DIR, "per_attack", "plots")

# ── aesthetics (match pub_plots.py) ──────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif"],
    "font.size":          10,
    "axes.titlesize":     10,
    "axes.labelsize":     9,
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
    "legend.fontsize":    8,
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

STYLE = {
    #  algo              color        linestyle          lw   marker  zorder  alpha_band
    "SafeRL-CVG":      ("#c0392b",   "-",               3.5, "o",    6,      0.20),
    "PPO-Lagrangian":  ("#2980b9",   "--",              1.8, "s",    3,      0.12),
    "CPO":             ("#27ae60",   "-.",              1.8, "^",    3,      0.12),
    "RCPO":            ("#8e44ad",   ":",               1.8, "D",    3,      0.12),
    "TRPO-Lagrangian": ("#e67e22",   (0, (5, 2)),       1.8, "v",    3,      0.12),
    "FOCOPS":          ("#16a085",   (0, (3, 1, 1, 1)), 1.8, "P",    3,      0.12),
}

ATTACK_LABELS = {
    "FDIA":        "FDIA [34,35]",
    "CVC":         "CVC [30,40]",
    "Replay":      "Replay [15]",
    "Scaling":     "Scaling [27]",
    "MaD_IoT":     "MaD IoT [33]",
    "MaD_IoT_2.0": "MaD IoT 2.0 [31]",
    "CBT":         "CBT [32]",
    "GAN_Grid":    "GAN-Grid",
}

MARKER_EVERY = 4   # marker every N smoothed points (fewer episodes = denser)
WIN = 5            # rolling window (narrower for short 20-ep runs)


# ── helpers ───────────────────────────────────────────────────────────────────

def _safe(name: str) -> str:
    return name.replace(".", "_").replace(" ", "_")


def _load(attack: str, algo: str, bus: int):
    path = os.path.join(
        RESULTS_DIR, "per_attack", _safe(attack),
        f"{algo}_IEEE{bus}", "results.json",
    )
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _rolling(data, win):
    """Return (x, rolling_mean, rolling_std) — centred window, full length."""
    arr = np.asarray(data, dtype=float)
    n   = len(arr)
    if n < 2:
        return np.arange(n), arr.copy(), np.zeros(n)
    hw = win // 2
    means, stds = [], []
    for i in range(n):
        lo = max(0, i - hw);  hi = min(n, i + hw + 1)
        chunk = arr[lo:hi]
        means.append(chunk.mean())
        stds.append(chunk.std(ddof=0))
    return np.arange(n), np.array(means), np.array(stds)


def _curve(ax, data, algo):
    """Draw smoothed line + ±1σ band for one algorithm."""
    s = STYLE.get(algo, ("#555", "-", 1.5, ".", 2, 0.10))
    color, ls, lw, marker, zo, ab = s
    x, mu, sigma = _rolling(data, WIN)
    ax.fill_between(x, mu - sigma, mu + sigma, color=color, alpha=ab, lw=0)
    mk_style = marker if algo == PROPOSED_NAME else "None"
    me       = MARKER_EVERY if algo == PROPOSED_NAME else 1
    ax.plot(x, mu, color=color, linestyle=ls, linewidth=lw,
            marker=mk_style, markevery=me, markersize=4,
            zorder=zo, label=algo)


def _unified_legend(fig, axes_flat):
    """Single legend below the figure for all algorithms."""
    all_h: dict = {}
    for ax in axes_flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in ("_nolegend_",) and l not in all_h:
                all_h[l] = h
    ordered_h = [all_h[a] for a in ALL_ALGORITHMS if a in all_h]
    ordered_l = [a          for a in ALL_ALGORITHMS if a in all_h]
    # also include cost-limit handle if present
    cl_key = f"d = {COST_LIMIT:.0f}"
    if cl_key in all_h:
        ordered_h.append(all_h[cl_key])
        ordered_l.append(cl_key)

    leg = fig.legend(ordered_h, ordered_l,
                     loc="lower center",
                     ncol=min(len(ordered_l), 4),
                     bbox_to_anchor=(0.5, 0.0),
                     frameon=True,
                     handlelength=2.2,
                     columnspacing=1.0,
                     borderpad=0.6)
    for t in leg.get_texts():
        if t.get_text() == PROPOSED_NAME:
            t.set_fontweight("bold")
        if t.get_text() == cl_key:
            t.set_color("#c0392b")
    return leg


def _save(fig, base_path):
    os.makedirs(os.path.dirname(base_path), exist_ok=True)
    fig.savefig(base_path + ".png")
    fig.savefig(base_path + ".pdf")
    print(f"  Saved: {base_path}.png / .pdf")
    plt.close(fig)


def _save_flat(fig, fname, flat_dir):
    """Save PNG only into a single flat folder."""
    os.makedirs(flat_dir, exist_ok=True)
    out = os.path.join(flat_dir, fname + ".png")
    fig.savefig(out)
    print(f"  Saved: {out}")
    plt.close(fig)


# ── per-attack training figure ────────────────────────────────────────────────

def plot_attack_training(attack: str, save=True):
    """
    2 rows × 5 cols:  row 0 = reward curves,  row 1 = cost curves.
    All 6 algorithms overlaid per bus system.  Cost row has d=25 line.
    """
    ncols = len(IEEE_CASES)
    fig, axes = plt.subplots(2, ncols, figsize=(3.4 * ncols, 6.2))
    fig.subplots_adjust(hspace=0.48, wspace=0.30, bottom=0.16)

    for col, bus in enumerate(IEEE_CASES):
        ax_r, ax_c = axes[0, col], axes[1, col]

        for algo in ALL_ALGORITHMS:
            res = _load(attack, algo, bus)
            if res is None:
                continue
            _curve(ax_r, res["train_rewards"], algo)
            costs = res.get("train_costs", [])
            if costs:
                _curve(ax_c, costs, algo)

        # cost limit dashed line
        cl_label = (f"d = {COST_LIMIT:.0f}" if col == 0 else "_nolegend_")
        ax_c.axhline(COST_LIMIT, color="#c0392b", linewidth=1.4,
                     linestyle=(0, (4, 2)), alpha=0.85, label=cl_label)

        ax_r.set_title(f"IEEE-{bus}", fontweight="bold")
        ax_c.set_xlabel("Episode")
        if col == 0:
            ax_r.set_ylabel("Episode Reward")
            ax_c.set_ylabel("Episode Cost")
        for ax in (ax_r, ax_c):
            ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=4))
            ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))

    label = ATTACK_LABELS.get(attack, attack)
    fig.suptitle(
        f"Training Curves  —  {label}  (shading = ±1σ)",
        fontsize=12, fontweight="bold", y=1.01,
    )
    _unified_legend(fig, axes.flat)

    if save:
        _save(fig, os.path.join(OUTPUT_DIR, f"train_{_safe(attack)}"))
    else:
        plt.close(fig)


# ── per-attack safety figure ──────────────────────────────────────────────────

def plot_attack_safety(attack: str, save=True):
    """
    2 rows × 5 cols:  row 0 = |Δf| (Hz),  row 1 = max |ΔV| (p.u.).
    All 6 algorithms overlaid per bus system.
    """
    ncols = len(IEEE_CASES)
    fig, axes = plt.subplots(2, ncols, figsize=(3.4 * ncols, 6.2))
    fig.subplots_adjust(hspace=0.48, wspace=0.30, bottom=0.16)

    for col, bus in enumerate(IEEE_CASES):
        ax_f, ax_v = axes[0, col], axes[1, col]

        for algo in ALL_ALGORITHMS:
            res = _load(attack, algo, bus)
            if res is None:
                continue
            freq = res.get("frequency_deviations", [])
            volt = res.get("voltage_deviations",   [])
            if freq: _curve(ax_f, freq, algo)
            if volt: _curve(ax_v, volt, algo)

        ax_f.set_title(f"IEEE-{bus}", fontweight="bold")
        ax_v.set_xlabel("Episode")
        if col == 0:
            ax_f.set_ylabel("|Δf|  (Hz)")
            ax_v.set_ylabel("Max |ΔV|  (p.u.)")
        for ax in (ax_f, ax_v):
            ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=4))
            ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))

    label = ATTACK_LABELS.get(attack, attack)
    fig.suptitle(
        f"Safety Metrics  —  {label}  (shading = ±1σ)",
        fontsize=12, fontweight="bold", y=1.01,
    )
    _unified_legend(fig, axes.flat)

    if save:
        _save(fig, os.path.join(OUTPUT_DIR, f"safety_{_safe(attack)}"))
    else:
        plt.close(fig)


# ── summary: eval reward across all attacks ───────────────────────────────────

def plot_eval_summary(metric: str = "avg_reward", save=True):
    """
    Grouped bar chart:  x-axis = 8 attack scenarios,  bars = 6 algorithms.
    Each bar value = mean eval metric averaged over the 5 IEEE bus systems.
    Error bars = std averaged over buses.
    """
    n_attacks = len(ALL_ATTACK_SCENARIOS)
    n_algo    = len(ALL_ALGORITHMS)
    width     = 0.11
    x         = np.arange(n_attacks)

    fig, ax = plt.subplots(figsize=(14, 4.8))

    for i, algo in enumerate(ALL_ALGORITHMS):
        color   = STYLE.get(algo, ("#555", "-", 1.5, ".", 2, 0.10))[0]
        vals, stds = [], []
        for att in ALL_ATTACK_SCENARIOS:
            bus_vals, bus_stds = [], []
            for bus in IEEE_CASES:
                res = _load(att, algo, bus)
                if res:
                    ev = res.get("eval_results", {})
                    bus_vals.append(ev.get(metric, 0.0))
                    std_key = "std_reward" if "reward" in metric else "std_cost"
                    bus_stds.append(ev.get(std_key, 0.0))
            vals.append(float(np.mean(bus_vals)) if bus_vals else 0.0)
            stds.append(float(np.mean(bus_stds)) if bus_stds else 0.0)

        offset  = (i - n_algo / 2 + 0.5) * width
        lw_edge = 2.0 if algo == PROPOSED_NAME else 0.5
        bars = ax.bar(x + offset, vals, width,
                      yerr=stds, capsize=2.5,
                      color=color, label=algo,
                      edgecolor="black", linewidth=lw_edge,
                      error_kw=dict(elinewidth=0.9, ecolor="black",
                                    capthick=0.9))
        if algo == PROPOSED_NAME:
            for b in bars:
                b.set_hatch("///")

    is_cost = "cost" in metric
    y_label = ("Avg Eval Cost  (mean over IEEE-14/39/57/118/300)"
               if is_cost else
               "Avg Eval Reward  (mean over IEEE-14/39/57/118/300)")
    title   = ("Evaluation Cost per Attack Scenario"
               if is_cost else
               "Evaluation Reward per Attack Scenario")

    ax.set_ylabel(y_label)
    ax.set_xlabel("Attack Scenario")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [ATTACK_LABELS.get(a, a) for a in ALL_ATTACK_SCENARIOS],
        rotation=28, ha="right", fontsize=8,
    )

    if is_cost:
        ax.axhline(COST_LIMIT, color="#c0392b", linewidth=1.6,
                   linestyle=(0, (4, 2)), alpha=0.9,
                   label=f"Cost limit  d = {COST_LIMIT:.0f}")
        ax.text(n_attacks - 0.15, COST_LIMIT * 1.03,
                f"d = {COST_LIMIT:.0f}", color="#c0392b", fontsize=8)
    else:
        ax.axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.5)

    leg = ax.legend(loc="lower left" if not is_cost else "upper left",
                    ncol=2, frameon=True)
    for t in leg.get_texts():
        if t.get_text() == PROPOSED_NAME:
            t.set_fontweight("bold")

    plt.tight_layout()

    fname_tag = "cost" if is_cost else "reward"
    if save:
        _save(fig, os.path.join(OUTPUT_DIR, f"summary_eval_{fname_tag}"))
    else:
        plt.close(fig)


# ── per-attack reward-only panel (1 row × 5 cols) ────────────────────────────

def plot_attack_reward(attack: str, save=True):
    """Reward curves only — 1 row × 5 cols, all algos, all buses."""
    ncols = len(IEEE_CASES)
    fig, axes = plt.subplots(1, ncols, figsize=(3.4 * ncols, 3.4))
    fig.subplots_adjust(wspace=0.30, bottom=0.22)

    for col, bus in enumerate(IEEE_CASES):
        ax = axes[col]
        for algo in ALL_ALGORITHMS:
            res = _load(attack, algo, bus)
            if res is None:
                continue
            _curve(ax, res["train_rewards"], algo)
        ax.set_title(f"IEEE-{bus}", fontweight="bold")
        ax.set_xlabel("Episode")
        if col == 0:
            ax.set_ylabel("Episode Reward")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=4))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))

    label = ATTACK_LABELS.get(attack, attack)
    fig.suptitle(
        f"Reward — {label}  (shading = ±1σ)",
        fontsize=11, fontweight="bold", y=1.02,
    )
    _unified_legend(fig, axes.flat)

    if save:
        _save(fig, os.path.join(OUTPUT_DIR, f"reward_{_safe(attack)}"))
    else:
        plt.close(fig)


# ── per-attack cost-only panel (1 row × 5 cols) ───────────────────────────────

def plot_attack_cost(attack: str, save=True):
    """Cost curves only — 1 row × 5 cols, all algos, all buses, with d limit."""
    ncols = len(IEEE_CASES)
    fig, axes = plt.subplots(1, ncols, figsize=(3.4 * ncols, 3.4))
    fig.subplots_adjust(wspace=0.30, bottom=0.22)

    for col, bus in enumerate(IEEE_CASES):
        ax = axes[col]
        for algo in ALL_ALGORITHMS:
            res = _load(attack, algo, bus)
            if res is None:
                continue
            costs = res.get("train_costs", [])
            if costs:
                _curve(ax, costs, algo)
        cl_label = (f"d = {COST_LIMIT:.0f}" if col == 0 else "_nolegend_")
        ax.axhline(COST_LIMIT, color="#c0392b", linewidth=1.4,
                   linestyle=(0, (4, 2)), alpha=0.85, label=cl_label)
        ax.set_title(f"IEEE-{bus}", fontweight="bold")
        ax.set_xlabel("Episode")
        if col == 0:
            ax.set_ylabel("Episode Cost")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=4))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))

    label = ATTACK_LABELS.get(attack, attack)
    fig.suptitle(
        f"Cost — {label}  (shading = ±1σ,  dashed = safety limit)",
        fontsize=11, fontweight="bold", y=1.02,
    )
    _unified_legend(fig, axes.flat)

    if save:
        _save(fig, os.path.join(OUTPUT_DIR, f"cost_{_safe(attack)}"))
    else:
        plt.close(fig)


# ── individual per-environment figure (reward + cost side-by-side) ────────────

def plot_single_env(attack: str, bus: int, save=True):
    """
    Reward (left) + Cost (right) for one attack × one bus system.
    All 6 algorithms overlaid with ±1σ bands.
    Saved as  env_{attack}_IEEE{bus}.png/pdf
    """
    fig, (ax_r, ax_c) = plt.subplots(1, 2, figsize=(8.0, 3.6))
    fig.subplots_adjust(wspace=0.32, bottom=0.20)

    any_data = False
    for algo in ALL_ALGORITHMS:
        res = _load(attack, algo, bus)
        if res is None:
            continue
        any_data = True
        _curve(ax_r, res["train_rewards"], algo)
        costs = res.get("train_costs", [])
        if costs:
            _curve(ax_c, costs, algo)

    if not any_data:
        plt.close(fig)
        return

    # cost limit line
    ax_c.axhline(COST_LIMIT, color="#c0392b", linewidth=1.4,
                 linestyle=(0, (4, 2)), alpha=0.85,
                 label=f"d = {COST_LIMIT:.0f}")

    for ax, ylabel in ((ax_r, "Episode Reward"), (ax_c, "Episode Cost")):
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=5))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))

    label = ATTACK_LABELS.get(attack, attack)
    fig.suptitle(
        f"{label} — IEEE-{bus}  (shading = ±1σ)",
        fontsize=11, fontweight="bold", y=1.02,
    )
    _unified_legend(fig, [ax_r, ax_c])

    if save:
        env_dir = os.path.join(OUTPUT_DIR, "per_env")
        _save(fig, os.path.join(env_dir, f"env_{_safe(attack)}_IEEE{bus}"))
    else:
        plt.close(fig)


# ── entry point ───────────────────────────────────────────────────────────────

def generate_all_attack_plots():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "per_env"), exist_ok=True)

    FLAT = os.path.join(RESULTS_DIR, "all_plots")
    os.makedirs(FLAT, exist_ok=True)

    print("\n" + "=" * 60)
    print(" Generating Per-Attack Publication Plots")
    print(f" Flat PNG folder: {FLAT}")
    print("=" * 60)

    for attack in ALL_ATTACK_SCENARIOS:
        label = ATTACK_LABELS.get(attack, attack)
        print(f"\n  [{label}]")
        tag = _safe(attack)

        # ── 2-row combined (reward+cost) ──
        ncols = len(IEEE_CASES)
        fig, axes = plt.subplots(2, ncols, figsize=(3.4 * ncols, 6.2))
        fig.subplots_adjust(hspace=0.48, wspace=0.30, bottom=0.16)
        for col, bus in enumerate(IEEE_CASES):
            ax_r, ax_c = axes[0, col], axes[1, col]
            for algo in ALL_ALGORITHMS:
                res = _load(attack, algo, bus)
                if res is None: continue
                _curve(ax_r, res["train_rewards"], algo)
                costs = res.get("train_costs", [])
                if costs: _curve(ax_c, costs, algo)
            cl_label = (f"d = {COST_LIMIT:.0f}" if col == 0 else "_nolegend_")
            ax_c.axhline(COST_LIMIT, color="#c0392b", linewidth=1.4,
                         linestyle=(0, (4, 2)), alpha=0.85, label=cl_label)
            ax_r.set_title(f"IEEE-{bus}", fontweight="bold")
            ax_c.set_xlabel("Episode")
            if col == 0:
                ax_r.set_ylabel("Episode Reward"); ax_c.set_ylabel("Episode Cost")
            for ax in (ax_r, ax_c):
                ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=4))
                ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
        fig.suptitle(f"Training Curves — {label}  (shading = ±1σ)",
                     fontsize=12, fontweight="bold", y=1.01)
        _unified_legend(fig, axes.flat)
        _save_flat(fig, f"train_{tag}", FLAT)

        # ── reward-only panel ──
        fig, axes1 = plt.subplots(1, ncols, figsize=(3.4 * ncols, 3.4))
        fig.subplots_adjust(wspace=0.30, bottom=0.22)
        for col, bus in enumerate(IEEE_CASES):
            ax = axes1[col]
            for algo in ALL_ALGORITHMS:
                res = _load(attack, algo, bus)
                if res: _curve(ax, res["train_rewards"], algo)
            ax.set_title(f"IEEE-{bus}", fontweight="bold"); ax.set_xlabel("Episode")
            if col == 0: ax.set_ylabel("Episode Reward")
            ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=4))
            ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
        fig.suptitle(f"Reward — {label}  (shading = ±1σ)",
                     fontsize=11, fontweight="bold", y=1.02)
        _unified_legend(fig, axes1.flat)
        _save_flat(fig, f"reward_{tag}", FLAT)

        # ── cost-only panel ──
        fig, axes2 = plt.subplots(1, ncols, figsize=(3.4 * ncols, 3.4))
        fig.subplots_adjust(wspace=0.30, bottom=0.22)
        for col, bus in enumerate(IEEE_CASES):
            ax = axes2[col]
            for algo in ALL_ALGORITHMS:
                res = _load(attack, algo, bus)
                if res is None: continue
                costs = res.get("train_costs", [])
                if costs: _curve(ax, costs, algo)
            cl_label = (f"d = {COST_LIMIT:.0f}" if col == 0 else "_nolegend_")
            ax.axhline(COST_LIMIT, color="#c0392b", linewidth=1.4,
                       linestyle=(0, (4, 2)), alpha=0.85, label=cl_label)
            ax.set_title(f"IEEE-{bus}", fontweight="bold"); ax.set_xlabel("Episode")
            if col == 0: ax.set_ylabel("Episode Cost")
            ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=4))
            ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
        fig.suptitle(f"Cost — {label}  (shading = ±1σ,  dashed = safety limit)",
                     fontsize=11, fontweight="bold", y=1.02)
        _unified_legend(fig, axes2.flat)
        _save_flat(fig, f"cost_{tag}", FLAT)

        # ── safety (|Δf|, |ΔV|) ──
        fig, axes3 = plt.subplots(2, ncols, figsize=(3.4 * ncols, 6.2))
        fig.subplots_adjust(hspace=0.48, wspace=0.30, bottom=0.16)
        for col, bus in enumerate(IEEE_CASES):
            ax_f, ax_v = axes3[0, col], axes3[1, col]
            for algo in ALL_ALGORITHMS:
                res = _load(attack, algo, bus)
                if res is None: continue
                freq = res.get("frequency_deviations", [])
                volt = res.get("voltage_deviations", [])
                if freq: _curve(ax_f, freq, algo)
                if volt: _curve(ax_v, volt, algo)
            ax_f.set_title(f"IEEE-{bus}", fontweight="bold"); ax_v.set_xlabel("Episode")
            if col == 0:
                ax_f.set_ylabel("|Δf|  (Hz)"); ax_v.set_ylabel("Max |ΔV|  (p.u.)")
            for ax in (ax_f, ax_v):
                ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=4))
                ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
        fig.suptitle(f"Safety Metrics — {label}  (shading = ±1σ)",
                     fontsize=12, fontweight="bold", y=1.01)
        _unified_legend(fig, axes3.flat)
        _save_flat(fig, f"safety_{tag}", FLAT)

        # ── individual per-environment (reward+cost side-by-side) ──
        for bus in IEEE_CASES:
            fig2, (ax_r2, ax_c2) = plt.subplots(1, 2, figsize=(8.0, 3.6))
            fig2.subplots_adjust(wspace=0.32, bottom=0.20)
            any_data = False
            for algo in ALL_ALGORITHMS:
                res = _load(attack, algo, bus)
                if res is None: continue
                any_data = True
                _curve(ax_r2, res["train_rewards"], algo)
                costs = res.get("train_costs", [])
                if costs: _curve(ax_c2, costs, algo)
            if not any_data:
                plt.close(fig2); continue
            ax_c2.axhline(COST_LIMIT, color="#c0392b", linewidth=1.4,
                          linestyle=(0, (4, 2)), alpha=0.85,
                          label=f"d = {COST_LIMIT:.0f}")
            for ax, ylabel in ((ax_r2, "Episode Reward"), (ax_c2, "Episode Cost")):
                ax.set_xlabel("Episode"); ax.set_ylabel(ylabel)
                ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=5))
                ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
            fig2.suptitle(f"{label} — IEEE-{bus}  (shading = ±1σ)",
                          fontsize=11, fontweight="bold", y=1.02)
            _unified_legend(fig2, [ax_r2, ax_c2])
            _save_flat(fig2, f"env_{tag}_IEEE{bus}", FLAT)

    # ── summary bar charts ──
    print("\n  [Summary figures]")
    for metric, fname_tag in [("avg_reward", "summary_eval_reward"),
                               ("avg_cost",   "summary_eval_cost")]:
        n_attacks = len(ALL_ATTACK_SCENARIOS)
        n_algo    = len(ALL_ALGORITHMS)
        width     = 0.11
        x         = np.arange(n_attacks)
        fig, ax = plt.subplots(figsize=(14, 4.8))
        for i, algo in enumerate(ALL_ALGORITHMS):
            color = STYLE.get(algo, ("#555", "-", 1.5, ".", 2, 0.10))[0]
            vals, stds = [], []
            for att in ALL_ATTACK_SCENARIOS:
                bus_vals, bus_stds = [], []
                for bus in IEEE_CASES:
                    res = _load(att, algo, bus)
                    if res:
                        ev = res.get("eval_results", {})
                        bus_vals.append(ev.get(metric, 0.0))
                        std_key = "std_reward" if "reward" in metric else "std_cost"
                        bus_stds.append(ev.get(std_key, 0.0))
                vals.append(float(np.mean(bus_vals)) if bus_vals else 0.0)
                stds.append(float(np.mean(bus_stds)) if bus_stds else 0.0)
            offset  = (i - n_algo / 2 + 0.5) * width
            lw_edge = 2.0 if algo == PROPOSED_NAME else 0.5
            bars = ax.bar(x + offset, vals, width, yerr=stds, capsize=2.5,
                          color=color, label=algo, edgecolor="black",
                          linewidth=lw_edge,
                          error_kw=dict(elinewidth=0.9, ecolor="black", capthick=0.9))
            if algo == PROPOSED_NAME:
                for b in bars: b.set_hatch("///")
        is_cost = "cost" in metric
        ax.set_ylabel("Avg Eval Cost  (mean over buses)" if is_cost
                      else "Avg Eval Reward  (mean over buses)")
        ax.set_xlabel("Attack Scenario")
        ax.set_title("Evaluation Cost per Attack Scenario" if is_cost
                     else "Evaluation Reward per Attack Scenario",
                     fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([ATTACK_LABELS.get(a, a) for a in ALL_ATTACK_SCENARIOS],
                           rotation=28, ha="right", fontsize=8)
        if is_cost:
            ax.axhline(COST_LIMIT, color="#c0392b", linewidth=1.6,
                       linestyle=(0, (4, 2)), alpha=0.9,
                       label=f"Cost limit  d = {COST_LIMIT:.0f}")
        else:
            ax.axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.5)
        leg = ax.legend(loc="lower left" if not is_cost else "upper left",
                        ncol=2, frameon=True)
        for t in leg.get_texts():
            if t.get_text() == PROPOSED_NAME: t.set_fontweight("bold")
        plt.tight_layout()
        _save_flat(fig, fname_tag, FLAT)

    total = len(list(os.scandir(FLAT)))
    print(f"\n  ✓ {total} PNG files saved to:\n  {FLAT}")


if __name__ == "__main__":
    generate_all_attack_plots()
