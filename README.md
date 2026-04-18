<p align="center">
  <img src="assets/defender_agent_logo.png" alt="Defender Agent — Learner-Verifier Architecture" width="320"/>
</p>

<h1 align="center">🛡️ Mitigating Cyber-Physical Attacks in Smart Grids</h1>
<h3 align="center">A Learner-Verifier Architecture for DRL-based Grid Defence</h3>

<p align="center">
  <a href="#-quick-start"><img src="https://img.shields.io/badge/python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>
  <a href="#-quick-start"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="#-quick-start"><img src="https://img.shields.io/badge/Gymnasium-0.28%2B-0081A5?style=for-the-badge" alt="Gymnasium"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License"></a>
  <a href="#-conference"><img src="https://img.shields.io/badge/ESORICS-2026-purple?style=for-the-badge" alt="ESORICS 2026"></a>
</p>

<p align="center">
  <em>Supplementary code & data for our paper accepted at <strong>ESORICS 2026</strong>.</em>
</p>

---

## 📋 Overview

This repository contains the complete reproducible artifact for our work on defending smart power grids against cyber-physical attacks using a **Learner-Verifier** architecture. The key technical contributions include:

- **SafeRL-CVG** — a novel *Counterexample-Verified Guided* Safe Reinforcement Learning algorithm that couples a DRL defender agent with a formal verifier based on **star set reachability analysis**;
- **Reachability analysis extended** for neural networks with **system noise** (process noise covariance *Q*) and **softmax output layers**, enabling sound over-approximation of action probabilities;
- Empirical evaluation across **5 IEEE bus systems** (14, 39, 57, 118, 300) and **8 distinct cyber-physical attack models**, compared against 5 state-of-the-art safe RL baselines.

---

## 📁 Repository Structure

```
rl_attack_verification/
│
├── main.py                        # 🚀 Main training runner (6 algos × 5 IEEE systems)
├── main_attacks.py                # 🚀 Per-attack training runner (8 attacks × 6 algos × 5 buses)
├── requirements.txt               # Python dependencies
│
├── config/
│   └── config.py                  # All hyperparameters from Table 4 of the paper
│
├── algorithms/                    # 🧠 RL AGENT IMPLEMENTATIONS
│   ├── safe_rl_cvg.py             # ✨ PROPOSED: SafeRL-CVG (Algorithm 2)
│   ├── ppo_lagrangian.py          #    Baseline: PPO-Lagrangian
│   ├── cpo.py                     #    Baseline: Constrained Policy Optimization
│   ├── rcpo.py                    #    Baseline: Reward-Constrained Policy Optimization
│   ├── trpo_lagrangian.py         #    Baseline: TRPO-Lagrangian
│   ├── focops.py                  #    Baseline: First-Order Constrained Optimization
│   ├── networks.py                #    Shared: 5 ReLU × 47 + Softmax(21) architecture
│   └── replay_buffer.py           #    Shared: Experience replay buffer
│
├── verification/                  # 🔍 REACHABILITY ANALYSIS (ARTIFACT 1)
│   ├── reachability.py            # ★ Star set propagation through ReLU + Softmax NN
│   │                              #   - Extended for system noise (Q covariance)
│   │                              #   - Algorithm 1: Hazardous State-Action Detection
│   └── counterexample.py          # ★ Counterexample buffer with safety-centric priority
│                                  #   - H_buffer: hazardous transitions (Alg 2, L13-18)
│                                  #   - B_new: normal transitions (Alg 2, L7-12)
│                                  #   - Buffer mixing with ε coefficient (Alg 2, L20-21)
│
├── environments/                  # ⚡ POWER GRID ENVIRONMENTS
│   ├── power_grid_env.py          # Gymnasium env with discrete protection actions
│   └── ieee_systems.py            # IEEE 14/39/57/118/300 bus system loader
│
├── attacks/                       # 💀 ATTACK MODELS (ARTIFACT 3)
│   ├── attack_library.py          # All 8 attack types from Table 3 & Table 5:
│   │                              #   1. FDIA  — False Data Injection [34,35]
│   │                              #   2. CVC   — Coordinated Voltage Control [30,40]
│   │                              #   3. Replay — Replay attack [15]
│   │                              #   4. Scaling — Measurement scaling [27]
│   │                              #   5. MaD IoT — High-wattage IoT load manip. [33]
│   │                              #   6. MaD IoT 2.0 — Targeted via modal analysis [31]
│   │                              #   7. CBT   — Circuit Breaker Tampering [32]
│   │                              #   8. GAN-Grid — GAN-based adversarial perturbation
│   └── gan_attack.py              # GAN generator + discriminator for stealthy attacks
│
├── training/                      # 🏋️ TRAINING PIPELINE
│   └── trainer.py                 # Unified train → verify → evaluate pipeline
│
├── results/                       # 📊 TRAINING DATA & SAVED AGENTS (ARTIFACT 2)
│   ├── all_results.json           # Combined results for all 30 runs
│   ├── comparison_table.md        # Table 6 from paper (algorithm comparison)
│   ├── training_log.txt           # Full training log
│   │
│   ├── SafeRL-CVG_IEEE{14,39,57,118,300}/
│   │   ├── model.pt               # 💾 Trained agent checkpoint
│   │   └── results.json           # Reward/cost/violation curves + eval metrics
│   │
│   ├── {PPO-Lagrangian,CPO,RCPO,TRPO-Lagrangian,FOCOPS}_IEEE{14,...,300}/
│   │   ├── model.pt               # 💾 Trained baseline checkpoint
│   │   └── results.json           # Per-run metrics
│   │
│   └── per_attack/                # Per-attack evaluation (8 attacks × 6 algos × 5 buses)
│       ├── {FDIA,CVC,Replay,...}/
│       │   └── {algo}_IEEE{bus}/
│       │       └── results.json
│       └── all_results.json       # Combined per-attack results
│
├── utils/                         # 📈 Plotting utilities
│   ├── plotting.py                # Reward/cost/frequency/voltage plots
│   ├── pub_plots.py               # Publication-quality figures
│   └── attack_plots.py            # Per-attack comparison plots
│
└── assets/
    └── defender_agent_logo.png    # Repository logo
```

---

## 🏗️ Artifact Components

### Artifact 1 — Reachability Analysis for DRL NN Verification

> **`verification/reachability.py`** and **`verification/counterexample.py`**

The core formal verification module implements **star set propagation** through the DRL policy network (5 ReLU hidden layers × 47 neurons + softmax output with 21 actions). Key extensions beyond standard NNV:

| Feature | Description |
|---------|-------------|
| **System Noise** | Star set generators encode per-dimension uncertainty: `V_I = diag(σ_noise)`, modelling process noise covariance *Q* |
| **Softmax Output** | Bounds on pre-softmax logits are propagated; central action values computed as `(lb + ub) / 2` |
| **ReLU Over-approximation** | Triangle relaxation for mixed-sign neurons: `λ = ub/(ub − lb)` |
| **Hazardous Detection** | Algorithm 1 rolls out the policy, propagates star sets, and flags states violating safety constraints (Eq. 6) |
| **Counterexample Buffers** | Priority-based sampling with safety-centric priorities `p = inf‖x − s‖₂` for hazardous states |

### Artifact 2 — Training Data, Logs & Saved Agents

All **30 trained agents** (6 algorithms × 5 IEEE systems) are saved as `.pt` checkpoints under `results/`. Each includes:
- Policy, value, cost-value, and Q-network state dicts
- Training reward/cost/violation curves across 100 episodes
- Evaluation metrics (average reward, cost, safety violation rate, Δf, ΔV)

Additionally, **240 per-attack runs** (8 attacks × 6 algos × 5 buses) are stored under `results/per_attack/`.

**IEEE Bus Systems:**

| System | Buses | Generators | Loads | Lines+Trafos | Obs Dim |
|--------|-------|-----------|-------|-------------|---------|
| IEEE-14 | 14 | 6 | 11 | 25 | 34 |
| IEEE-39 | 39 | 11 | 19 | 46 | 60 |
| IEEE-57 | 57 | 8 | 42 | 83 | 94 |
| IEEE-118 | 118 | 55 | 99 | 186 | 244 |
| IEEE-300 | 300 | 70 | 231 | 411 | 484 |

### Artifact 3 — Attack Models

All **8 cyber-physical attack types** from Table 3 of the paper are implemented in `attacks/attack_library.py`:

| # | Attack | Reference | Key Parameters |
|---|--------|-----------|----------------|
| 1 | **FDIA** | [34,35] | `a_u[k] = [0.02·P_ref₂, −0.015·P_ref₃]` |
| 2 | **CVC** | [30,40] | `a_u[k] = [0.05·v_f₁, 0.03·v_f₆]` |
| 3 | **Replay** | [15] | `τ = 120s`, target gen at bus 2 |
| 4 | **Scaling** | [27] | `M_a = diag(0.95, 1.10, 0.98)` |
| 5 | **MaD IoT** | [33] | Oscillating load toggling at buses 18 & 21 |
| 6 | **MaD IoT 2.0** | [31] | Targeted via modal analysis, bus 26 |
| 7 | **CBT** | [32] | Breaker tampering at bus 7 |
| 8 | **GAN-Grid** | — | GAN-generated stealthy load perturbations |

All attacks follow the general model from Eq. 4:  
`x_a[k+1] = A·x_a[k] + B·(M_a·u[k] + N_a·u[k−τ] + a_u[k])`

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/<username>/rl-attack-verification.git
cd rl-attack-verification

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run Training

```bash
# Full training: 6 algorithms × 5 IEEE systems (≈6 hours)
python main.py

# Quick test mode (10 episodes, 100 steps)
python main.py --quick

# Single algorithm + single bus system
python main.py --algo SafeRL-CVG --bus 14

# Per-attack training: 8 attacks × 6 algos × 5 buses (≈18 hours)
python main_attacks.py

# Train against a single attack type
python main_attacks.py --attack FDIA --algo SafeRL-CVG --bus 39
```

### Generate Plots from Saved Results

```bash
# Generate all comparison plots from existing results
python main.py --plot-only

# Print comparison table (Table 6)
python main.py --table-only

# Per-attack plots
python main_attacks.py --plot-only
```

### Key Hyperparameters (Table 4)

| Parameter | Value | Description |
|-----------|-------|-------------|
| Hidden layers | 5 | ReLU layers |
| Hidden dim | 47 | Neurons per layer |
| Output dim | 21 | Softmax actions |
| Learning rate η | 3 × 10⁻⁴ | Adam optimizer |
| Batch size \|M_e\| | 128 | Mini-batch |
| Discount γ | 0.99 | Reward discount |
| GAE λ | 0.95 | Advantage estimation |
| PPO clip ε | 0.2 | Clipping ratio |
| Buffer mixing ε | 0.3 | H_buffer fraction |
| \|B_new\| | 5 × 10⁴ | Normal buffer size |
| \|H_buffer\| | 2 × 10⁴ | Hazard buffer size |
| Noise σ | 0.01 | Star set process noise |

---

## 🧪 Reproducing Results

### Available Pre-trained Models

All 30 trained agents are included in `results/<algo>_IEEE<bus>/model.pt`. To load and evaluate:

```python
import torch
from algorithms.networks import PolicyNetwork

# Load SafeRL-CVG checkpoint for IEEE-14
ckpt = torch.load("results/SafeRL-CVG_IEEE14/model.pt", map_location="cpu")
policy = PolicyNetwork(obs_dim=34, n_actions=21)
policy.load_state_dict(ckpt["policy"])
policy.eval()

# Get action probabilities for an observation
obs = torch.randn(1, 34)
probs = policy.get_action_probs(obs)
action = torch.argmax(probs, dim=-1)
print(f"Selected action: {action.item()}, Probabilities: {probs}")
```

### Running the Verifier (Algorithm 1)

```python
from verification.reachability import StarSet, propagate_star_through_nn

# Create star set with system noise
obs = ...  # numpy array of grid observation
star = StarSet.from_observation(obs, noise_std=0.01)

# Propagate through trained policy network
output_star = propagate_star_through_nn(star, policy)
lb, ub = output_star.bounds()
central = output_star.get_central_values()[:21]
action = central.argmax()
```

---

## 🧮 Algorithms Compared

| Algorithm | Type | Key Feature |
|-----------|------|-------------|
| **SafeRL-CVG** (ours) | Verifier-guided | Star set verification + counterexample retraining |
| PPO-Lagrangian | Lagrangian | Dual gradient on cost constraint |
| CPO | Trust region | Constrained surrogate optimization |
| RCPO | Reward shaping | Reward penalty for constraint violation |
| TRPO-Lagrangian | Trust region + Lagrangian | KL-constrained + dual gradient |
| FOCOPS | First-order | First-order approximation of CPO |

---

## 📜 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{smartgrid_learner_verifier_2026,
  title     = {Mitigating Cyber-Physical Attacks in Smart Grids:
               A Learner Verifier Architecture},
  booktitle = {European Symposium on Research in Computer Security (ESORICS)},
  year      = {2026},
  note      = {Code and data available at \url{https://github.com/<username>/rl-attack-verification}}
}
```

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">
  <sub>Supplementary artifact for ESORICS 2026 • Built with PyTorch, Gymnasium & pandapower</sub>
</p>
