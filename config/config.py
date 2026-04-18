"""
Configuration for RL Attack + Verification Framework
Based on: "Mitigating Cyber-Physical Attacks in Smart Grids: A Learner Verifier Architecture"

Exact hyperparameters from Table 4 and paper specifications.
IEEE 14, 39, 57, 118, 300 bus systems.
"""
import os
import torch

# ─── Device ───
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Paths ───
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── IEEE Cases ───
IEEE_CASES = [14, 39, 57, 118, 300]

# ─── Safety Bounds (from paper Sec. 2 & Eq. 6) ───
VOLTAGE_MIN = 0.94       # p.u.
VOLTAGE_MAX = 1.06       # p.u.
FREQUENCY_NOMINAL = 60.0 # Hz
FREQUENCY_MIN = 59.5     # Hz  (safety limit)
FREQUENCY_MAX = 60.5     # Hz  (safety limit)
LINE_LOADING_MAX = 100.0 # percent

# Constraints from Eq. 6: UFGT ≤ 0.6G, OFGT ≤ 0.6G, UFLS ≤ 0.4D
UFGT_LIMIT_FRACTION = 0.6
OFGT_LIMIT_FRACTION = 0.6
UFLS_LIMIT_FRACTION = 0.4

# ─── Neural Network Architecture (from paper Sec. 5) ───
# "5 ReLU layers with 47 neurons each, softmax output layer with 21 neurons"
NN_HIDDEN_LAYERS = 5
NN_HIDDEN_DIM = 47
NN_OUTPUT_DIM = 21

# ─── Reward Function Weights (from Table 4) ───
REWARD_ALPHA = 1.0   # weight for UFGT penalty
REWARD_BETA = 0.8    # weight for OFGT penalty
REWARD_GAMMA = 0.6   # weight for UFLS penalty
REWARD_DELTA = 1.2   # weight for terminal safety penalty

# ─── Training Hyperparameters (from Table 4 + adapted for 6-hour budget) ───
TRAINING_CONFIG = {
    "total_timesteps": 50_000,
    "episode_length": 200,
    "n_episodes": 100,
    "batch_size": 128,           # |M_e| = 128 from Table 4
    "lr_actor": 3e-4,            # η = 3×10⁻⁴ from Table 4
    "lr_critic": 3e-4,
    "lr_cost_critic": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_ratio": 0.2,
    "target_kl": 0.02,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "max_grad_norm": 0.5,
    "n_epochs": 10,
    "n_steps": 2048,
    "lagrangian_lr": 5e-3,
    "lagrangian_init": 0.1,
    "cost_limit": 25.0,
    "tau": 0.005,
    "alpha_sac": 0.2,
    "replay_buffer_size": 50_000,   # |B_new| = 5×10⁴
    "warmup_steps": 1000,
    "update_every": 50,
    "eval_episodes": 20,
    "deployment_rollouts": 300,
}

# ─── Verification & Retraining (Algorithm 2, Table 4) ───
VERIFY_CONFIG = {
    "retraining_epochs": 50,        # E (reduced for speed)
    "mini_batch_size": 128,         # |M_e| = 128
    "buffer_size": 50_000,          # |B_new| = 5x10^4
    "hazard_buffer_size": 20_000,   # |H_buffer| = 2x10^4
    "mixing_coefficient": 0.3,      # epsilon = 0.3
    "noise_std": 0.01,              # Q covariance for star set
    "max_verification_iters": 5,
}

# ─── Attack Config ───
ATTACK_CONFIG = {
    "attack_start_time": 0,
    "attack_duration_hours": 12,
    "sampling_time": 0.1,
    "generation_augment": 0.05,     # 5% increase during training
}

# ─── Plot Config ───
PLOT_CONFIG = {
    "figsize": (12, 8),
    "dpi": 150,
    "font_size": 12,
    "smooth_window": 50,
}

# ─── Algorithm Names ───
PROPOSED_NAME = "SafeRL-CVG"
BASELINE_NAMES = ["PPO-Lagrangian", "CPO", "RCPO", "TRPO-Lagrangian", "FOCOPS"]
ALL_ALGORITHMS = [PROPOSED_NAME] + BASELINE_NAMES

# ─── Per-Attack Scenario Training ───
# All 8 individual attack types from Table 3 + GAN-Grid
ALL_ATTACK_SCENARIOS = [
    "FDIA",          # False Data Injection [34,35]
    "CVC",           # Coordinated Voltage Control [30,40]
    "Replay",        # Replay attack [15]
    "Scaling",       # Measurement scaling [27]
    "MaD_IoT",       # MaD IoT load manipulation [33]
    "MaD_IoT_2.0",   # MaD IoT 2.0 targeted [31]
    "CBT",           # Circuit Breaker Tampering [32]
    "GAN_Grid",      # GAN-based adversarial load perturbation
]

# Budget: 100 eps × 50 steps × 240 runs ≈ 17-18 h total
ATTACK_RUN_CONFIG = {
    "n_episodes":           100,
    "max_steps":            50,   # 50 steps/ep  →  ~17-18 h for 240 runs
    "eval_episodes":        10,
    # SafeRL-CVG verification overrides (capped to keep budget)
    "verify_max_iters":     2,    # was 5
    "verify_retrain_epochs": 15,  # was 50
}
