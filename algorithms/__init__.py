"""
Algorithm Registry — 1 Proposed + 5 Safe RL Baselines.

Proposed : SafeRL-CVG (Algorithm 2 from paper)
Baselines: PPO-Lagrangian, CPO, RCPO, TRPO-Lagrangian, FOCOPS
"""

from .safe_rl_cvg import SafeRLCVGAgent
from .ppo_lagrangian import PPOLagrangianAgent
from .cpo import CPOAgent
from .rcpo import RCPOAgent
from .trpo_lagrangian import TRPOLagrangianAgent
from .focops import FOCOPSAgent

ALGORITHM_REGISTRY = {
    "SafeRL-CVG": SafeRLCVGAgent,
    "PPO-Lagrangian": PPOLagrangianAgent,
    "CPO": CPOAgent,
    "RCPO": RCPOAgent,
    "TRPO-Lagrangian": TRPOLagrangianAgent,
    "FOCOPS": FOCOPSAgent,
}


def get_agent(name: str, obs_dim: int, n_actions: int, **kwargs):
    """Instantiate an agent by name."""
    if name not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unknown algorithm: {name}. Available: {list(ALGORITHM_REGISTRY.keys())}")
    return ALGORITHM_REGISTRY[name](obs_dim, n_actions, **kwargs)
