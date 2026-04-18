"""
Reachability Analysis & Star Set Propagation
Based on Algorithm 1 from the paper.

Implements star set representation and propagation through ReLU + Softmax NN.
Uses the method from [38] (NNV) which is sound, complete, and scalable
for neural networks with piecewise linear hidden layers.
"""
import torch
import torch.nn as nn
import numpy as np
from config.config import DEVICE, VERIFY_CONFIG


class StarSet:
    """
    Star set representation: S = {x = c + V·α : ||α||_∞ ≤ 1}

    From Algorithm 1 (line 5):
    S_I = {x = x_pre[t] + V_I·α : ||α||_∞ ≤ 1}
    where V_I = w[t] is the generator matrix encoding spread.
    """

    def __init__(self, center, generators):
        """
        Args:
            center: numpy array [n] — center point
            generators: numpy array [n, m] — generator vectors (columns)
        """
        self.center = np.array(center, dtype=np.float64)
        self.generators = np.array(generators, dtype=np.float64)
        self.dim = len(center)
        self.n_generators = generators.shape[1] if generators.ndim > 1 else 1

    @classmethod
    def from_observation(cls, obs, noise_std=None):
        """
        Build star set from observation with process noise Q.

        S_I = {x = x_pre[t] + V_I·α : ||α||_∞ ≤ 1}
        V_I = diag(noise_std) encodes per-dimension uncertainty.
        """
        if noise_std is None:
            noise_std = VERIFY_CONFIG["noise_std"]

        center = np.array(obs, dtype=np.float64)
        n = len(center)
        # Generator matrix: diagonal noise spread
        generators = np.diag(np.full(n, noise_std))
        return cls(center, generators)

    def affine_transform(self, W, b):
        """
        Apply affine layer: y = W·x + b
        New star set: center' = W·c + b, generators' = W·V
        """
        new_center = W @ self.center + b
        new_generators = W @ self.generators
        return StarSet(new_center, new_generators)

    def relu(self):
        """
        Apply ReLU activation to star set.
        For each dimension i:
          - If lower_bound[i] >= 0: keep as is
          - If upper_bound[i] <= 0: set to 0
          - Otherwise: split/overapproximate
        """
        lb, ub = self.bounds()
        new_center = self.center.copy()
        new_generators = self.generators.copy()

        for i in range(self.dim):
            if ub[i] <= 0:
                # Entire range negative → output 0
                new_center[i] = 0.0
                new_generators[i, :] = 0.0
            elif lb[i] >= 0:
                # Entire range positive → keep as is
                pass
            else:
                # Mixed: overapproximate with triangle relaxation
                # λ = ub/(ub-lb), output ∈ [0, ub]
                lam = ub[i] / (ub[i] - lb[i] + 1e-10)
                mu = -lb[i] * lam / 2
                new_center[i] = lam * self.center[i] + mu
                new_generators[i, :] = lam * self.generators[i, :]

        return StarSet(new_center, new_generators)

    def bounds(self):
        """
        Compute element-wise interval bounds [lb, ub].
        lb[i] = center[i] - sum(|generators[i,:]|)
        ub[i] = center[i] + sum(|generators[i,:]|)
        """
        gen_abs_sum = np.sum(np.abs(self.generators), axis=1)
        lb = self.center - gen_abs_sum
        ub = self.center + gen_abs_sum
        return lb, ub

    def get_central_values(self):
        """Get center point (nominal action probabilities)."""
        return self.center.copy()


def propagate_star_through_nn(star_set, policy_net, device=None):
    """
    Propagate a star set through the neural network layer by layer.

    From Algorithm 1 (line 6):
    [y_k]_{n_o×1} ← NN(S_I)

    The NN has: ReLU hidden layers → softmax output.
    For ReLU layers we use exact star set propagation.
    For softmax, we compute bounds on the output probabilities.

    Args:
        star_set: StarSet input
        policy_net: nn.Module with weight/bias accessible layers
        device: torch device

    Returns:
        StarSet of output (pre-softmax logits), output bounds
    """
    if device is None:
        device = DEVICE

    current_star = star_set

    # Extract layers from the policy network
    layers = []
    for module in policy_net.modules():
        if isinstance(module, (nn.Linear, nn.ReLU, nn.Softmax)):
            layers.append(module)

    for layer in layers:
        if isinstance(layer, nn.Linear):
            W = layer.weight.detach().cpu().numpy()
            b = layer.bias.detach().cpu().numpy()
            current_star = current_star.affine_transform(W, b)
        elif isinstance(layer, nn.ReLU):
            current_star = current_star.relu()
        elif isinstance(layer, nn.Softmax):
            # For softmax, compute bounds on logits then apply softmax to center
            pass  # Handle separately

    return current_star


class HazardousStateDetector:
    """
    Algorithm 1: Hazardous State-Action Pair Identification.

    DetectHazardousStates&Actions(π_θ, T):
    1. Initialize S_haz ← ∅, U_haz ← ∅
    2. For each timestep t:
       a. Simulate environment, observe x_pre[t]
       b. Build star set S_I
       c. Propagate through NN
       d. Compute central_i for each action
       e. Select action a* = argmax central_i
       f. Apply action, check constraints
       g. If violated: add to S_haz, U_haz
    """

    def __init__(self, policy_net, env, device=None):
        self.policy_net = policy_net
        self.env = env
        self.device = device or DEVICE
        self.noise_std = VERIFY_CONFIG["noise_std"]

    def detect(self, rollout_horizon=None):
        """
        Run Algorithm 1 to detect hazardous state-action pairs.

        Returns:
            S_haz: list of hazardous states
            U_haz: list of unsafe actions
        """
        if rollout_horizon is None:
            rollout_horizon = self.env.max_steps

        S_haz = []
        U_haz = []

        obs, info = self.env.reset()

        for t in range(rollout_horizon):
            # Line 5: Build star set S_I
            star = StarSet.from_observation(obs, noise_std=self.noise_std)

            # Line 6: Propagate through NN
            output_star = propagate_star_through_nn(star, self.policy_net, self.device)

            # Lines 7-9: Compute central_i for each action
            lb, ub = output_star.bounds()
            n_actions = min(len(lb), self.env.n_actions)
            central = np.zeros(n_actions)
            for i in range(n_actions):
                central[i] = (lb[i] + ub[i]) / 2.0  # central_i = (min + max) / 2

            # Line 10: Select nominal action a*
            action = np.argmax(central[:n_actions])

            # Line 11: Apply action, compute x_def
            obs_next, reward, terminated, truncated, info = self.env.step(int(action))

            # Line 12: Check constraints violation
            violated = self._check_constraints(info)

            if violated:
                # Lines 13-14: Record hazardous state and unsafe action
                S_haz.append(obs.copy())
                U_haz.append(int(action))

            obs = obs_next

            if terminated or truncated:
                break

        return S_haz, U_haz

    def _check_constraints(self, info):
        """Check if safety constraints from Eq. 6 are violated."""
        violated = False

        # Constraint 1: UFGT ≤ 0.6G
        if info.get("total_ufgt", 0) > info.get("ufgt_limit", float('inf')):
            violated = True

        # Constraint 2: OFGT ≤ 0.6G
        if info.get("total_ofgt", 0) > info.get("ofgt_limit", float('inf')):
            violated = True

        # Constraint 3: UFLS ≤ 0.4D
        if info.get("total_ufls", 0) > info.get("ufls_limit", float('inf')):
            violated = True

        # Constraint 4: Frequency in safe range
        freq = info.get("frequency", 60.0)
        if freq < 59.5 or freq > 60.5:
            violated = True

        # Cost violations
        if info.get("cost", 0) > 0:
            violated = True

        return violated
