"""
Neural Network Architectures.

Paper specification (Sec. 5):
  "5 ReLU layers with 47 neurons each, followed by a softmax output
   layer with 21 neurons."

Shared modules for all algorithms.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from config.config import NN_HIDDEN_LAYERS, NN_HIDDEN_DIM, NN_OUTPUT_DIM, DEVICE


def _sanitize_input(x):
    """Clamp and replace NaN/Inf in tensor inputs to prevent gradient explosion."""
    x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)
    x = torch.clamp(x, -100.0, 100.0)
    return x


class PolicyNetwork(nn.Module):
    """
    DRL agent policy network as described in paper.
    5 ReLU hidden layers × 47 neurons → softmax output (21 actions).
    """

    def __init__(self, obs_dim, n_actions=NN_OUTPUT_DIM, hidden_dim=NN_HIDDEN_DIM,
                 n_hidden=NN_HIDDEN_LAYERS):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for _ in range(n_hidden):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, n_actions))
        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        # Sanitize input: replace NaN/Inf before passing through network
        x = _sanitize_input(x)
        logits = self.network(x)
        return logits

    def get_action_probs(self, x):
        logits = self.forward(x)
        # NaN-safe softmax: clamp logits to prevent overflow
        logits = torch.clamp(logits, -20.0, 20.0)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
        probs = F.softmax(logits, dim=-1)
        # Ensure valid probability distribution (no zeros or NaN)
        probs = probs + 1e-8
        probs = probs / probs.sum(dim=-1, keepdim=True)
        return probs

    def get_action(self, x, deterministic=False):
        probs = self.get_action_probs(x)
        if deterministic:
            action = torch.argmax(probs, dim=-1)
        else:
            dist = torch.distributions.Categorical(probs, validate_args=False)
            action = dist.sample()
        return action

    def get_log_prob(self, x, action):
        probs = self.get_action_probs(x)
        dist = torch.distributions.Categorical(probs, validate_args=False)
        return dist.log_prob(action)

    def get_entropy(self, x):
        probs = self.get_action_probs(x)
        dist = torch.distributions.Categorical(probs, validate_args=False)
        return dist.entropy()


class ValueNetwork(nn.Module):
    """Value function V(s) for policy gradient methods."""

    def __init__(self, obs_dim, hidden_dim=NN_HIDDEN_DIM, n_hidden=NN_HIDDEN_LAYERS):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for _ in range(n_hidden):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = _sanitize_input(x)
        return self.network(x).squeeze(-1)


class CostValueNetwork(nn.Module):
    """Cost value function V_c(s) for constrained RL."""

    def __init__(self, obs_dim, hidden_dim=NN_HIDDEN_DIM, n_hidden=NN_HIDDEN_LAYERS):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for _ in range(n_hidden):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = _sanitize_input(x)
        return self.network(x).squeeze(-1)


class QNetwork(nn.Module):
    """Q-function Q(s,a) for value-based / actor-critic methods."""

    def __init__(self, obs_dim, n_actions=NN_OUTPUT_DIM, hidden_dim=NN_HIDDEN_DIM,
                 n_hidden=NN_HIDDEN_LAYERS):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for _ in range(n_hidden):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, n_actions))
        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = _sanitize_input(x)
        return self.network(x)


class CostQNetwork(nn.Module):
    """Cost Q-function Q_c(s,a) for constrained RL methods."""

    def __init__(self, obs_dim, n_actions=NN_OUTPUT_DIM, hidden_dim=NN_HIDDEN_DIM,
                 n_hidden=NN_HIDDEN_LAYERS):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for _ in range(n_hidden):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, n_actions))
        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = _sanitize_input(x)
        return self.network(x)
