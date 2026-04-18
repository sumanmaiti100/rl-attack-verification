"""
PPO — Proximal Policy Optimization [36].
The base learning algorithm used in the paper.
Discrete action space with categorical policy.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .networks import PolicyNetwork, ValueNetwork
from config.config import DEVICE, TRAINING_CONFIG


class PPOAgent:
    """PPO agent for discrete action space."""

    def __init__(self, obs_dim, n_actions, device=None, **kwargs):
        self.device = device or DEVICE
        self.obs_dim = obs_dim
        self.n_actions = n_actions

        self.policy = PolicyNetwork(obs_dim, n_actions).to(self.device)
        self.value = ValueNetwork(obs_dim).to(self.device)

        lr = kwargs.get("lr", TRAINING_CONFIG["lr_actor"])
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=lr)

        self.gamma = kwargs.get("gamma", TRAINING_CONFIG["gamma"])
        self.gae_lambda = kwargs.get("gae_lambda", TRAINING_CONFIG["gae_lambda"])
        self.clip_ratio = kwargs.get("clip_ratio", TRAINING_CONFIG["clip_ratio"])
        self.n_epochs = kwargs.get("n_epochs", TRAINING_CONFIG["n_epochs"])
        self.entropy_coef = kwargs.get("entropy_coef", TRAINING_CONFIG["entropy_coef"])
        self.value_coef = kwargs.get("value_coef", TRAINING_CONFIG["value_coef"])
        self.max_grad_norm = kwargs.get("max_grad_norm", TRAINING_CONFIG["max_grad_norm"])

        # Rollout buffer
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.costs = []

    def select_action(self, state, deterministic=False):
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = self.policy.get_action_probs(state_t)
            value = self.value(state_t)

        if deterministic:
            action = torch.argmax(probs, dim=-1)
        else:
            dist = torch.distributions.Categorical(probs, validate_args=False)
            action = dist.sample()

        log_prob = torch.log(probs[0, action.item()] + 1e-8)

        self.states.append(state)
        self.actions.append(action.item())
        self.log_probs.append(log_prob.item())
        self.values.append(value.item())

        return action.item()

    def store_transition(self, reward, done, cost=0.0):
        self.rewards.append(reward)
        self.dones.append(done)
        self.costs.append(cost)

    def update(self):
        if len(self.states) < 2:
            self._clear_buffer()
            return {}

        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.LongTensor(self.actions).to(self.device)
        old_log_probs = torch.FloatTensor(self.log_probs).to(self.device)
        rewards = np.array(self.rewards, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)
        values = np.array(self.values, dtype=np.float32)

        # GAE
        advantages = np.zeros_like(rewards)
        returns = np.zeros_like(rewards)
        gae = 0.0
        with torch.no_grad():
            last_val = self.value(states[-1:]).item()

        for t in reversed(range(len(rewards))):
            next_val = last_val if t == len(rewards) - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]

        advantages_t = torch.FloatTensor(advantages).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        total_policy_loss = 0.0
        total_value_loss = 0.0

        for _ in range(self.n_epochs):
            probs = self.policy.get_action_probs(states)
            dist = torch.distributions.Categorical(probs, validate_args=False)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages_t
            surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages_t
            policy_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

            new_values = self.value(states)
            value_loss = self.value_coef * F.mse_loss(new_values, returns_t)

            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy_optimizer.step()

            self.value_optimizer.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(self.value.parameters(), self.max_grad_norm)
            self.value_optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()

        self._clear_buffer()

        return {
            "policy_loss": total_policy_loss / self.n_epochs,
            "value_loss": total_value_loss / self.n_epochs,
        }

    def _clear_buffer(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.costs = []

    def save(self, path):
        torch.save({
            "policy": self.policy.state_dict(),
            "value": self.value.state_dict(),
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(ckpt["policy"])
        self.value.load_state_dict(ckpt["value"])
