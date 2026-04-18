"""
RCPO — Reward Constrained Policy Optimization [37].
Safe RL baseline from paper Table 6.

Converts cost constraints into reward penalties via a learned
penalty coefficient, then optimizes the penalized objective.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .networks import PolicyNetwork, ValueNetwork, CostValueNetwork
from config.config import DEVICE, TRAINING_CONFIG


class RCPOAgent:
    """
    RCPO for discrete action space.
    Uses a learned penalty coefficient to convert cost constraints
    into the reward signal, then applies standard PPO on the
    penalized reward.
    """

    def __init__(self, obs_dim, n_actions, device=None, **kwargs):
        self.device = device or DEVICE
        self.obs_dim = obs_dim
        self.n_actions = n_actions

        self.policy = PolicyNetwork(obs_dim, n_actions).to(self.device)
        self.value = ValueNetwork(obs_dim).to(self.device)
        self.cost_value = CostValueNetwork(obs_dim).to(self.device)

        lr = kwargs.get("lr", TRAINING_CONFIG["lr_actor"])
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=lr)
        self.cost_value_optimizer = torch.optim.Adam(self.cost_value.parameters(), lr=lr)

        # RCPO: learned penalty coefficient (acts on penalized reward)
        self.log_penalty = torch.tensor(
            np.log(max(0.5, 1e-8)),
            requires_grad=True, device=self.device, dtype=torch.float32
        )
        self.penalty_optimizer = torch.optim.Adam(
            [self.log_penalty], lr=kwargs.get("penalty_lr", TRAINING_CONFIG["lagrangian_lr"])
        )
        self.cost_limit = kwargs.get("cost_limit", TRAINING_CONFIG["cost_limit"])

        self.gamma = kwargs.get("gamma", TRAINING_CONFIG["gamma"])
        self.gae_lambda = kwargs.get("gae_lambda", TRAINING_CONFIG["gae_lambda"])
        self.clip_ratio = kwargs.get("clip_ratio", TRAINING_CONFIG["clip_ratio"])
        self.n_epochs = kwargs.get("n_epochs", TRAINING_CONFIG["n_epochs"])
        self.entropy_coef = kwargs.get("entropy_coef", TRAINING_CONFIG["entropy_coef"])
        self.max_grad_norm = kwargs.get("max_grad_norm", TRAINING_CONFIG["max_grad_norm"])

        self.states = []
        self.actions = []
        self.rewards = []
        self.costs = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.cost_values = []

    @property
    def penalty(self):
        return self.log_penalty.exp()

    def select_action(self, state, deterministic=False):
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = self.policy.get_action_probs(state_t)
            value = self.value(state_t)
            cost_value = self.cost_value(state_t)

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
        self.cost_values.append(cost_value.item())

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
        costs = np.array(self.costs, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)
        values = np.array(self.values, dtype=np.float32)
        cost_vals = np.array(self.cost_values, dtype=np.float32)

        # RCPO: penalized reward = reward - penalty * cost
        penalty_val = self.penalty.item()
        penalized_rewards = rewards - penalty_val * costs

        # GAE on penalized reward
        advantages = self._compute_gae(penalized_rewards, values, dones)
        returns = advantages + values

        # Also compute cost returns for penalty coefficient update
        cost_advantages = self._compute_gae(costs, cost_vals, dones)
        cost_returns = cost_advantages + cost_vals

        advantages_t = torch.FloatTensor(advantages).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)
        cost_returns_t = torch.FloatTensor(cost_returns).to(self.device)
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        total_loss = 0.0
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
            value_loss = F.mse_loss(new_values, returns_t)

            new_cost_values = self.cost_value(states)
            cost_value_loss = F.mse_loss(new_cost_values, cost_returns_t)

            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy_optimizer.step()

            self.value_optimizer.zero_grad()
            value_loss.backward()
            self.value_optimizer.step()

            self.cost_value_optimizer.zero_grad()
            cost_value_loss.backward()
            self.cost_value_optimizer.step()

            total_loss += policy_loss.item()

        # Update penalty coefficient (dual update)
        mean_cost = np.mean(costs)
        penalty_loss = -self.log_penalty * (mean_cost - self.cost_limit)
        self.penalty_optimizer.zero_grad()
        penalty_loss.backward()
        self.penalty_optimizer.step()

        self._clear_buffer()
        return {
            "policy_loss": total_loss / self.n_epochs,
            "penalty": self.penalty.item(),
            "mean_cost": mean_cost,
        }

    def _compute_gae(self, rewards, values, dones):
        advantages = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_val = values[t + 1] if t + 1 < len(values) else 0.0
            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
        return advantages

    def _clear_buffer(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.costs = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.cost_values = []

    def save(self, path):
        torch.save({
            "policy": self.policy.state_dict(),
            "value": self.value.state_dict(),
            "cost_value": self.cost_value.state_dict(),
            "penalty": self.log_penalty,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(ckpt["policy"])
        self.value.load_state_dict(ckpt["value"])
        self.cost_value.load_state_dict(ckpt["cost_value"])
