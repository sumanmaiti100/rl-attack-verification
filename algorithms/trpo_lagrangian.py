"""
TRPO-Lagrangian — Trust Region Policy Optimization with Lagrangian cost constraint.
Safe RL baseline: TRPO + Lagrangian relaxation of cost constraints.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .networks import PolicyNetwork, ValueNetwork, CostValueNetwork
from config.config import DEVICE, TRAINING_CONFIG


class TRPOLagrangianAgent:
    """TRPO-Lagrangian for discrete action space with cost constraints."""

    def __init__(self, obs_dim, n_actions, device=None, **kwargs):
        self.device = device or DEVICE
        self.obs_dim = obs_dim
        self.n_actions = n_actions

        self.policy = PolicyNetwork(obs_dim, n_actions).to(self.device)
        self.value = ValueNetwork(obs_dim).to(self.device)
        self.cost_value = CostValueNetwork(obs_dim).to(self.device)

        lr = kwargs.get("lr", TRAINING_CONFIG["lr_actor"])
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=lr)
        self.cost_value_optimizer = torch.optim.Adam(self.cost_value.parameters(), lr=lr)

        # Lagrangian multiplier for cost constraint
        self.log_lagrangian = torch.tensor(
            np.log(max(TRAINING_CONFIG["lagrangian_init"], 1e-8)),
            requires_grad=True, device=self.device, dtype=torch.float32
        )
        self.lagrangian_optimizer = torch.optim.Adam(
            [self.log_lagrangian], lr=kwargs.get("lagrangian_lr", TRAINING_CONFIG["lagrangian_lr"])
        )
        self.cost_limit = kwargs.get("cost_limit", TRAINING_CONFIG["cost_limit"])

        self.gamma = kwargs.get("gamma", TRAINING_CONFIG["gamma"])
        self.gae_lambda = kwargs.get("gae_lambda", TRAINING_CONFIG["gae_lambda"])
        self.max_kl = kwargs.get("max_kl", TRAINING_CONFIG["target_kl"])
        self.damping = kwargs.get("damping", 0.1)
        self.n_conjugate_steps = kwargs.get("n_conjugate_steps", 10)
        self.backtrack_steps = kwargs.get("backtrack_steps", 10)
        self.backtrack_coeff = kwargs.get("backtrack_coeff", 0.8)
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
    def lagrangian(self):
        return self.log_lagrangian.exp()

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

        # GAE for rewards and costs
        advantages = self._compute_gae(rewards, values, dones)
        returns = advantages + values
        cost_advantages = self._compute_gae(costs, cost_vals, dones)
        cost_returns = cost_advantages + cost_vals

        advantages_t = torch.FloatTensor(advantages).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)
        cost_advantages_t = torch.FloatTensor(cost_advantages).to(self.device)
        cost_returns_t = torch.FloatTensor(cost_returns).to(self.device)
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # Compute Lagrangian-augmented surrogate
        probs = self.policy.get_action_probs(states)
        dist = torch.distributions.Categorical(probs, validate_args=False)
        new_log_probs = dist.log_prob(actions)
        ratio = torch.exp(new_log_probs - old_log_probs)

        # Lagrangian-augmented advantage: A_reward - λ * A_cost
        augmented_advantages = advantages_t - self.lagrangian.detach() * cost_advantages_t
        surrogate = (ratio * augmented_advantages).mean()

        # Policy gradient via TRPO natural gradient step
        policy_params = list(self.policy.parameters())
        grads = torch.autograd.grad(surrogate, policy_params, retain_graph=False)
        flat_grad = torch.cat([g.contiguous().view(-1) for g in grads]).detach()

        old_probs = probs.detach()
        states_cg = states.detach()

        def fvp(v):
            # Each call creates a fully independent computation graph.
            # v and return value are always detached to keep CG vectors off-graph.
            v = v.detach()
            probs_fresh = self.policy.get_action_probs(states_cg)
            kl_fresh = (
                old_probs * (torch.log(old_probs + 1e-8) - torch.log(probs_fresh + 1e-8))
            ).sum(dim=-1).mean()
            kl_grad = torch.autograd.grad(
                kl_fresh, policy_params, create_graph=True, allow_unused=True
            )
            kl_grad = [
                g if g is not None else torch.zeros_like(p)
                for g, p in zip(kl_grad, policy_params)
            ]
            flat_kl_grad = torch.cat([g.reshape(-1) for g in kl_grad])
            kl_v = (flat_kl_grad * v).sum()
            kl_v_grad = torch.autograd.grad(
                kl_v, policy_params, allow_unused=True
            )
            kl_v_grad = [
                g if g is not None else torch.zeros_like(p)
                for g, p in zip(kl_v_grad, policy_params)
            ]
            return torch.cat([g.reshape(-1) for g in kl_v_grad]).detach() + self.damping * v

        step_dir = self._conjugate_gradient(fvp, flat_grad)
        shs = 0.5 * (step_dir * fvp(step_dir)).sum()
        lm = torch.sqrt(shs / self.max_kl + 1e-8)
        full_step = step_dir / lm

        old_params = torch.cat([p.data.view(-1) for p in policy_params])
        expected_improve = (flat_grad * full_step).sum().item()

        success = False
        for i in range(self.backtrack_steps):
            alpha = self.backtrack_coeff ** i
            new_params = old_params + alpha * full_step
            self._set_flat_params(new_params)

            with torch.no_grad():
                new_probs = self.policy.get_action_probs(states)
                new_dist = torch.distributions.Categorical(new_probs, validate_args=False)
                new_log_probs_check = new_dist.log_prob(actions)
                new_ratio = torch.exp(new_log_probs_check - old_log_probs)
                new_surrogate = (new_ratio * augmented_advantages).mean()
                new_kl = (old_probs * (torch.log(old_probs + 1e-8) - torch.log(new_probs + 1e-8))).sum(dim=-1).mean()

            improve = new_surrogate.item() - surrogate.item()
            if new_kl.item() <= self.max_kl and improve > 0:
                success = True
                break

        if not success:
            self._set_flat_params(old_params)

        # Update value and cost value networks
        new_values = self.value(states)
        value_loss = F.mse_loss(new_values, returns_t)
        self.value_optimizer.zero_grad()
        value_loss.backward()
        nn.utils.clip_grad_norm_(self.value.parameters(), self.max_grad_norm)
        self.value_optimizer.step()

        new_cost_values = self.cost_value(states)
        cost_value_loss = F.mse_loss(new_cost_values, cost_returns_t)
        self.cost_value_optimizer.zero_grad()
        cost_value_loss.backward()
        nn.utils.clip_grad_norm_(self.cost_value.parameters(), self.max_grad_norm)
        self.cost_value_optimizer.step()

        # Update Lagrangian multiplier
        mean_cost = np.mean(costs)
        lag_loss = -self.log_lagrangian * (mean_cost - self.cost_limit)
        self.lagrangian_optimizer.zero_grad()
        lag_loss.backward()
        self.lagrangian_optimizer.step()

        self._clear_buffer()
        return {
            "surrogate": surrogate.item(),
            "value_loss": value_loss.item(),
            "lagrangian": self.lagrangian.item(),
        }

    def _conjugate_gradient(self, fvp, g, n_steps=None):
        if n_steps is None:
            n_steps = self.n_conjugate_steps
        x = torch.zeros_like(g)
        r = g.clone()
        p = r.clone()
        rdotr = r.dot(r)
        for _ in range(n_steps):
            fvp_p = fvp(p)
            alpha = rdotr / (p.dot(fvp_p) + 1e-8)
            x += alpha * p
            r -= alpha * fvp_p
            new_rdotr = r.dot(r)
            beta = new_rdotr / (rdotr + 1e-8)
            p = r + beta * p
            rdotr = new_rdotr
            if rdotr < 1e-10:
                break
        return x

    def _set_flat_params(self, flat_params):
        idx = 0
        for p in self.policy.parameters():
            n = p.numel()
            p.data.copy_(flat_params[idx:idx + n].view(p.shape))
            idx += n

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
            "lagrangian": self.log_lagrangian,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(ckpt["policy"])
        self.value.load_state_dict(ckpt["value"])
        self.cost_value.load_state_dict(ckpt["cost_value"])
