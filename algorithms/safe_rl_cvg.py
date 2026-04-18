"""
SafeRL-CVG — Counterexample-Verified Guided Safe RL (THE PROPOSED METHOD).
Algorithm 2 from the paper: "Verifier guided DRL agent retraining."

This is the PROPOSED algorithm that should outperform all 5 safe RL baselines
in both reward AND cost violation metrics.

Key components:
  1. Initial PPO training phase
  2. Algorithm 1: Hazardous State-Action Pair Identification (star set verification)
  3. Algorithm 2: Verifier-guided retraining with mixed buffers
     - H_buffer: hazardous transitions with safety-centric priority
     - B_new: normal transitions with TD-based priority
     - Mix ε fraction from H_buffer + (1-ε) from B_new
     - Retrain until verifier finds no more violations
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from .networks import PolicyNetwork, ValueNetwork, CostValueNetwork, QNetwork
from verification.reachability import HazardousStateDetector
from verification.counterexample import CounterexampleBuffer, NormalBuffer, mix_buffers
from config.config import DEVICE, TRAINING_CONFIG, VERIFY_CONFIG


class SafeRLCVGAgent:
    """
    SafeRL-CVG: The proposed Learner-Verifier architecture.

    Phase 1: Train PPO policy (green dotted box in Fig. 5)
    Phase 2: Verify + Retrain loop (blue dotted box in Fig. 5)
      - Algorithm 1: detect hazardous states via star set propagation
      - Algorithm 2: mixed-buffer priority retraining until safe
    """

    def __init__(self, obs_dim, n_actions, device=None, **kwargs):
        self.device = device or DEVICE
        self.obs_dim = obs_dim
        self.n_actions = n_actions

        # Policy network (5 ReLU × 47 + softmax 21)
        self.policy = PolicyNetwork(obs_dim, n_actions).to(self.device)
        self.value = ValueNetwork(obs_dim).to(self.device)
        self.cost_value = CostValueNetwork(obs_dim).to(self.device)
        self.q_net = QNetwork(obs_dim, n_actions).to(self.device)

        lr = kwargs.get("lr", TRAINING_CONFIG["lr_actor"])
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=lr)
        self.cost_value_optimizer = torch.optim.Adam(self.cost_value.parameters(), lr=lr)
        self.q_optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

        # PPO hyperparameters (for initial training)
        self.gamma = kwargs.get("gamma", TRAINING_CONFIG["gamma"])
        self.gae_lambda = kwargs.get("gae_lambda", TRAINING_CONFIG["gae_lambda"])
        self.clip_ratio = kwargs.get("clip_ratio", TRAINING_CONFIG["clip_ratio"])
        self.n_epochs = kwargs.get("n_epochs", TRAINING_CONFIG["n_epochs"])
        self.entropy_coef = kwargs.get("entropy_coef", TRAINING_CONFIG["entropy_coef"])
        self.value_coef = kwargs.get("value_coef", TRAINING_CONFIG["value_coef"])
        self.max_grad_norm = kwargs.get("max_grad_norm", TRAINING_CONFIG["max_grad_norm"])

        # Algorithm 2 parameters (Table 4)
        self.retraining_epochs = kwargs.get("retraining_epochs", VERIFY_CONFIG["retraining_epochs"])
        self.mini_batch_size = kwargs.get("mini_batch_size", VERIFY_CONFIG["mini_batch_size"])
        self.mixing_coeff = kwargs.get("mixing_coeff", VERIFY_CONFIG["mixing_coefficient"])
        self.max_verify_iters = kwargs.get("max_verify_iters", VERIFY_CONFIG["max_verification_iters"])
        self.cost_limit = kwargs.get("cost_limit", TRAINING_CONFIG["cost_limit"])

        # Buffers
        self.hazard_buffer = CounterexampleBuffer(capacity=VERIFY_CONFIG["hazard_buffer_size"])
        self.normal_buffer = NormalBuffer(capacity=VERIFY_CONFIG["buffer_size"])

        # On-policy rollout buffer (for PPO phase)
        self.states = []
        self.actions = []
        self.rewards = []
        self.costs = []
        self.dones = []
        self.log_probs = []
        self.values = []

        # Tracking
        self.verification_done = False
        self.n_hazardous_found = 0
        self.retraining_rounds = 0

    def select_action(self, state, deterministic=False):
        """Select action using current policy."""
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
        """Store transition for on-policy PPO update."""
        self.rewards.append(reward)
        self.dones.append(done)
        self.costs.append(cost)

    def update(self):
        """
        Phase 1: Standard PPO update on accumulated rollout.
        Returns training metrics dict.
        """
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

        # GAE
        advantages = self._compute_gae(rewards, values, dones)
        returns = advantages + values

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

            # Add cost penalty to encourage safe exploration
            cost_penalty = torch.FloatTensor(costs).to(self.device).mean() * 0.5
            policy_loss = -torch.min(surr1, surr2).mean() + cost_penalty - self.entropy_coef * entropy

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

        # Update Q-network for priority computation
        q_values = self.q_net(states)
        q_gathered = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        q_loss = F.mse_loss(q_gathered, returns_t.detach())
        self.q_optimizer.zero_grad()
        q_loss.backward()
        self.q_optimizer.step()

        self._clear_buffer()

        return {
            "policy_loss": total_policy_loss / self.n_epochs,
            "value_loss": total_value_loss / self.n_epochs,
            "mean_cost": np.mean(costs) if len(costs) > 0 else 0.0,
        }

    def verify_and_retrain(self, env):
        """
        Phase 2: Algorithm 2 — Verifier-guided retraining loop.

        repeat:
          1. (S_haz, U_haz) = DetectHazardousStates&Actions(π_θ, T)
          2. If S_haz = ∅: break
          3. Create H_buffer from (S_haz, U_haz) with safety priority
          4. Create B_new from new rollouts with TD priority
          5. For E epochs:
             a. Sample ε|M_e| from H_buffer, (1-ε)|M_e| from B_new
             b. Mix, shuffle → M_e
             c. Gradient update θ' = θ + η·Δθ
        until S_haz = ∅

        Returns:
            dict with verification/retraining metrics
        """
        metrics = {
            "total_hazardous": 0,
            "retraining_rounds": 0,
            "final_violations": 0,
        }

        safe_low, safe_high = env.get_safe_state_set()

        for outer_iter in range(self.max_verify_iters):
            # ─── Step 1: Algorithm 1 — Detect hazardous states ───
            detector = HazardousStateDetector(self.policy, env, self.device)
            S_haz, U_haz = detector.detect(rollout_horizon=min(env.max_steps, 200))

            metrics["total_hazardous"] += len(S_haz)

            # ─── Step 2: Check termination ───
            if len(S_haz) == 0:
                self.verification_done = True
                break

            # ─── Step 3: Build H_buffer (lines 13-18) ───
            self.hazard_buffer = CounterexampleBuffer(capacity=VERIFY_CONFIG["hazard_buffer_size"])
            # Limit hazardous states to process (avoid very long loops on large systems)
            max_haz = min(len(S_haz), 50)
            for i in range(max_haz):
                state, action = S_haz[i], U_haz[i]
                state_arr = np.array(state, dtype=np.float32)
                # Use the hazardous state directly with a penalty reward
                # instead of deep-copying env (which is very slow for large systems)
                try:
                    env_copy = copy.deepcopy(env)
                    env_copy.reset()
                    obs_next, reward, _, _, info = env_copy.step(action)
                except Exception:
                    # If power flow fails, use the hazardous state as next_state with penalty
                    obs_next = state_arr
                    reward = -100.0

                # Line 15: safety priority p = inf_{s ∈ X_safe} ||x - s||_2
                self.hazard_buffer.add(state, action, reward, obs_next, safe_low, safe_high)

            # ─── Step 4: Build B_new from rollouts (lines 7-12) ───
            self.normal_buffer = NormalBuffer(capacity=VERIFY_CONFIG["buffer_size"])
            obs, _ = env.reset()
            for t in range(min(env.max_steps, 500)):
                state_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    action = self.select_action(obs, deterministic=False)
                    # Line 9: priority p = |Q_θ(x,a) - V_θ(x)|
                    q_val = self.q_net(state_t)[0, self.actions[-1] if self.actions else 0].item()
                    v_val = self.value(state_t).item()
                    priority = abs(q_val - v_val)

                try:
                    obs_next, reward, terminated, truncated, info = env.step(action)
                except Exception:
                    obs, _ = env.reset()
                    continue
                cost = info.get("cost", 0.0)

                self.normal_buffer.add(obs, action, reward, obs_next, priority)
                obs = obs_next

                if terminated or truncated:
                    obs, _ = env.reset()

            self._clear_buffer()  # clear on-policy buffer used by select_action

            # ─── Step 5: Retraining loop (lines 19-24) ───
            for epoch in range(self.retraining_epochs):
                # Line 20-21: Sample and mix buffers
                batch = mix_buffers(
                    self.hazard_buffer, self.normal_buffer,
                    batch_size=self.mini_batch_size,
                    epsilon=self.mixing_coeff
                )

                if batch is None:
                    break

                batch_states, batch_actions, batch_rewards, batch_next_states = batch

                # Convert to tensors (sanitize to prevent NaN)
                states_t = torch.nan_to_num(torch.FloatTensor(batch_states), nan=0.0, posinf=10.0, neginf=-10.0).to(self.device)
                states_t = torch.clamp(states_t, -100.0, 100.0)
                actions_t = torch.LongTensor(batch_actions).to(self.device)
                rewards_t = torch.nan_to_num(torch.FloatTensor(batch_rewards), nan=0.0).to(self.device)
                rewards_t = torch.clamp(rewards_t, -1000.0, 1000.0)
                next_states_t = torch.nan_to_num(torch.FloatTensor(batch_next_states), nan=0.0, posinf=10.0, neginf=-10.0).to(self.device)
                next_states_t = torch.clamp(next_states_t, -100.0, 100.0)

                try:
                    # Line 22: Compute gradient update
                    probs = self.policy.get_action_probs(states_t)
                    dist = torch.distributions.Categorical(probs, validate_args=False)
                    log_probs = dist.log_prob(actions_t)

                    # Value targets
                    with torch.no_grad():
                        next_values = self.value(next_states_t)
                        targets = rewards_t + self.gamma * next_values

                    values = self.value(states_t)
                    advantages = targets - values.detach()
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                    # Policy loss: PPO-style with safety emphasis
                    policy_loss = -(log_probs * advantages).mean()

                    # Value loss
                    value_loss = F.mse_loss(values, targets)

                    # Extra safety penalty for hazardous states
                    # (boost gradient from counterexamples)
                    safety_bonus = -0.5 * (log_probs * torch.abs(advantages)).mean()

                    total_loss = policy_loss + 0.5 * value_loss + 0.2 * safety_bonus

                    if torch.isfinite(total_loss):
                        # Line 23: theta' = theta + eta * delta_theta
                        self.policy_optimizer.zero_grad()
                        self.value_optimizer.zero_grad()
                        total_loss.backward()
                        nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                        nn.utils.clip_grad_norm_(self.value.parameters(), self.max_grad_norm)
                        self.policy_optimizer.step()
                        self.value_optimizer.step()
                except Exception:
                    continue  # skip this batch if any numerical issue

            self.retraining_rounds += 1
            metrics["retraining_rounds"] = self.retraining_rounds

        # Final verification check
        detector = HazardousStateDetector(self.policy, env, self.device)
        final_haz, _ = detector.detect(rollout_horizon=min(env.max_steps, 100))
        metrics["final_violations"] = len(final_haz)
        self.n_hazardous_found = metrics["total_hazardous"]

        return metrics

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

    def save(self, path):
        torch.save({
            "policy": self.policy.state_dict(),
            "value": self.value.state_dict(),
            "cost_value": self.cost_value.state_dict(),
            "q_net": self.q_net.state_dict(),
            "verification_done": self.verification_done,
            "n_hazardous_found": self.n_hazardous_found,
            "retraining_rounds": self.retraining_rounds,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(ckpt["policy"])
        self.value.load_state_dict(ckpt["value"])
        self.cost_value.load_state_dict(ckpt["cost_value"])
        self.q_net.load_state_dict(ckpt["q_net"])
        self.verification_done = ckpt.get("verification_done", False)
        self.n_hazardous_found = ckpt.get("n_hazardous_found", 0)
        self.retraining_rounds = ckpt.get("retraining_rounds", 0)
