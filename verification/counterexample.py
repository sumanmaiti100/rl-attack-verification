"""
Counterexample Generation and Hazardous Buffer.

After Algorithm 1 identifies hazardous states, this module manages:
1. Counterexample storage with priority-based sampling
2. Safety-centric priority computation (Eq. in Algorithm 2 line 15)
3. Buffer mixing for retraining (Algorithm 2 lines 20-21)
"""
import numpy as np
from collections import deque


class CounterexampleBuffer:
    """
    Hazardous buffer H_buffer from Algorithm 2.

    Stores transitions from hazardous state-action pairs with
    safety-based priorities:
      p = inf_{s ∈ X_safe} ||x - s||_2  (line 15)

    Priorities normalized: p_i / Σ p_k  (line 18)
    """

    def __init__(self, capacity=20_000):
        self.capacity = capacity
        self.buffer = []

    def add(self, state, action, reward, next_state, safe_low, safe_high):
        """
        Add hazardous transition with safety priority.

        Priority p = inf_{s ∈ X_safe} ||x - s||_2
        = distance from state to safe set boundary
        """
        # Compute distance to safe set
        state_arr = np.nan_to_num(np.array(state, dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
        # Project to nearest safe state
        safe_state = np.clip(state_arr, safe_low, safe_high)
        priority = np.linalg.norm(state_arr - safe_state, ord=2)
        priority = max(priority, 1e-6)  # avoid zero priority

        transition = {
            "state": state_arr,
            "action": action,
            "reward": reward,
            "next_state": np.array(next_state, dtype=np.float64),
            "priority": priority,
        }

        if len(self.buffer) >= self.capacity:
            # Replace lowest priority
            min_idx = min(range(len(self.buffer)), key=lambda i: self.buffer[i]["priority"])
            if priority > self.buffer[min_idx]["priority"]:
                self.buffer[min_idx] = transition
        else:
            self.buffer.append(transition)

    def sample(self, batch_size):
        """Sample transitions with priority-weighted sampling."""
        if len(self.buffer) == 0:
            return None

        priorities = np.array([t["priority"] for t in self.buffer], dtype=np.float64)
        priorities = np.nan_to_num(priorities, nan=1e-6, posinf=1e6, neginf=1e-6)
        priorities = np.clip(priorities, 1e-6, None)
        priorities = priorities / priorities.sum()
        # Ensure exact sum to 1.0 for np.random.choice
        priorities[-1] = 1.0 - priorities[:-1].sum()
        priorities = np.clip(priorities, 0.0, 1.0)

        n_sample = min(batch_size, len(self.buffer))
        indices = np.random.choice(len(self.buffer), size=n_sample,
                                   replace=False, p=priorities)

        states = np.array([self.buffer[i]["state"] for i in indices])
        actions = np.array([self.buffer[i]["action"] for i in indices])
        rewards = np.array([self.buffer[i]["reward"] for i in indices])
        next_states = np.array([self.buffer[i]["next_state"] for i in indices])
        prios = np.array([self.buffer[i]["priority"] for i in indices])

        return states, actions, rewards, next_states, prios

    def __len__(self):
        return len(self.buffer)

    def is_empty(self):
        return len(self.buffer) == 0


class NormalBuffer:
    """
    Normal rollout buffer B_new from Algorithm 2.

    Stores on-policy transitions with TD-based priority:
      p = |Q_θ(x,a) - V_θ(x)|  (line 9)

    Priorities normalized: p_i / Σ p_k  (line 12)
    """

    def __init__(self, capacity=50_000):
        self.capacity = capacity
        self.buffer = []

    def add(self, state, action, reward, next_state, priority=1.0):
        """Add normal transition with learning-based priority."""
        state_arr = np.nan_to_num(np.array(state, dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
        next_arr = np.nan_to_num(np.array(next_state, dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
        if not np.isfinite(priority):
            priority = 1.0
        transition = {
            "state": state_arr,
            "action": action,
            "reward": float(np.nan_to_num(reward, nan=0.0)),
            "next_state": next_arr,
            "priority": max(abs(priority), 1e-6),
        }

        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append(transition)

    def sample(self, batch_size):
        """Sample with priority weighting."""
        if len(self.buffer) == 0:
            return None

        priorities = np.array([t["priority"] for t in self.buffer], dtype=np.float64)
        priorities = np.nan_to_num(priorities, nan=1e-6, posinf=1e6, neginf=1e-6)
        priorities = np.clip(priorities, 1e-6, None)
        priorities = priorities / priorities.sum()
        # Ensure exact sum to 1.0 for np.random.choice
        priorities[-1] = 1.0 - priorities[:-1].sum()
        priorities = np.clip(priorities, 0.0, 1.0)

        n_sample = min(batch_size, len(self.buffer))
        indices = np.random.choice(len(self.buffer), size=n_sample,
                                   replace=False, p=priorities)

        states = np.array([self.buffer[i]["state"] for i in indices])
        actions = np.array([self.buffer[i]["action"] for i in indices])
        rewards = np.array([self.buffer[i]["reward"] for i in indices])
        next_states = np.array([self.buffer[i]["next_state"] for i in indices])
        prios = np.array([self.buffer[i]["priority"] for i in indices])

        return states, actions, rewards, next_states, prios

    def __len__(self):
        return len(self.buffer)

    def clear(self):
        self.buffer = []


def mix_buffers(hazard_buffer, normal_buffer, batch_size, epsilon=0.3):
    """
    Algorithm 2 lines 20-21:
    Sample ε·|M_e| from H_buffer and (1-ε)·|M_e| from B_new.
    Mix and shuffle to form M_e.

    Args:
        hazard_buffer: CounterexampleBuffer (H_buffer)
        normal_buffer: NormalBuffer (B_new)
        batch_size: |M_e|
        epsilon: mixing coefficient (default 0.3 from Table 4)

    Returns:
        Mixed batch: (states, actions, rewards, next_states)
    """
    n_hazard = int(epsilon * batch_size)
    n_normal = batch_size - n_hazard

    # Sample from hazard buffer
    if len(hazard_buffer) > 0 and n_hazard > 0:
        h_sample = hazard_buffer.sample(n_hazard)
    else:
        h_sample = None
        n_normal = batch_size

    # Sample from normal buffer
    if len(normal_buffer) > 0 and n_normal > 0:
        n_sample = normal_buffer.sample(n_normal)
    else:
        n_sample = None

    # Combine
    all_states, all_actions, all_rewards, all_next = [], [], [], []

    if h_sample is not None:
        all_states.append(h_sample[0])
        all_actions.append(h_sample[1])
        all_rewards.append(h_sample[2])
        all_next.append(h_sample[3])

    if n_sample is not None:
        all_states.append(n_sample[0])
        all_actions.append(n_sample[1])
        all_rewards.append(n_sample[2])
        all_next.append(n_sample[3])

    if len(all_states) == 0:
        return None

    states = np.concatenate(all_states, axis=0)
    actions = np.concatenate(all_actions, axis=0)
    rewards = np.concatenate(all_rewards, axis=0)
    next_states = np.concatenate(all_next, axis=0)

    # Sanitize: remove NaN/Inf from buffer states
    states = np.nan_to_num(states, nan=0.0, posinf=10.0, neginf=-10.0)
    states = np.clip(states, -100.0, 100.0)
    next_states = np.nan_to_num(next_states, nan=0.0, posinf=10.0, neginf=-10.0)
    next_states = np.clip(next_states, -100.0, 100.0)
    rewards = np.nan_to_num(rewards, nan=0.0, posinf=100.0, neginf=-100.0)

    # Shuffle (line 21)
    perm = np.random.permutation(len(states))
    return states[perm], actions[perm], rewards[perm], next_states[perm]
