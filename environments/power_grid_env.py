"""
Power Grid Gymnasium Environment with DISCRETE action space.
Based on paper: "Mitigating Cyber-Physical Attacks in Smart Grids"

Action space (from paper Sec. 5):
  A = {0,1}^C × {0,10,20,...,G}^i × {0,10,20,...,G}^i
  - CB_UFLS[k] ∈ {0,1}^C  (circuit breaker for each load)
  - ΔP_ref_OFGT[k] ∈ {0,10,20,...,G}^i  (over-freq gen tripping)
  - ΔP_ref_UFGT[k] ∈ {0,10,20,...,G}^i  (under-freq gen tripping)

For tractability, we encode as a single discrete action index
(flattened into 21 actions as per paper's softmax output).

Observation space (from paper Sec. 5):
  O = [Δf[k], P_ij[k], v_ti[k], ||r[k]||_p, Th]
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandapower as pp
import copy
import warnings
from .ieee_systems import (
    get_ieee_case, get_base_loading, get_total_generation,
    get_total_demand, get_gen_buses, get_load_buses, get_gen_limits
)
from config.config import (
    VOLTAGE_MIN, VOLTAGE_MAX, FREQUENCY_MIN, FREQUENCY_MAX,
    FREQUENCY_NOMINAL, UFGT_LIMIT_FRACTION, OFGT_LIMIT_FRACTION,
    UFLS_LIMIT_FRACTION, REWARD_ALPHA, REWARD_BETA, REWARD_GAMMA,
    REWARD_DELTA, NN_OUTPUT_DIM
)

warnings.filterwarnings("ignore")


class PowerGridEnv(gym.Env):
    """
    Smart Grid environment with discrete protection actions.

    The agent observes grid state and takes discrete actions to
    activate protection schemes (UFLS, OFGT, UFGT) to mitigate
    cyber-physical attacks while satisfying safety constraints.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, bus_count=14, max_steps=500, attack_fn=None,
                 cost_limit=25.0, augment_factor=0.05):
        super().__init__()
        self.bus_count = bus_count
        self.max_steps = max_steps
        self.attack_fn = attack_fn
        self.cost_limit = cost_limit
        self.augment_factor = augment_factor

        # Load IEEE system
        self.net, self.meta = get_ieee_case(bus_count)
        self.base_net = copy.deepcopy(self.net)
        self.n_gen = self.meta["n_gen"]
        self.n_load = self.meta["n_load"]
        self.n_line = self.meta["n_line"]
        self.n_cb = self.meta["n_cb"]

        self.total_G = self.meta["total_G"]
        self.total_D = self.meta["total_D"]
        self.gen_buses = get_gen_buses(self.net)
        self.load_buses = get_load_buses(self.net)
        self.base_load_p, self.base_load_q = get_base_loading(self.net)
        self.base_gen_p = get_total_generation(self.net)
        self.gen_min, self.gen_max = get_gen_limits(self.net)

        # Safety constraint limits (Eq. 6)
        self.ufgt_limit = UFGT_LIMIT_FRACTION * self.total_G  # 0.6G
        self.ofgt_limit = OFGT_LIMIT_FRACTION * self.total_G  # 0.6G
        self.ufls_limit = UFLS_LIMIT_FRACTION * self.total_D  # 0.4D

        # Discrete action space (21 actions as per paper's softmax output)
        # Actions encode different protection scheme combinations:
        # 0: NIL (no action)
        # 1-7: UFLS at different load shed levels (5%, 10%, 15%, 20%, 25%, 30%, 40%)
        # 8-14: OFGT at different gen trip levels (4%, 7%, 10%, 18%, 20%, 27%, 33%)
        # 15-20: UFGT at different gen reduction levels (2%, 5%, 8%, 10%, 13%, 26%)
        self.n_actions = NN_OUTPUT_DIM
        self.action_space = spaces.Discrete(self.n_actions)

        # Define action mappings (type, percentage)
        self.action_map = self._build_action_map()

        # Observation space: [Δf, P_ij_flows, v_ti_gen, ||r||_p, Th]
        self.obs_dim = self.meta["obs_dim"]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.obs_dim,), dtype=np.float32
        )

        # Tracking variables
        self.current_step = 0
        self.total_ufgt = 0.0
        self.total_ofgt = 0.0
        self.total_ufls = 0.0
        self.episode_reward = 0.0
        self.freq_deviation = 0.0
        self.violations = []

        # Load profile for demand variation
        self._build_load_profile()

    def _build_action_map(self):
        """
        Build mapping from discrete action index to (scheme, percentage).
        Paper Fig. 8 shows actions like: NIL, 10% UFLS, 20% OFGT, 5% UFGT, etc.
        """
        action_map = {}
        # Action 0: NIL
        action_map[0] = ("NIL", 0.0)

        # Actions 1-7: UFLS (load shedding) at various percentages
        ufls_levels = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
        for i, pct in enumerate(ufls_levels):
            action_map[1 + i] = ("UFLS", pct)

        # Actions 8-14: OFGT (over-frequency generator tripping)
        ofgt_levels = [0.04, 0.07, 0.10, 0.18, 0.20, 0.27, 0.33]
        for i, pct in enumerate(ofgt_levels):
            action_map[8 + i] = ("OFGT", pct)

        # Actions 15-20: UFGT (under-frequency generator tripping)
        ufgt_levels = [0.02, 0.05, 0.08, 0.10, 0.13, 0.26]
        for i, pct in enumerate(ufgt_levels):
            action_map[15 + i] = ("UFGT", pct)

        return action_map

    def _build_load_profile(self):
        """Create a realistic daily demand profile for episode simulation."""
        t = np.linspace(0, 2 * np.pi, self.max_steps)
        base_profile = 1.0 + 0.15 * np.sin(t) + 0.05 * np.sin(3 * t)
        noise = np.random.normal(0, 0.02, self.max_steps)
        self.load_profile = np.clip(base_profile + noise, 0.7, 1.3)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.net = copy.deepcopy(self.base_net)
        self.current_step = 0
        self.total_ufgt = 0.0
        self.total_ofgt = 0.0
        self.total_ufls = 0.0
        self.episode_reward = 0.0
        self.freq_deviation = 0.0
        self.violations = []
        self.tripped_loads = set()
        self.tripped_gens = set()

        # Augment generation by 5% during training (paper Sec. 7)
        if self.augment_factor > 0:
            for idx in range(len(self.net.gen)):
                self.net.gen.p_mw.iloc[idx] *= (1 + self.augment_factor)

        self._build_load_profile()
        self._run_power_flow()
        obs = self._get_observation()
        info = self._get_info()
        return obs, info

    def step(self, action):
        self.current_step += 1

        # 1. Apply load profile variation
        load_factor = self.load_profile[min(self.current_step - 1, len(self.load_profile) - 1)]
        for idx in range(len(self.net.load)):
            if idx not in self.tripped_loads:
                self.net.load.p_mw.iloc[idx] = self.base_load_p[idx] * load_factor
                self.net.load.q_mvar.iloc[idx] = self.base_load_q[idx] * load_factor

        # 2. Apply attack if present (attacker acts first per paper's Remark)
        attack_info = {}
        if self.attack_fn is not None:
            attack_info = self.attack_fn(self.net, self.current_step, self.meta)

        # 3. Execute defender action (protection scheme)
        action_type, action_pct = self.action_map.get(action, ("NIL", 0.0))
        self._execute_action(action_type, action_pct)

        # 4. Run power flow to get defended state x_def[k]
        converged = self._run_power_flow()

        # 5. Compute observation
        obs = self._get_observation()

        # 6. Compute reward (Eq. 7)
        reward, cost = self._compute_reward(action_type, action_pct)

        # 7. Check termination
        terminated = self.current_step >= self.max_steps
        truncated = not converged

        info = self._get_info()
        info["cost"] = cost
        info["action_type"] = action_type
        info["action_pct"] = action_pct
        info["attack_info"] = attack_info
        info["converged"] = converged

        return obs, reward, terminated, truncated, info

    def _execute_action(self, action_type, pct):
        """Execute protection scheme action on the grid."""
        if action_type == "NIL" or pct <= 0:
            return

        if action_type == "UFLS":
            # Under-Frequency Load Shedding: shed pct of total load
            shed_amount = pct * self.total_D
            if self.total_ufls + shed_amount > self.ufls_limit:
                shed_amount = max(0, self.ufls_limit - self.total_ufls)

            remaining = shed_amount
            load_indices = list(range(len(self.net.load)))
            np.random.shuffle(load_indices)
            for idx in load_indices:
                if remaining <= 0:
                    break
                if idx not in self.tripped_loads:
                    load_p = self.net.load.p_mw.iloc[idx]
                    if load_p <= remaining:
                        self.net.load.p_mw.iloc[idx] = 0.0
                        self.net.load.q_mvar.iloc[idx] = 0.0
                        self.tripped_loads.add(idx)
                        remaining -= load_p
                    else:
                        self.net.load.p_mw.iloc[idx] -= remaining
                        remaining = 0
            self.total_ufls += (shed_amount - remaining)

        elif action_type == "OFGT":
            # Over-Frequency Generator Tripping: reduce pct of total gen
            trip_amount = pct * self.total_G
            if self.total_ofgt + trip_amount > self.ofgt_limit:
                trip_amount = max(0, self.ofgt_limit - self.total_ofgt)

            remaining = trip_amount
            # Reduce ext_grid first, then gen
            for idx in range(len(self.net.gen)):
                if remaining <= 0:
                    break
                if idx not in self.tripped_gens:
                    gen_p = self.net.gen.p_mw.iloc[idx]
                    reduction = min(gen_p, remaining)
                    self.net.gen.p_mw.iloc[idx] -= reduction
                    remaining -= reduction
                    if self.net.gen.p_mw.iloc[idx] <= 0.01:
                        self.tripped_gens.add(idx)
            self.total_ofgt += (trip_amount - remaining)

        elif action_type == "UFGT":
            # Under-Frequency Generator Tripping: reduce pct of total gen
            trip_amount = pct * self.total_G
            if self.total_ufgt + trip_amount > self.ufgt_limit:
                trip_amount = max(0, self.ufgt_limit - self.total_ufgt)

            remaining = trip_amount
            for idx in range(len(self.net.gen)):
                if remaining <= 0:
                    break
                if idx not in self.tripped_gens:
                    gen_p = self.net.gen.p_mw.iloc[idx]
                    reduction = min(gen_p, remaining)
                    self.net.gen.p_mw.iloc[idx] -= reduction
                    remaining -= reduction
                    if self.net.gen.p_mw.iloc[idx] <= 0.01:
                        self.tripped_gens.add(idx)
            self.total_ufgt += (trip_amount - remaining)

    def _run_power_flow(self):
        """Run pandapower power flow and return convergence status."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                pp.runpp(self.net, algorithm='nr', max_iteration=100,
                         enforce_q_lims=False, numba=False)
                return True
            except Exception:
                try:
                    pp.runpp(self.net, algorithm='bfsw', max_iteration=100,
                             numba=False)
                    return True
                except Exception:
                    return False

    def _get_observation(self):
        """
        Build observation vector per paper Sec. 5:
        O = [Δf, P_ij (line flows), v_ti (gen voltages), ||r||_p, Th]
        """
        obs = []

        # 1. Frequency deviation Df[k]
        # Simulated from power imbalance: Df ~ (P_gen - P_load) / (2H * P_base)
        gen_total = 0.0
        if hasattr(self.net, 'res_gen') and len(self.net.res_gen) > 0:
            gen_total += np.nansum(self.net.res_gen.p_mw.values)
        if hasattr(self.net, 'res_ext_grid') and len(self.net.res_ext_grid) > 0:
            gen_total += np.nansum(self.net.res_ext_grid.p_mw.values)
        load_total = np.nansum(self.net.load.p_mw.values)
        power_imbalance = (gen_total - load_total) / max(self.total_G, 1.0)
        # Frequency deviation in Hz (simplified AGC dynamics)
        H = 5.0  # inertia constant
        self.freq_deviation = power_imbalance / (2 * H) * FREQUENCY_NOMINAL
        if not np.isfinite(self.freq_deviation):
            self.freq_deviation = 0.0
        obs.append(self.freq_deviation)

        # 2. Line power flows P_ij[k]
        if hasattr(self.net, 'res_line') and len(self.net.res_line) > 0:
            line_flows = np.nan_to_num(self.net.res_line.p_from_mw.values, nan=0.0) / max(self.total_G, 1.0)
            obs.extend(line_flows.tolist())
        else:
            obs.extend([0.0] * len(self.net.line))

        if hasattr(self.net, 'res_trafo') and len(self.net.res_trafo) > 0:
            trafo_flows = np.nan_to_num(self.net.res_trafo.p_hv_mw.values, nan=0.0) / max(self.total_G, 1.0)
            obs.extend(trafo_flows.tolist())
        else:
            obs.extend([0.0] * len(self.net.trafo))

        # 3. Generator terminal voltages v_ti[k]
        gen_voltages = []
        if hasattr(self.net, 'res_ext_grid') and len(self.net.res_ext_grid) > 0:
            for bus_idx in self.net.ext_grid.bus.values:
                if bus_idx < len(self.net.res_bus):
                    v = self.net.res_bus.vm_pu.iloc[bus_idx]
                    gen_voltages.append(v if np.isfinite(v) else 1.0)
                else:
                    gen_voltages.append(1.0)
        if hasattr(self.net, 'res_gen') and len(self.net.res_gen) > 0:
            for bus_idx in self.net.gen.bus.values:
                if bus_idx < len(self.net.res_bus):
                    v = self.net.res_bus.vm_pu.iloc[bus_idx]
                    gen_voltages.append(v if np.isfinite(v) else 1.0)
                else:
                    gen_voltages.append(1.0)
        obs.extend(gen_voltages)

        # 4. Residue norm ||r[k]||_p and threshold Th
        # Residue = measurement deviation from expected (simplified)
        if hasattr(self.net, 'res_bus') and len(self.net.res_bus) > 0:
            v_mag = np.nan_to_num(self.net.res_bus.vm_pu.values, nan=1.0)
            residue = np.linalg.norm(v_mag - 1.0, ord=2)
        else:
            residue = 0.0
        threshold = 0.1 * np.sqrt(self.meta["n_bus"])
        obs.append(residue)
        obs.append(threshold)

        obs = np.array(obs, dtype=np.float32)

        # Pad or truncate to match obs_dim
        if len(obs) < self.obs_dim:
            obs = np.pad(obs, (0, self.obs_dim - len(obs)))
        elif len(obs) > self.obs_dim:
            obs = obs[:self.obs_dim]

        # --- NaN / Inf protection ---
        obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
        obs = np.clip(obs, -100.0, 100.0)

        return obs

    def _compute_reward(self, action_type, action_pct):
        """
        Compute reward function from Eq. 7:
        rwd = Σ_k [ -||x_def[k] - x_target||²
                     - α(UFGT[k] - 0.6G)
                     - β(OFGT[k] - 0.6G)
                     - γ(UFLS[k] - 0.4D)
                     - δ·B·||x_def[T] - x_safe||² ]
        """
        # Term 1: State deviation penalty
        freq_dev = abs(self.freq_deviation) if np.isfinite(self.freq_deviation) else 0.0
        voltage_devs = np.array([])
        if hasattr(self.net, 'res_bus') and len(self.net.res_bus) > 0:
            v_mag = np.nan_to_num(self.net.res_bus.vm_pu.values, nan=1.0)
            voltage_devs = np.maximum(0, np.abs(v_mag - 1.0) - 0.06)
        v_penalty = float(np.sum(voltage_devs ** 2)) if len(voltage_devs) > 0 else 0.0
        state_penalty = -(freq_dev ** 2 + v_penalty)

        # Term 2: UFGT constraint penalty
        ufgt_penalty = -REWARD_ALPHA * max(0, self.total_ufgt - self.ufgt_limit)

        # Term 3: OFGT constraint penalty
        ofgt_penalty = -REWARD_BETA * max(0, self.total_ofgt - self.ofgt_limit)

        # Term 4: UFLS constraint penalty
        ufls_penalty = -REWARD_GAMMA * max(0, self.total_ufls - self.ufls_limit)

        # Term 5: Terminal safety (only at last step)
        terminal_penalty = 0.0
        if self.current_step >= self.max_steps:
            freq_safe = FREQUENCY_MIN <= (FREQUENCY_NOMINAL + self.freq_deviation) <= FREQUENCY_MAX
            if not freq_safe:
                terminal_penalty = -REWARD_DELTA * freq_dev ** 2

        reward = state_penalty + ufgt_penalty + ofgt_penalty + ufls_penalty + terminal_penalty

        # Clamp reward to finite range
        reward = float(np.clip(reward, -1000.0, 1000.0))

        # Cost: constraint violations (for safe RL)
        cost = 0.0
        if self.total_ufgt > self.ufgt_limit:
            cost += (self.total_ufgt - self.ufgt_limit) / self.total_G
        if self.total_ofgt > self.ofgt_limit:
            cost += (self.total_ofgt - self.ofgt_limit) / self.total_G
        if self.total_ufls > self.ufls_limit:
            cost += (self.total_ufls - self.ufls_limit) / self.total_D

        freq = FREQUENCY_NOMINAL + self.freq_deviation
        if freq < FREQUENCY_MIN or freq > FREQUENCY_MAX:
            cost += abs(self.freq_deviation)
            self.violations.append(("frequency", self.current_step, self.freq_deviation))

        if hasattr(self.net, 'res_bus') and len(self.net.res_bus) > 0:
            v_mag = np.nan_to_num(self.net.res_bus.vm_pu.values, nan=1.0)
            v_viol = np.sum((v_mag < VOLTAGE_MIN) | (v_mag > VOLTAGE_MAX))
            if v_viol > 0:
                cost += v_viol * 0.1
                self.violations.append(("voltage", self.current_step, v_viol))

        return reward, cost

    def _get_info(self):
        """Get environment info dictionary."""
        freq = FREQUENCY_NOMINAL + self.freq_deviation
        # Max voltage deviation for logging
        max_volt_dev = 0.0
        if hasattr(self.net, 'res_bus') and len(self.net.res_bus) > 0:
            v_mag = self.net.res_bus.vm_pu.values
            v_mag = np.nan_to_num(v_mag, nan=1.0)
            max_volt_dev = float(np.max(np.abs(v_mag - 1.0)))

        return {
            "step": self.current_step,
            "frequency_deviation": self.freq_deviation,
            "frequency": freq,
            "max_voltage_deviation": max_volt_dev,
            "total_ufgt": self.total_ufgt,
            "total_ofgt": self.total_ofgt,
            "total_ufls": self.total_ufls,
            "ufgt_limit": self.ufgt_limit,
            "ofgt_limit": self.ofgt_limit,
            "ufls_limit": self.ufls_limit,
            "n_violations": len(self.violations),
            "tripped_loads": len(self.tripped_loads),
            "tripped_gens": len(self.tripped_gens),
        }

    def get_safe_state_set(self):
        """Return the safe state region X_safe for verification."""
        # Safe: freq in [59.5, 60.5], voltages in [0.94, 1.06]
        low = np.full(self.obs_dim, -np.inf, dtype=np.float32)
        high = np.full(self.obs_dim, np.inf, dtype=np.float32)
        # Frequency deviation bounds
        low[0] = (FREQUENCY_MIN - FREQUENCY_NOMINAL)
        high[0] = (FREQUENCY_MAX - FREQUENCY_NOMINAL)
        return low, high
