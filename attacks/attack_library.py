"""
Attack Library — exact attacks from the paper (Table 3 & Table 5).

Attack types:
  1. FDIA  [34] — False Data Injection on generator reference power
  2. MaD IoT [33] — High-wattage IoT load manipulation
  3. MaD IoT 2.0 [31] — Targeted MaD IoT via modal analysis
  4. CBT [32] — Circuit Breaker Tampering
  5. CVC — Coordinated Voltage Control attack
  6. Replay [15] — Replay attack on generator reference power
  7. Scaling [27] — Measurement scaling on transmission lines

General attack model (Eq. 4):
  x_a[k+1] = A·x_a[k] + B·(M_a·u[k] + N_a·u[k-τ] + a_u[k])
  y_a[k] = C·x_a[k] + D·(M_a·u[k] + N_a·u[k-τ] + a_u[k])

  M_a[k]: scaling matrix
  N_a[k]: additive injection matrix
  a_u[k]: direct signal injection
  τ: replay delay
"""
import numpy as np
import copy


class BaseAttack:
    """Base class for all paper attacks."""

    def __init__(self, name, target_buses=None, target_components=None):
        self.name = name
        self.target_buses = target_buses or []
        self.target_components = target_components or []
        self.active = True

    def __call__(self, net, step, meta):
        """Apply attack to the network. Returns attack info dict."""
        if not self.active:
            return {"attack": self.name, "active": False}
        return self.apply(net, step, meta)

    def apply(self, net, step, meta):
        raise NotImplementedError


class FDIAttack(BaseAttack):
    """
    False Data Injection Attack [34].
    Injects false data into generator reference power signals (P_ref).

    From Table 5:
      IEEE-14: N_a=I, M_a=I, τ=0, a_u[k]=[0.02·P_ref2, -0.015·P_ref3]
      IEEE-59: N_a=I, M_a=I, τ=0, a_u[k]=[0.015·P_ref1, -0.010·P_ref3]

    For other systems, we generalize to first 2 generators with similar scaling.
    """

    def __init__(self, bus_count=14, injection_factors=None, target_gen_indices=None):
        super().__init__("FDIA")
        self.bus_count = bus_count

        # Configure per-system attack parameters from Table 5
        if injection_factors is not None and target_gen_indices is not None:
            self.injection_factors = injection_factors
            self.target_gen_indices = target_gen_indices
        else:
            self._configure_default(bus_count)

    def _configure_default(self, bus_count):
        """Default configurations matching Table 5."""
        if bus_count == 14:
            # Targets: generators at bus 1 & 3 → gen indices 0 & 1
            self.target_gen_indices = [0, 1]
            self.injection_factors = [0.02, -0.015]
        elif bus_count == 57 or bus_count == 59:
            # IEEE-59: generators at bus 1 & 3
            self.target_gen_indices = [0, 1]
            self.injection_factors = [0.015, -0.010]
        elif bus_count == 39:
            self.target_gen_indices = [0, 1]
            self.injection_factors = [0.02, -0.015]
        elif bus_count == 118:
            self.target_gen_indices = [0, 1, 2]
            self.injection_factors = [0.015, -0.010, 0.012]
        elif bus_count == 300:
            self.target_gen_indices = [0, 1, 2, 3]
            self.injection_factors = [0.015, -0.010, 0.012, -0.008]
        else:
            self.target_gen_indices = [0]
            self.injection_factors = [0.02]

    def apply(self, net, step, meta):
        """
        Apply FDIA: a_u[k] = factor * P_ref_i for each targeted generator.
        M_a = I (identity), N_a = I, τ = 0.
        """
        injected = {}
        for gen_idx, factor in zip(self.target_gen_indices, self.injection_factors):
            if gen_idx < len(net.ext_grid):
                # External grid generator
                if hasattr(net, 'res_ext_grid') and len(net.res_ext_grid) > gen_idx:
                    p_ref = net.res_ext_grid.p_mw.iloc[gen_idx]
                else:
                    p_ref = 100.0
                injection = factor * p_ref
                # Modify the power reference (simulated via load perturbation)
                # In pandapower, ext_grid is slack - we inject via gen/load
                if len(net.load) > 0:
                    target_load = gen_idx % len(net.load)
                    net.load.p_mw.iloc[target_load] += injection
                    injected[f"ext_grid_{gen_idx}"] = injection
            else:
                g_idx = gen_idx - len(net.ext_grid)
                if g_idx < len(net.gen):
                    p_ref = net.gen.p_mw.iloc[g_idx]
                    injection = factor * p_ref
                    net.gen.p_mw.iloc[g_idx] += injection
                    injected[f"gen_{g_idx}"] = injection

        return {"attack": "FDIA", "active": True, "injected": injected, "step": step}


class MaDIoTAttack(BaseAttack):
    """
    MaD IoT Attack [33].
    Toggles high-wattage IoT loads on/off synchronously,
    inducing demand oscillations.

    From Table 5 (IEEE-39):
      N_a = I2, M_a = I2, τ = 0
      a_u[k] = [0.02·P_ref18, 0.015·P_ref21]
      Targets: Loads at buses 18 & 21

    For other systems we adapt to equivalent high-load buses.
    """

    def __init__(self, bus_count=39, injection_factors=None, target_load_indices=None):
        super().__init__("MaD_IoT")
        self.bus_count = bus_count
        self.oscillation_period = 20  # steps for on/off cycle

        if injection_factors is not None and target_load_indices is not None:
            self.injection_factors = injection_factors
            self.target_load_indices = target_load_indices
        else:
            self._configure_default(bus_count)

    def _configure_default(self, bus_count):
        if bus_count == 39:
            # Loads at buses 18 & 21 (map to load table indices)
            self.target_load_indices = [0, 1]  # first two loads
            self.injection_factors = [0.02, 0.015]
        elif bus_count == 14:
            self.target_load_indices = [0, 1]
            self.injection_factors = [0.02, 0.015]
        elif bus_count == 57:
            self.target_load_indices = [0, 1, 2]
            self.injection_factors = [0.02, 0.015, 0.01]
        elif bus_count == 118:
            self.target_load_indices = [0, 1, 2, 3]
            self.injection_factors = [0.02, 0.015, 0.01, 0.012]
        elif bus_count == 300:
            self.target_load_indices = [0, 1, 2, 3, 4]
            self.injection_factors = [0.02, 0.015, 0.01, 0.012, 0.008]
        else:
            self.target_load_indices = [0]
            self.injection_factors = [0.02]

    def apply(self, net, step, meta):
        """Toggle loads synchronously with demand oscillations."""
        injected = {}
        # Oscillating on/off pattern
        phase = np.sin(2 * np.pi * step / self.oscillation_period)
        toggle = 1.0 if phase > 0 else -1.0

        for load_idx, factor in zip(self.target_load_indices, self.injection_factors):
            if load_idx < len(net.load):
                p_load = net.load.p_mw.iloc[load_idx]
                injection = toggle * factor * abs(p_load)
                net.load.p_mw.iloc[load_idx] += injection
                injected[f"load_{load_idx}"] = injection

        return {"attack": "MaD_IoT", "active": True, "injected": injected, "step": step}


class MaDIoT2Attack(BaseAttack):
    """
    MaD IoT 2.0 [31].
    Identifies vulnerable buses via modal analysis,
    then performs targeted MaD IoT attacks.

    From Table 5 (IEEE-39):
      N_a = [1], M_a = [1], τ = 0
      a_u[k] = [0.005·P_ref26]
      Target: Load at bus 26
    """

    def __init__(self, bus_count=39, injection_factor=0.005, target_load_index=None):
        super().__init__("MaD_IoT_2.0")
        self.bus_count = bus_count
        self.injection_factor = injection_factor
        self.oscillation_period = 15

        if target_load_index is not None:
            self.target_load_index = target_load_index
        else:
            self._configure_default(bus_count)

    def _configure_default(self, bus_count):
        if bus_count == 39:
            self.target_load_index = 2  # Load near bus 26
            self.injection_factor = 0.005
        elif bus_count == 14:
            self.target_load_index = 0
            self.injection_factor = 0.005
        elif bus_count == 57:
            self.target_load_index = 3
            self.injection_factor = 0.005
        elif bus_count == 118:
            self.target_load_index = 5
            self.injection_factor = 0.004
        elif bus_count == 300:
            self.target_load_index = 8
            self.injection_factor = 0.003
        else:
            self.target_load_index = 0
            self.injection_factor = 0.005

    def apply(self, net, step, meta):
        """Targeted oscillation on vulnerable bus."""
        injected = {}
        phase = np.sin(2 * np.pi * step / self.oscillation_period)
        toggle = 1.0 if phase > 0 else -1.0

        idx = self.target_load_index
        if idx < len(net.load):
            p_load = net.load.p_mw.iloc[idx]
            injection = toggle * self.injection_factor * abs(p_load)
            net.load.p_mw.iloc[idx] += injection
            injected[f"load_{idx}"] = injection

        return {"attack": "MaD_IoT_2.0", "active": True, "injected": injected, "step": step}


class CBTAttack(BaseAttack):
    """
    Circuit Breaker Tampering [32].
    Manipulates circuit breaker switching, abruptly altering
    connected loads and destabilizing AGC.

    From Table 5 (IEEE-59):
      N_a = [1], M_a = [1]
      a_u[k] = [-P_ref7]
      Target: Breaker at bus 7

    Effect: Suddenly disconnect load, causing power imbalance.
    """

    def __init__(self, bus_count=57, target_load_indices=None):
        super().__init__("CBT")
        self.bus_count = bus_count
        self.tampered = False

        if target_load_indices is not None:
            self.target_load_indices = target_load_indices
        else:
            self._configure_default(bus_count)

    def _configure_default(self, bus_count):
        if bus_count in [57, 59]:
            self.target_load_indices = [0]  # Breaker at bus 7
        elif bus_count == 14:
            self.target_load_indices = [0]
        elif bus_count == 39:
            self.target_load_indices = [0, 1]
        elif bus_count == 118:
            self.target_load_indices = [0, 1, 2]
        elif bus_count == 300:
            self.target_load_indices = [0, 1, 2, 3]
        else:
            self.target_load_indices = [0]

    def apply(self, net, step, meta):
        """Tamper with circuit breakers — abruptly disconnect loads."""
        injected = {}

        # CBT trips breakers at attack start, causing sudden load loss
        if not self.tampered:
            for idx in self.target_load_indices:
                if idx < len(net.load):
                    p_before = net.load.p_mw.iloc[idx]
                    # Disconnect load completely (a_u[k] = -P_ref)
                    net.load.p_mw.iloc[idx] = 0.0
                    net.load.q_mvar.iloc[idx] = 0.0
                    injected[f"breaker_{idx}"] = -p_before
            self.tampered = True
        else:
            # Periodically toggle breakers for oscillation
            if step % 30 == 0:
                for idx in self.target_load_indices:
                    if idx < len(net.load):
                        net.load.p_mw.iloc[idx] = 0.0
                        net.load.q_mvar.iloc[idx] = 0.0
                        injected[f"breaker_{idx}"] = 0.0

        return {"attack": "CBT", "active": True, "injected": injected, "step": step}


class CVCAttack(BaseAttack):
    """
    Coordinated Voltage Control Attack.
    Manipulates generator field voltages (v_fi).

    From Table 5:
      IEEE-14: N_a=I, M_a=I, τ=0, a_u[k]=[0.05·v_f1, 0.03·v_f6]
      IEEE-59: N_a=I, M_a=I, τ=0, a_u[k]=[0.04·v_f1, 0.03·v_f2]
    """

    def __init__(self, bus_count=14, injection_factors=None, target_gen_indices=None):
        super().__init__("CVC")
        self.bus_count = bus_count

        if injection_factors is not None and target_gen_indices is not None:
            self.injection_factors = injection_factors
            self.target_gen_indices = target_gen_indices
        else:
            self._configure_default(bus_count)

    def _configure_default(self, bus_count):
        if bus_count == 14:
            self.target_gen_indices = [0, 1]
            self.injection_factors = [0.05, 0.03]
        elif bus_count in [57, 59]:
            self.target_gen_indices = [0, 1]
            self.injection_factors = [0.04, 0.03]
        elif bus_count == 39:
            self.target_gen_indices = [0, 1]
            self.injection_factors = [0.04, 0.03]
        elif bus_count == 118:
            self.target_gen_indices = [0, 1, 2]
            self.injection_factors = [0.04, 0.03, 0.02]
        elif bus_count == 300:
            self.target_gen_indices = [0, 1, 2, 3]
            self.injection_factors = [0.04, 0.03, 0.02, 0.015]
        else:
            self.target_gen_indices = [0]
            self.injection_factors = [0.05]

    def apply(self, net, step, meta):
        """Manipulate generator voltage setpoints."""
        injected = {}
        for gen_idx, factor in zip(self.target_gen_indices, self.injection_factors):
            if gen_idx < len(net.ext_grid):
                # Modify voltage setpoint of ext_grid
                current_vm = net.ext_grid.vm_pu.iloc[gen_idx]
                injection = factor * current_vm
                net.ext_grid.vm_pu.iloc[gen_idx] += injection
                injected[f"ext_grid_vm_{gen_idx}"] = injection
            else:
                g_idx = gen_idx - len(net.ext_grid)
                if g_idx < len(net.gen) and 'vm_pu' in net.gen.columns:
                    current_vm = net.gen.vm_pu.iloc[g_idx]
                    injection = factor * current_vm
                    net.gen.vm_pu.iloc[g_idx] += injection
                    injected[f"gen_vm_{g_idx}"] = injection

        return {"attack": "CVC", "active": True, "injected": injected, "step": step}


class ReplayAttack(BaseAttack):
    """
    Replay Attack [15].
    Replays old generator reference power values with delay τ.

    From Table 5:
      IEEE-14: N_a=[1], M_a=[1], a_u=[0], τ=120s → target bus 2 gen
      IEEE-59: N_a=[1], M_a=[1], a_u=[0], τ=180s → target bus 3 gen
    """

    def __init__(self, bus_count=14, replay_delay=None, target_gen_index=None):
        super().__init__("Replay")
        self.bus_count = bus_count
        self.history = []

        if replay_delay is not None and target_gen_index is not None:
            self.replay_delay = replay_delay
            self.target_gen_index = target_gen_index
        else:
            self._configure_default(bus_count)

    def _configure_default(self, bus_count):
        if bus_count == 14:
            self.target_gen_index = 1  # generator at bus 2
            self.replay_delay = 120    # τ = 120 steps (120s at 0.1s/step = 1200 steps, scaled)
        elif bus_count in [57, 59]:
            self.target_gen_index = 1  # generator at bus 3
            self.replay_delay = 180
        elif bus_count == 39:
            self.target_gen_index = 0
            self.replay_delay = 100
        elif bus_count == 118:
            self.target_gen_index = 1
            self.replay_delay = 150
        elif bus_count == 300:
            self.target_gen_index = 1
            self.replay_delay = 200
        else:
            self.target_gen_index = 0
            self.replay_delay = 120

    def apply(self, net, step, meta):
        """Replay old P_ref value from τ steps ago."""
        injected = {}
        gen_idx = self.target_gen_index

        # Record current value
        if gen_idx < len(net.ext_grid):
            if hasattr(net, 'res_ext_grid') and len(net.res_ext_grid) > gen_idx:
                current_val = net.res_ext_grid.p_mw.iloc[gen_idx]
            else:
                current_val = 100.0
        else:
            g_idx = gen_idx - len(net.ext_grid)
            if g_idx < len(net.gen):
                current_val = net.gen.p_mw.iloc[g_idx]
            else:
                current_val = 50.0

        self.history.append(current_val)

        # Replay old value if enough history
        delay = min(self.replay_delay, len(self.history) - 1)
        if delay > 0 and len(self.history) > delay:
            old_val = self.history[-delay - 1]
            if gen_idx < len(net.ext_grid):
                # For ext_grid (slack bus), modify connected loads
                if len(net.load) > 0:
                    diff = old_val - current_val
                    target_load = gen_idx % len(net.load)
                    net.load.p_mw.iloc[target_load] += diff * 0.1
                    injected[f"replay_ext_{gen_idx}"] = diff * 0.1
            else:
                g_idx = gen_idx - len(net.ext_grid)
                if g_idx < len(net.gen):
                    net.gen.p_mw.iloc[g_idx] = old_val
                    injected[f"replay_gen_{g_idx}"] = old_val - current_val

        return {"attack": "Replay", "active": True, "injected": injected, "step": step}


class ScalingAttack(BaseAttack):
    """
    Scaling Attack [27].
    Scales transmission line measurements.

    From Table 5 (IEEE-39):
      M_a = diag(0.95, 1.10, 0.98)
      N_a = 0, a_u = [0], τ = 0
      Targets: Lines between buses 12&19, 19&27, 30&37
    """

    def __init__(self, bus_count=39, scaling_factors=None, target_line_indices=None):
        super().__init__("Scaling")
        self.bus_count = bus_count

        if scaling_factors is not None and target_line_indices is not None:
            self.scaling_factors = scaling_factors
            self.target_line_indices = target_line_indices
        else:
            self._configure_default(bus_count)

    def _configure_default(self, bus_count):
        if bus_count == 39:
            self.target_line_indices = [0, 1, 2]  # first 3 lines
            self.scaling_factors = [0.95, 1.10, 0.98]
        elif bus_count == 14:
            self.target_line_indices = [0, 1]
            self.scaling_factors = [0.95, 1.05]
        elif bus_count == 57:
            self.target_line_indices = [0, 1, 2, 3]
            self.scaling_factors = [0.95, 1.10, 0.98, 1.05]
        elif bus_count == 118:
            self.target_line_indices = [0, 1, 2, 3, 4]
            self.scaling_factors = [0.95, 1.10, 0.98, 1.05, 0.97]
        elif bus_count == 300:
            self.target_line_indices = [0, 1, 2, 3, 4, 5]
            self.scaling_factors = [0.95, 1.10, 0.98, 1.05, 0.97, 1.08]
        else:
            self.target_line_indices = [0]
            self.scaling_factors = [0.95]

    def apply(self, net, step, meta):
        """Scale transmission line impedances/ratings."""
        injected = {}
        for line_idx, factor in zip(self.target_line_indices, self.scaling_factors):
            if line_idx < len(net.line):
                # Scale max_i_ka (thermal rating) - affects power flow limits
                original = net.line.max_i_ka.iloc[line_idx]
                net.line.max_i_ka.iloc[line_idx] = original * factor
                # Also slightly modify impedance to affect power flow
                net.line.r_ohm_per_km.iloc[line_idx] *= (2.0 - factor)
                injected[f"line_{line_idx}"] = factor

        return {"attack": "Scaling", "active": True, "injected": injected, "step": step}


# ─── Attack Factory ───

# n_loads per IEEE bus system (number of load buses)
_N_LOADS_MAP = {14: 11, 39: 19, 57: 42, 118: 99, 300: 231}


def get_attack_fn(attack_name, bus_count, **kwargs):
    """
    Create attack function matching paper's specifications.

    Args:
        attack_name: One of 'FDIA', 'CVC', 'Replay', 'Scaling',
                     'MaD_IoT', 'MaD_IoT_2.0', 'CBT', 'GAN_Grid'
        bus_count: IEEE bus system size
    Returns:
        Callable attack object: fn(net, step, meta) -> attack_info
    """
    # GAN_Grid needs different constructor — handle before the dict
    if attack_name == "GAN_Grid":
        from attacks.gan_attack import GANGridAttack
        n_loads = _N_LOADS_MAP.get(bus_count, max(1, bus_count // 10))
        # obs_dim placeholder (32); discriminator not used in random/pre-train mode
        return GANGridAttack(n_loads=n_loads, obs_dim=32, n_epochs=20,
                             max_perturbation=0.05, **kwargs)

    attacks = {
        "FDIA":        FDIAttack,
        "MaD_IoT":     MaDIoTAttack,
        "MaD_IoT_2.0": MaDIoT2Attack,
        "CBT":         CBTAttack,
        "CVC":         CVCAttack,
        "Replay":      ReplayAttack,
        "Scaling":     ScalingAttack,
    }

    all_names = list(attacks.keys()) + ["GAN_Grid"]
    if attack_name not in attacks:
        raise ValueError(f"Unknown attack: {attack_name}. Choose from {all_names}")

    return attacks[attack_name](bus_count=bus_count, **kwargs)


def get_all_attacks(bus_count):
    """Get all 8 paper attacks configured for a given bus system."""
    attack_names = ["FDIA", "CVC", "Replay", "Scaling",
                    "MaD_IoT", "MaD_IoT_2.0", "CBT", "GAN_Grid"]
    return {name: get_attack_fn(name, bus_count) for name in attack_names}


def get_combined_attack_fn(bus_count, attack_names=None):
    """Create a combined attack function that applies multiple attacks."""
    if attack_names is None:
        attack_names = ["FDIA", "MaD_IoT", "CBT"]

    attacks = [get_attack_fn(name, bus_count) for name in attack_names]

    def combined_attack(net, step, meta):
        all_info = {}
        for attack in attacks:
            info = attack(net, step, meta)
            all_info[attack.name] = info
        return all_info

    return combined_attack
