"""
IEEE Bus System loader using pandapower.
Provides IEEE 14, 39, 57, 118, and 300 bus test cases.
"""
import pandapower as pp
import pandapower.networks as pn
import numpy as np


def get_ieee_case(bus_count: int):
    """Load IEEE test case and return network + metadata."""
    loaders = {
        14:  pn.case14,
        39:  pn.case39,
        57:  pn.case57,
        118: pn.case118,
        300: pn.case300,
    }
    if bus_count not in loaders:
        raise ValueError(f"Unsupported IEEE case: {bus_count}")

    net = loaders[bus_count]()
    try:
        pp.runpp(net, algorithm='nr', max_iteration=100)
    except Exception:
        pp.runpp(net, algorithm='bfsw', max_iteration=100)

    n_bus = len(net.bus)
    n_gen = len(net.gen) + len(net.ext_grid)
    n_load = len(net.load)
    n_line = len(net.line) + len(net.trafo)

    # Circuit breakers = loads that can be shed
    n_cb = n_load
    # Generator reference adjustments (OFGT + UFGT)
    # Discrete steps: {0, 10, 20, ..., G_total_per_gen}
    gen_p = get_total_generation(net)
    total_G = gen_p.sum() if len(gen_p) > 0 else 100.0
    total_D = get_total_demand(net)

    # Observation: Δf, P_ij (line flows), v_ti (gen voltages), ||r||_p, Th
    n_line_flows = len(net.line) + len(net.trafo)
    n_gen_voltages = n_gen
    # obs = [Δf, P_ij_1..n_line, v_t1..v_tn_gen, ||r||_p, Th]
    obs_dim = 1 + n_line_flows + n_gen_voltages + 2

    metadata = {
        "bus_count": bus_count,
        "n_bus": n_bus,
        "n_gen": n_gen,
        "n_load": n_load,
        "n_line": n_line,
        "n_cb": n_cb,
        "obs_dim": obs_dim,
        "total_G": total_G,
        "total_D": total_D,
    }
    return net, metadata


def get_base_loading(net):
    """Get base load P and Q values."""
    return net.load.p_mw.values.copy(), net.load.q_mvar.values.copy()


def get_total_generation(net):
    """Get all generator active power outputs."""
    gen_p = net.gen.p_mw.values.copy() if len(net.gen) > 0 else np.array([])
    ext_p = np.array([])
    if hasattr(net, 'res_ext_grid') and len(net.res_ext_grid) > 0:
        ext_p = net.res_ext_grid.p_mw.values.copy()
    elif len(net.ext_grid) > 0:
        ext_p = np.full(len(net.ext_grid), 100.0)
    return np.concatenate([ext_p, gen_p])


def get_total_demand(net):
    """Get total active power demand."""
    return net.load.p_mw.values.sum()


def get_gen_buses(net):
    """Get bus indices for all generators."""
    ext_buses = net.ext_grid.bus.values.tolist()
    gen_buses = net.gen.bus.values.tolist() if len(net.gen) > 0 else []
    return ext_buses + gen_buses


def get_load_buses(net):
    """Get bus indices for all loads."""
    return net.load.bus.values.tolist()


def get_gen_limits(net):
    """Get min/max generation limits."""
    gen_min = []
    gen_max = []
    for idx in range(len(net.ext_grid)):
        gen_min.append(0.0)
        gen_max.append(500.0)
    for idx in range(len(net.gen)):
        gmin = net.gen.min_p_mw.iloc[idx] if 'min_p_mw' in net.gen.columns and not np.isnan(net.gen.min_p_mw.iloc[idx]) else 0.0
        gmax = net.gen.max_p_mw.iloc[idx] if 'max_p_mw' in net.gen.columns and not np.isnan(net.gen.max_p_mw.iloc[idx]) else net.gen.p_mw.iloc[idx] * 2.0
        gen_min.append(gmin)
        gen_max.append(max(gmax, gmin + 1.0))
    return np.array(gen_min), np.array(gen_max)
