"""Credit-assignment gain of the untrained RNN against delay: the nonlinear
counterpart of (1 - d2)^k in the analytical model (Fig. 4A).

For each network (seed x radius, same grid and settled start as the lag sweep)
we run delayed-XOR trials of length 1 + K_MAX + 1 from the 5,000-step resting
state, with task input (cue A at t=1, cue B at t=5, timing pulses, noise sd 0.06).
The gain at delay k is the norm of the sensitivity of the state k steps after
cue A to the cue A input:

    g(k) = || J_{1+k} ... J_2  diag(1 - h_1^2) U[:, cue A] ||,   J_t = diag(1 - h_t^2) W

This is the factor backpropagation through time multiplies the readout error by
when it assigns credit to cue A. g(k) is averaged in log over trials and
normalised by g(0), so every curve starts at 1 as in Fig. 4A.

Writes data/credit_gain.json.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rnn_criticality_sim as sim  # noqa: E402
from run_supercritical import MIN_VAR, OUT, SETTLE_STEPS, resting_state  # noqa: E402
from run_lag_sweep import RADII_ALL, SEEDS  # noqa: E402

K_MAX = 60
TRIALS = 64
NOISE_SD = 0.06


def trial_inputs(seed, radius):
    rng = np.random.default_rng(seed * 7_919 + int(round(radius * 1000)))
    steps = 1 + K_MAX + 1
    x = rng.normal(0, NOISE_SD, (TRIALS, steps, 3))
    cues = rng.choice([-1.0, 1.0], size=(TRIALS, 2))
    x[:, sim.CUE_TIMES[0], 0] += cues[:, 0]
    x[:, sim.CUE_TIMES[1], 1] += cues[:, 1]
    x[:, sim.CUE_TIMES[0], 2] = 1
    x[:, sim.CUE_TIMES[1], 2] = 1
    return x


def run_net(args):
    seed, radius = args
    torch.set_num_threads(1)
    base = sim.initial_weights(seed)
    rng = np.random.default_rng(seed + 20_000)          # same baseline input as the lag sweep
    random_input = rng.normal(0, sim.RANDOM_INPUT_SD, (sim.BASELINE_STEPS, 3)).astype('float32')
    recurrent = base[0] * np.float32(radius)
    states = sim.baseline_activity(recurrent, base[1], random_input)
    m = states.mean(axis=1)
    var = float(np.var(m)) if np.isfinite(m).all() else np.nan
    d2 = sim.ar_d2(m)[0] if np.isfinite(var) and var >= MIN_VAR else np.nan
    h0, _, _ = resting_state(recurrent, states[-1])

    W = recurrent.astype(float)
    U = base[1].astype(float)
    x = trial_inputs(seed, radius)
    t_cue = sim.CUE_TIMES[0]
    log_g = np.empty((TRIALS, K_MAX + 1))
    for i in range(TRIALS):
        h = np.asarray(h0, float)
        for t in range(t_cue):                            # steps before cue A
            h = np.tanh(W @ h + U @ x[i, t])
        h = np.tanh(W @ h + U @ x[i, t_cue])
        g = (1 - h ** 2) * U[:, 0]                        # d h_1 / d x_1[cue A]
        log_g[i, 0] = np.log(np.linalg.norm(g))
        for k in range(1, K_MAX + 1):
            h = np.tanh(W @ h + U @ x[i, t_cue + k])
            g = (1 - h ** 2) * (W @ g)
            log_g[i, k] = np.log(max(np.linalg.norm(g), 1e-300))
    mean_log = log_g.mean(axis=0)
    return {'seed': int(seed), 'radius': float(radius), 'd2': float(d2),
            'log_gain0': float(mean_log[0]),
            'log_gain_norm': [round(float(v), 5) for v in mean_log - mean_log[0]],
            'rest_abs_mean': float(np.abs(h0).mean())}


def main(workers=8):
    jobs = [(s, float(r)) for s in SEEDS for r in RADII_ALL]
    with Pool(workers) as pool:
        recs = pool.map(run_net, jobs)
    out = OUT / 'credit_gain.json'
    out.write_text(json.dumps({'settings': {'k_max': K_MAX, 'trials': TRIALS, 'noise_sd': NOISE_SD,
                                            'settle_steps': SETTLE_STEPS, 'cue_times': list(sim.CUE_TIMES),
                                            'radii': [float(r) for r in RADII_ALL], 'seeds': list(SEEDS)},
                               'records': recs}))
    print(f'wrote {out} ({len(recs)} networks)')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
