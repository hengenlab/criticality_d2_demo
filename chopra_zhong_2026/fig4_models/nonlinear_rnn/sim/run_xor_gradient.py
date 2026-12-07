"""Task gradient of the untrained RNN against delay: the XOR credit reaching cue A.

For each network (seed x radius, same grid, weights, readout and 5,000-step
settled start as the lag sweep) and each trial length T = 8 ... 62, the loss is
the training cross-entropy averaged exactly over the four cue combinations
(A, B in {-1, +1}) with input noise set to zero, so there is no sampling floor.
Recorded per T, in float64:

    grad_UA = || dL / dU[:, cue A] ||   credit to the cue-A input weights (only step 1 carries cue A)
    grad_W  = || dL / dW ||             gradient on the recurrent weights (all steps)

The error at the readout carries the XOR label (A*B), so the first-order credit
to cue A cancels across the four trials; what remains is the part of the
Jacobian product that depends on both cues. Delay from cue A to readout: k* = T - 2.

Writes data/xor_gradient.json.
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

LAGS = np.arange(8, 63)
CUES = np.array([[a, b] for a in (-1.0, 1.0) for b in (-1.0, 1.0)])


def inputs(T):
    x = np.zeros((4, T, 3))
    x[:, sim.CUE_TIMES[0], 0] = CUES[:, 0]
    x[:, sim.CUE_TIMES[1], 1] = CUES[:, 1]
    x[:, sim.CUE_TIMES[0], 2] = 1
    x[:, sim.CUE_TIMES[1], 2] = 1
    y = (CUES[:, 0] != CUES[:, 1]).astype('int64')
    return torch.from_numpy(x), torch.from_numpy(y)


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

    W0 = torch.from_numpy(recurrent.astype(float))
    U0 = torch.from_numpy(base[1].astype(float))
    V = torch.from_numpy(base[2].astype(float))
    h_init = torch.from_numpy(np.asarray(h0, float))
    g_ua, g_w, loss0 = [], [], []
    for T in LAGS:
        W = W0.clone().requires_grad_(True)
        U = U0.clone().requires_grad_(True)
        x, y = inputs(int(T))
        h = h_init.expand(4, -1)
        for t in range(int(T)):
            h = torch.tanh(h @ W.T + x[:, t] @ U.T)
        loss = torch.nn.functional.cross_entropy(h @ V.T, y)
        loss.backward()
        g_ua.append(float(U.grad[:, 0].norm()))
        g_w.append(float(W.grad.norm()))
        loss0.append(float(loss))
    return {'seed': int(seed), 'radius': float(radius), 'd2': float(d2),
            'grad_UA': g_ua, 'grad_W': g_w, 'loss0': loss0}


def main(workers=8):
    jobs = [(s, float(r)) for s in SEEDS for r in RADII_ALL]
    with Pool(workers) as pool:
        recs = pool.map(run_net, jobs)
    out = OUT / 'xor_gradient.json'
    out.write_text(json.dumps({'settings': {'lags': [int(l) for l in LAGS], 'k_star': [int(l) - 2 for l in LAGS],
                                            'noise_sd': 0.0, 'trials': 'exact over 4 cue combinations',
                                            'settle_steps': SETTLE_STEPS, 'cue_times': list(sim.CUE_TIMES),
                                            'radii': [float(r) for r in RADII_ALL], 'seeds': list(SEEDS)},
                               'records': recs}))
    print(f'wrote {out} ({len(recs)} networks)')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
