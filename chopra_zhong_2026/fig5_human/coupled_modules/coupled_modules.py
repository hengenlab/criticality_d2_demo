"""Two coupled branching networks (Fig. 5K): can two connected modules hold different d2?

Two modules, A and B, of 1,000 probabilistic branching units each. Every unit has two sets of DEGREE inputs:
one drawn from its own module, one drawn from the whole network (no self-connections; the two sets may share
units, whose weights then add). Weights are uniform in [0.01, 1) and normalized to sum to one within each set.
The coupling alpha mixes the two sets,

    W = gain * [(1 - alpha) * own-module set + alpha * whole-network set],

so each unit's total incoming weight is its module's gain whatever alpha is: 0.90 in A, 0.99 in B, the spectral
radii of the two modules when disconnected. alpha = 0 leaves the modules disconnected; at alpha = 1 the
connections ignore module labels and about half of the weight crosses between modules.

A unit fires at step t + 1 with probability min(1, ETA + (1 - ETA) * sum_j W_ij z_j(t)). d2 (AR order 5) is
computed on each module's spike count in 20-step bins, while both modules run together.

Run from this folder:  python coupled_modules.py
Writes metrics.csv (one row per network, coupling and trial). About 35 min on 8 cores.
"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import solve_toeplitz
from scipy.sparse.linalg import eigs

MODULE_SIZE = 1000          # units per module
DEGREE = 40                 # inputs per unit in each of the two sets
GAINS = (0.90, 0.99)        # total incoming weight per unit in module A and module B
ETA = 1e-4                  # spontaneous firing probability
BURN_IN = 5000              # steps discarded at the start of each trial
STEPS = 60000               # steps recorded per trial
BIN = 20                    # steps per bin
AR_ORDER = 5
N_NETWORKS = 5
N_TRIALS = 10
SEED = 14026

# The couplings simulated: 0 to 1 in steps of 0.1 (0% to 50% of the weight crossing, in steps of 5%), then six
# weak couplings (0.25% to 4% crossing). Trial k at position i of this list uses random stream i * N_TRIALS + k
# of its network, so the order of the list is part of the result and is kept as it is.
ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
          0.005, 0.01, 0.02, 0.04, 0.06, 0.08)

HERE = os.path.dirname(os.path.abspath(__file__))


def input_sets(rng):
    """The own-module and whole-network input sets, as row-normalized sparse matrices W[post, pre]."""
    n_units = 2 * MODULE_SIZE
    matrices = []
    for own_module in (True, False):
        rows, columns, weights = [], [], []
        for unit in range(n_units):
            if own_module:
                first = (unit // MODULE_SIZE) * MODULE_SIZE
                pool = np.arange(first, first + MODULE_SIZE)
            else:
                pool = np.arange(n_units)
            pool = pool[pool != unit]
            columns.extend(rng.choice(pool, DEGREE, replace=False))
            w = rng.uniform(0.01, 1, DEGREE)
            weights.extend(w / w.sum())
            rows.extend([unit] * DEGREE)
        matrices.append(sparse.csr_matrix((weights, (rows, columns)), shape=(n_units, n_units)))
    return matrices


def coupled_weights(own, whole, alpha):
    gain = np.repeat(GAINS, MODULE_SIZE)
    w = (sparse.diags(gain) @ ((1 - alpha) * own + alpha * whole)).tocsr()
    w.eliminate_zeros()
    return w


def spectral_radius(w):
    return float(abs(eigs(w, k=1, which='LM', return_eigenvectors=False, v0=np.ones(w.shape[0]), tol=1e-9)[0]))


def simulate(w, rng):
    """Spike counts of module A and module B in each bin (two rows)."""
    n_units = w.shape[0]
    counts = np.zeros((2, STEPS // BIN), dtype=np.int64)
    state = rng.random(n_units) < ETA
    for t in range(BURN_IN + STEPS):
        probability = ETA + (1 - ETA) * (w @ state.astype(float))
        state = rng.random(n_units) < np.clip(probability, 0, 1)
        if t >= BURN_IN:
            b = (t - BURN_IN) // BIN
            counts[0, b] += state[:MODULE_SIZE].sum()
            counts[1, b] += state[MODULE_SIZE:].sum()
    return counts


def d2(signal, order=AR_ORDER):
    """(1 - sum of the AR coefficients) / sqrt(order), AR fit by Yule-Walker."""
    x = np.asarray(signal, dtype=float)
    x = x - x.mean()
    cov = np.array([x[:len(x) - k] @ x[k:] / len(x) for k in range(order + 1)])
    if cov[0] <= 0:
        return np.nan
    coefficients = solve_toeplitz(cov[:-1], cov[1:])
    return float((1 - coefficients.sum()) / np.sqrt(order))


def run_one(task):
    """All trials of one network at one coupling."""
    network, position = task
    alpha = ALPHAS[position]
    # three child streams per network: connections, (not used), trials
    graph_seed, _, trial_seed = np.random.SeedSequence(SEED).spawn(N_NETWORKS)[network].spawn(3)
    streams = trial_seed.spawn(len(ALPHAS) * N_TRIALS)
    own, whole = input_sets(np.random.default_rng(graph_seed))
    w = coupled_weights(own, whole, alpha)
    n = MODULE_SIZE
    cross_weight = (w[:n, n:].sum() + w[n:, :n].sum()) / w.sum()
    radius = spectral_radius(w)
    rows = []
    for trial in range(N_TRIALS):
        counts = simulate(w, np.random.default_rng(streams[position * N_TRIALS + trial]))
        a, b = counts
        if a.std() > 0 and b.std() > 0:
            correlation = float(np.corrcoef(a, b)[0, 1])
        else:
            correlation = np.nan
        rows.append(dict(network=network, trial=trial, alpha=alpha, cross_weight_fraction=float(cross_weight),
                         global_radius=radius, d2_A=d2(a), d2_B=d2(b), correlation_AB=correlation,
                         rate_A=a.sum() / (n * STEPS), rate_B=b.sum() / (n * STEPS)))
    return rows


if __name__ == '__main__':
    start = time.time()
    tasks = []
    for network in range(N_NETWORKS):
        for position in range(len(ALPHAS)):
            tasks.append((network, position))
    rows = []
    with Pool(min(8, os.cpu_count())) as pool:
        for done, result in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.extend(result)
            print(f'{done}/{len(tasks)} network x coupling done ({(time.time() - start) / 60:.1f} min)', flush=True)
    table = pd.DataFrame(rows).sort_values(['alpha', 'network', 'trial'])
    table.to_csv(os.path.join(HERE, 'metrics.csv'), index=False)
    print(f'{len(table)} simulations -> metrics.csv in {(time.time() - start) / 60:.1f} min')
