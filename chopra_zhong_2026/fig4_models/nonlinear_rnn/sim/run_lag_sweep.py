"""Lag sweep (task length T x spectral radius) with the settled-state trial start.

Same networks, baseline d2, 5,000-step resting-state start and training code as
run_supercritical.py (mode both_rest5000); only the sequence length T changes.
Cue times stay at t=1 and t=5, so the credit-assignment horizon is k = T - 2.
Baseline d2, susceptibility and the resting state do not depend on T, so they
are computed once per (network, radius) and reused for every lag.

Records stream to data/lag_sweep_settle5000_epochs{EPOCHS}.jsonl as they finish
(a restart skips (seed, radius) pairs already complete), then are collected
into a .json with the settings.
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rnn_criticality_sim as sim  # noqa: E402
from run_supercritical import (EPOCHS, FREEZE, MIN_VAR, OUT, SETTLE_STEPS,  # noqa: E402
                               resting_state, train_guarded)

RADII = np.round(np.arange(0.5, 1.5001, 0.05), 3)
# 'fill' mode: the in-between radii (0.525 ... 1.475), so the two runs together give a 0.025-step grid
RADII_FILL = np.round(np.arange(0.525, 1.4751, 0.05), 3)
# 'oddlags' mode: lags 9, 11, ..., 49 at all 41 radii, so the three runs together cover every lag 8-50
RADII_ALL = np.round(np.arange(0.5, 1.5001, 0.025), 3)
LAGS_ODD = np.arange(9, 50, 2)
LAGS = np.arange(8, 51, 2)
SEEDS = tuple(range(1, 11))
NAME = f'lag_sweep_settle{SETTLE_STEPS}_epochs{EPOCHS}'


def run_pair(args):
    seed, radius, lags = args
    torch.set_num_threads(1)
    base = sim.initial_weights(seed)
    rng = np.random.default_rng(seed + 20_000)
    random_input = rng.normal(0, sim.RANDOM_INPUT_SD, (sim.BASELINE_STEPS, 3)).astype('float32')
    recurrent = base[0] * np.float32(radius)
    actual = float(np.max(np.abs(np.linalg.eigvals(recurrent))))
    assert abs(actual - radius) < 1e-4, (actual, radius)
    states = sim.baseline_activity(recurrent, base[1], random_input)
    m = states.mean(axis=1)
    var = float(np.var(m)) if np.isfinite(m).all() else np.nan
    flag = None
    if not np.isfinite(var) or var < MIN_VAR:
        d2, phi, flag = np.nan, np.full(sim.AR_ORDER, np.nan), 'baseline trace constant or non-finite'
    else:
        d2, phi = sim.ar_d2(m)
    h0, n_iter, resid = resting_state(recurrent, states[-1])
    out = []
    for lag in lags:
        t0 = time.time()
        sim.T = int(lag)                     # make_batch reads the module global
        res = train_guarded((recurrent, base[1], base[2]), seed, h0=h0)
        f = flag if res['diverged_epoch'] is None else f"non-finite loss/weights at epoch {res['diverged_epoch']}"
        out.append({'seed': int(seed), 'radius': float(radius), 'lag': int(lag),
                    'task_horizon_k': int(lag) - 1 - sim.CUE_TIMES[0],
                    'd2': float(d2), 'sum_phi': float(np.sum(phi)),
                    'susceptibility': float(sim.N * var) if np.isfinite(var) else None,
                    'baseline_abs_mean': float(np.mean(np.abs(m))),
                    'rest_abs_mean': float(np.abs(h0.mean())), 'rest_residual': resid,
                    'criterion_epoch': res['criterion_epoch'], 'epoch_budget': EPOCHS,
                    'error_auc': res['error_auc'], 'error_auc_norm': res['error_auc_norm'],
                    'final_accuracy': res['accuracy'][-1], 'diverged_epoch': res['diverged_epoch'],
                    'flag': f, 'trained_spectral_radius': res['trained_spectral_radius'],
                    'accuracy_curve': [round(a, 4) for a in res['accuracy']],
                    'seconds': round(time.time() - t0, 1)})
    return out


def settings(radii, lags=LAGS):
    return {'units': sim.N, 'radii': [float(r) for r in radii], 'lags': [int(l) for l in lags],
            'seeds': list(SEEDS), 'epochs': EPOCHS, 'freeze_recurrent': FREEZE,
            'criterion_accuracy': sim.TARGET_ACCURACY, 'ar_order': sim.AR_ORDER,
            'baseline_steps': sim.BASELINE_STEPS, 'baseline_burn': sim.BASELINE_BURN,
            'cue_times': list(sim.CUE_TIMES), 'batches_per_epoch': sim.BATCHES_PER_EPOCH,
            'batch_size': sim.BATCH_SIZE, 'random_input_sd': sim.RANDOM_INPUT_SD,
            'learning_rate': sim.LEARNING_RATE, 'trial_start': 'rest', 'settle_steps': SETTLE_STEPS,
            'source': 'run_lag_sweep.py with an unmodified copy of rnn_criticality_sim.py'}


def main(workers, radii=RADII, name=NAME, lags=LAGS):
    stream = OUT / f'{name}.jsonl'
    done = set()
    if stream.exists():
        for line in stream.read_text().splitlines():
            r = json.loads(line)
            done.add((r['seed'], r['radius'], r['lag']))
    jobs = []
    for s in SEEDS:
        for r in radii:
            todo = [int(l) for l in lags if (s, float(r), int(l)) not in done]
            if todo:
                jobs.append((s, float(r), todo))
    # longest jobs first: near and above 1 rarely stop early, and long lags cost more
    jobs.sort(key=lambda j: -sum(j[2]))
    total = len(SEEDS) * len(radii) * len(lags)
    n, t0 = len(done), time.time()
    print(f'{len(jobs)} (seed, radius) jobs, {total - n} trainings to go', flush=True)
    with Pool(workers) as pool, stream.open('a') as fh:
        for recs in pool.imap_unordered(run_pair, jobs):
            for rec in recs:
                fh.write(json.dumps(rec) + '\n')
            fh.flush()
            n += len(recs)
            r = recs[0]
            print(f"[{n:>5}/{total}] seed {r['seed']:>2} rho {r['radius']:.2f} d2 {r['d2']:.4f} "
                  f"auc by lag {[round(x['error_auc']) for x in recs]} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    recs = [json.loads(l) for l in stream.read_text().splitlines()]
    recs.sort(key=lambda r: (r['seed'], r['radius'], r['lag']))
    path = OUT / f'{name}.json'
    path.write_text(json.dumps({'settings': settings(radii, lags), 'records': recs}, indent=1))
    print('wrote', path, len(recs), 'records')


if __name__ == '__main__':
    if sys.argv[1] == 'time':
        for lag in (18, 50):
            t = time.time()
            r = run_pair((1, 1.2, [lag]))[0]
            print(lag, round(time.time() - t, 1), 's', r['error_auc'], r['criterion_epoch'])
    elif sys.argv[1] == 'oddlags':
        main(int(sys.argv[2]) if len(sys.argv) > 2 else 8, RADII_ALL, NAME + '_oddlags', LAGS_ODD)
    elif sys.argv[1] == 'fill':
        main(int(sys.argv[2]) if len(sys.argv) > 2 else 8, RADII_FILL, NAME + '_fill')
    else:
        main(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
