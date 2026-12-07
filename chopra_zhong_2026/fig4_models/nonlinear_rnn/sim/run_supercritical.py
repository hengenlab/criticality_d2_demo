"""Spectral-radius sweep above criticality (rho > 1) for the nonlinear RNN of Fig. 4 D-F.

Extends the zero-start sweep (data/sweep_results_trained.json, rho = 0.5-1.0, seeds 1-50, all weights trained) to
rho > 1 with identical settings. Uses the model module rnn_criticality_sim.py unchanged; this script only
adds guards that matter above rho = 1:
  * d2 is NaN (and the run flagged) if the baseline mean-activity trace is non-finite or effectively constant,
    which makes the Yule-Walker system singular;
  * training stops and the run is flagged if the loss or any weight becomes non-finite.
Training is a line-for-line copy of sim.train_one plus the finiteness check, so runs pair with the zero-start sweep
(same matrix rescaled, same task batches, same validation set).

Usage (training budget from the environment variable RNN_EPOCHS, default 100):
  python run_supercritical.py check                 # reproduce four runs of the zero-start sweep
  python run_supercritical.py pilot                 # rho 1.05, 1.1, 1.2, 1.35, 1.5, 2.0 x seeds 1-3, traces saved
  python run_supercritical.py full                  # rho 1.025-1.5 step 0.025 x seeds 1-50, trials start at h = 0
  python run_supercritical.py full_rest             # same, trials start at the network's resting state
  python run_supercritical.py sub_rest              # rho 0.5-1.0 x seeds 1-50, resting-state start (same rule)

Starting state of each trial. rnn_criticality_sim.py starts every trial at h = 0. Below rho = 1 that is the network's
resting state (the state h <- tanh(W h) settles to with no input), the state the baseline d2 fluctuates around. Above
rho = 1, h = 0 is unstable and the network rests at an ordered state h*. With start='rest' every trial starts at the
state reached after SETTLE_STEPS (5,000) no-input steps from the end of the baseline, the same count at every radius, so that task and baseline d2 share one regime as they do below 1. h* is held
fixed during training, as h = 0 is in the zero-start runs. The same rule is applied on both sides of rho = 1: below 1 the
iteration converges to (numerically) zero, so those runs reproduce the zero-start runs up to rounding.
The lag sweep is not run here.
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rnn_criticality_sim as sim  # noqa: E402

OUT = HERE.parent / 'data'

# Settings of the zero-start sweep (recorded in data/sweep_results_trained.json)
sim.N, sim.T, sim.CUE_TIMES = 64, 18, (1, 5)
sim.AR_ORDER, sim.RANDOM_INPUT_SD = 10, 0.25
sim.BASELINE_STEPS, sim.BASELINE_BURN = 12_000, 2_000
sim.BATCHES_PER_EPOCH, sim.BATCH_SIZE = 8, 128
sim.LEARNING_RATE, sim.TARGET_ACCURACY = 0.003, 0.90
EPOCHS, FREEZE = int(__import__('os').environ.get('RNN_EPOCHS', 100)), False
MIN_VAR = 1e-10


class RNNFrom(sim.RNN):
    """The RNN of rnn_criticality_sim.py with every trial starting at h0 instead of zeros."""
    def __init__(self, weights, h0):
        super().__init__(weights)
        self.register_buffer('h0', torch.from_numpy(np.asarray(h0, dtype='float32')))

    def forward(self, x):
        h = self.h0.expand(x.shape[0], sim.N)
        for t in range(x.shape[1]):
            h = torch.tanh(h @ self.recurrent.T + x[:, t] @ self.input.T)
        return h @ self.output.T + self.output_bias


SETTLE_STEPS = 5_000


def resting_state(recurrent, start, steps=SETTLE_STEPS):
    """Run h <- tanh(W h) with no input for a fixed number of steps from the last baseline state, identical for
    every radius. Returns the final state, the step count and the last per-step change (how settled it is)."""
    h = np.asarray(start, float); w = recurrent.astype(float)
    for _ in range(steps):
        new = np.tanh(w @ h)
        change = float(np.max(np.abs(new - h)))
        h = new
    return h, steps, change


def train_guarded(weights, seed, epochs=EPOCHS, freeze=FREEZE, h0=None):
    """sim.train_one with a finiteness check on the loss and the weights (and an optional starting state)."""
    model = sim.RNN(weights) if h0 is None else RNNFrom(weights, h0)
    if freeze:
        model.recurrent.requires_grad_(False)
    trained = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.Adam(trained, lr=sim.LEARNING_RATE)
    validation_x, validation_y = sim.make_batch(seed + 10_000, 0, 0, 2_048)
    accuracy, losses, diverged = [], [], None
    for epoch in range(epochs + 1):
        model.eval()
        with torch.no_grad():
            logits = model(validation_x)
            accuracy.append(float((logits.argmax(dim=1) == validation_y).float().mean()))
            losses.append(float(torch.nn.functional.cross_entropy(logits, validation_y)))
        if epoch == epochs:
            break
        model.train()
        for batch in range(sim.BATCHES_PER_EPOCH):
            x, y = sim.make_batch(seed, epoch, batch, sim.BATCH_SIZE)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                diverged = epoch
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trained, 1.0)
            optimizer.step()
        if diverged is None and not all(torch.isfinite(q).all() for q in model.parameters()):
            diverged = epoch
        if diverged is not None:
            break
    criterion = next((i for i in range(len(accuracy) - 2) if min(accuracy[i:i + 3]) >= sim.TARGET_ACCURACY), None)
    err = 1.0 - np.asarray(accuracy, float)
    w = model.recurrent.detach().numpy()
    return {'accuracy': accuracy, 'loss': losses, 'criterion_epoch': criterion,
            'error_auc': float(np.trapezoid(err)), 'error_auc_norm': float(err.mean()),
            'diverged_epoch': diverged,
            'trained_spectral_radius': float(np.max(np.abs(np.linalg.eigvals(w)))) if np.isfinite(w).all() else None}


def run_one(args):
    seed, radius, keep_trace, start = args
    torch.set_num_threads(1)
    t0 = time.time()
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
    h0, rest = None, {}
    if start == 'rest':
        h0, n_iter, resid = resting_state(recurrent, states[-1])
        rest = {'rest_iterations': n_iter, 'rest_residual': resid, 'rest_mean': float(h0.mean()),
                'rest_norm': float(np.linalg.norm(h0))}
    res = train_guarded((recurrent, base[1], base[2]), seed, h0=h0)
    if res['diverged_epoch'] is not None:
        flag = f"non-finite loss/weights at epoch {res['diverged_epoch']}"
    rec = {'seed': int(seed), 'radius': float(radius), 'd2': float(d2), 'sum_phi': float(np.sum(phi)),
           'phi': [float(p) for p in phi], 'susceptibility': float(sim.N * var) if np.isfinite(var) else None,
           'baseline_mean': float(np.mean(m)), 'baseline_abs_mean': float(np.mean(np.abs(m))),
           'baseline_sign_flips': int(np.sum(np.diff(np.sign(m - 0)) != 0)),
           'unit_saturation': float(np.mean(np.abs(states) > 0.95)),
           'criterion_epoch': res['criterion_epoch'], 'epoch_budget': EPOCHS, 'frozen': FREEZE,
           'error_auc': res['error_auc'], 'error_auc_norm': res['error_auc_norm'],
           'final_accuracy': res['accuracy'][-1], 'diverged_epoch': res['diverged_epoch'], 'flag': flag,
           'trained_spectral_radius': res['trained_spectral_radius'],
           'accuracy_curve': [round(a, 5) for a in res['accuracy']],
           'loss_curve': [round(l, 5) for l in res['loss']], 'trial_start': start, **rest,
           'seconds': round(time.time() - t0, 1)}
    if keep_trace:
        rec['baseline_trace_first2000'] = [round(float(v), 5) for v in m[:2000]]
    return rec


def settings(radii, seeds, start):
    return {'units': sim.N, 'radii': [float(r) for r in radii], 'seeds': list(seeds), 'epochs': EPOCHS,
            'freeze_recurrent': FREEZE, 'criterion_accuracy': sim.TARGET_ACCURACY, 'ar_order': sim.AR_ORDER,
            'baseline_steps': sim.BASELINE_STEPS, 'baseline_burn': sim.BASELINE_BURN, 'sequence_length': sim.T,
            'cue_times': list(sim.CUE_TIMES), 'task_horizon_k': sim.T - 1 - sim.CUE_TIMES[0],
            'batches_per_epoch': sim.BATCHES_PER_EPOCH, 'batch_size': sim.BATCH_SIZE,
            'random_input_sd': sim.RANDOM_INPUT_SD, 'learning_rate': sim.LEARNING_RATE,
            'trial_start': start,
            'source': 'run_supercritical.py with an unmodified copy of rnn_criticality_sim.py'}


def run(radii, seeds, name, keep_trace=False, workers=8, start='zero'):
    jobs = [(s, r, keep_trace, start) for s in seeds for r in radii]
    records, t0 = [], time.time()
    with Pool(workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(run_one, jobs), 1):
            records.append(rec)
            print(f"[{i:>4}/{len(jobs)}] seed {rec['seed']:>2} rho {rec['radius']:.3f} d2 {rec['d2']:.4f} "
                  f"sum_phi {rec['sum_phi']:.3f} crit {rec['criterion_epoch']} auc {rec['error_auc']:.1f} "
                  f"final {rec['final_accuracy']:.3f} flag {rec['flag']} ({rec['seconds']} s; "
                  f"{(time.time() - t0) / 60:.1f} min)", flush=True)
    records.sort(key=lambda r: (r['seed'], r['radius']))
    path = OUT / f'{name}.json'
    path.write_text(json.dumps({'settings': settings(radii, seeds, start), 'records': records}, indent=1))
    print('wrote', path)
    return records


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'check':
        run([0.5, 1.0], [1], 'check_zero_start', workers=2)
        run([0.6, 1.0], [50], 'check_zero_start_seed50', workers=2)
    elif mode == 'pilot':
        run([1.05, 1.1, 1.2, 1.35, 1.5, 2.0], [1, 2, 3], 'pilot_supercritical', keep_trace=True)
    elif mode == 'full':
        radii = np.round(np.arange(1.025, 1.5001, 0.025), 3)
        run(radii, range(1, 51), 'sweep_results_trained_supercritical')
    elif mode == 'full_rest':
        radii = np.round(np.arange(1.025, 1.5001, 0.025), 3)
        run(radii, range(1, 51), 'sweep_results_trained_supercritical_reststart', start='rest')
    elif mode == 'sub_rest':
        radii = np.round(np.linspace(0.5, 1.0, 21), 3)
        run(radii, range(1, 51), 'sweep_results_trained_subcritical_reststart', start='rest')
    elif mode == 'both_rest5000':
        tag = f'settle5000_epochs{EPOCHS}'
        run(np.round(np.linspace(0.5, 1.0, 21), 3), range(1, 51), f'sweep_results_subcritical_{tag}', start='rest')
        run(np.round(np.arange(1.025, 1.5001, 0.025), 3), range(1, 51), f'sweep_results_supercritical_{tag}',
            start='rest')
    elif mode == 'rest_check':
        run([0.5, 1.2], [1], 'check_reststart', start='rest', workers=2)
    else:
        raise SystemExit(f'unknown mode {mode}')
