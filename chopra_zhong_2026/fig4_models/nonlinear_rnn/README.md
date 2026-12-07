# Fig. 4 D–F: <i>d</i><sub>2</sub> in a nonlinear RNN

Numerical counterpart of the linear analytical model in Fig. 4 A–C ([`../fig4ABC_analytical_model.ipynb`](../fig4ABC_analytical_model.ipynb)). It tests whether <i>d</i><sub>2</sub>, measured from a network's
ongoing activity alone before training, recovers the network's distance to criticality and predicts how fast it learns
a delayed task.

## Model and task

The model (`sim/rnn_criticality_sim.py`):

- **Units.** 64 tanh units, h_t = tanh(W h_{t−1} + U x_t), with readout y = V h_T + b (two logits, same/different)
  trained with cross-entropy.
- **Weights.** W is symmetric, with a population mode (all units equal) planted at eigenvalue ρ. The other 63
  eigenvalues are uniform in ±0.95ρ, so the spectral radius is exactly ρ and criticality is ρ = 1. The same seed is
  the same matrix at every ρ.
- **Inputs.** U is 64 × 3: cue A, cue B and a timing channel.

The task is a delayed XOR:

- Cue A (±1) at step 1 and cue B (±1) at step 5. The timing channel is 1 at both cue steps.
- Gaussian noise (sd 0.06) on every channel at every step.
- The answer is read at the last step T − 1. The primary trial length is T = 18, so the delay from cue A to readout is
  k* = T − 2 = 16 steps.

Training:

- All weights trained with Adam (lr 0.003, gradient norm clipped at 1), 8 updates of 128 trials per epoch.
- Criterion: at least 90% held-out accuracy for 3 consecutive epochs.
- Error integral: ∫(1 − accuracy) d(epoch) over the 300-epoch budget. Chance = 150.

## Measurements

- **Baseline <i>d</i><sub>2</sub>.** Drive the untrained network with Gaussian input (sd 0.25) for 12,000 steps and discard the first
  2,000. Average the 64 units, fit AR(10) by Yule–Walker, and take <i>d</i><sub>2</sub> = |1 − Σφ|/√10.
- **Susceptibility.** χ = N·Var(m), computed from the same population-mean trace.
- **Trial start.** Every trial starts from the state reached after 5,000 no-input steps of h ← tanh(W h), beginning
  from the last baseline state. Below ρ = 1 this is h ≈ 0, the same as starting at h = 0. Above 1 it is
  the ordered state the network rests in.

## Layout

| Path | Contents |
|---|---|
| `fig4_nonlinear_rnn.ipynb` | Every analysis and figure. Run it from this folder; it reads `data/` and `sim/` and writes `output/` and the two CSVs. |
| `rnn_baseline_predictors.ipynb` | Which baseline measure predicts learning; writes `rnn_baseline_predictors_stats.csv`. |
| `sim/rnn_criticality_sim.py` | The model, task and <i>d</i><sub>2</sub> code. |
| `sim/run_supercritical.py` | Radius sweeps on both sides of ρ = 1 (guards for non-finite traces and weights above 1). |
| `sim/run_lag_sweep.py` | Lag sweep: trial length T × ρ. |
| `sim/run_credit_gain.py` | Forward sensitivity of the state to cue A against delay (untrained networks). |
| `sim/run_xor_gradient.py` | Task gradient on the cue-A input weights against delay (untrained networks). |
| `make_model_schematic.py` | Concept schematic comparing the analytical model and the RNN (`output/model_schematic.pdf`). |
| `rnn_summary_by_rho.csv` | Per-radius summary of the primary run (written by the notebook). |
| `rnn_d2_learning_stats.csv` | Spearman <i>d</i><sub>2</sub> against learning, per dataset and side (written by the notebook). |
| `data/` | Simulation outputs (below). |
| `output/` | Vector PDFs written by the notebook. Not tracked in git; rerun the notebook to regenerate them. |

## Datasets (`data/`)

| Dataset | Radii | Seeds | Trial start | Budget | File |
|---|---|---|---|---|---|
| Primary | 0.5–1.0 (step 0.025) and 1.025–1.5 (step 0.025) | 1–50 | settled, 5,000 steps | 300 epochs | `sweep_results_{sub,super}critical_settle5000_epochs300.json` |
| Zero start below 1 | 0.5–1.0 | 1–50 | h = 0 | 100 | `sweep_results_trained.json` |
| Zero start above 1 | 1.025–1.5 | 1–50 | h = 0 | 100 | `sweep_results_trained_supercritical.json` |
| Settled, variable steps | 0.5–1.0 and 1.025–1.5 | 1–50 | settled until change < 1e-7 (cap 20,000) | 100 | `sweep_results_trained_{sub,super}critical_reststart.json` |
| Pilot | 1.05–2.0 | 1–3 | h = 0 | 100 | `pilot_supercritical.json` |
| Reproduction checks | 0.5, 0.6, 1.0, 1.2 | 1, 50 | h = 0 / settled | 100 | `check_zero_start*.json`, `check_reststart.json` |
| Lag sweep, zero start | 0.5–1.0 × T 8–50 | 1 | h = 0 | 200 | `lag_sweep_results_trained.json` |
| Lag sweep | 0.5–1.5 (step 0.025) × T 8–50 (every T) | 1–10 | settled, 5,000 steps | 300 | `lag_sweep_settle5000_epochs300{,_fill,_oddlags}.json` |
| Cue-A sensitivity | 0.5–1.5 (step 0.025), k 0–60 | 1–10 | settled, 5,000 steps | none (untrained) | `credit_gain.json` |
| XOR gradient | 0.5–1.5 (step 0.025) × T 8–62 | 1–10 | settled, 5,000 steps | none (untrained) | `xor_gradient.json` |

Lag sweep:

- It was run in three parts that together form a 41 radius × 43 lag × 10 seed grid (17,630 trainings): even lags at
  radii with step 0.05, then the in-between radii (`_fill`), then the odd lags at all radii (`_oddlags`).
- Its T = 18 row reproduces the primary run exactly for the 410 networks the two share.
- The runners also write `.jsonl` files (streamed records they resume from) and `_run.log` files (run logs); these are
  not included here.

## Reproducing

Environment: Python 3 with numpy, scipy, pandas, matplotlib, torch, nbformat and jupyter (see `requirements.txt` at the top of the repository).

```bash
cd sim
RNN_EPOCHS=300 python run_supercritical.py both_rest5000           # primary run
RNN_EPOCHS=100 python run_supercritical.py full                    # zero start above 1
RNN_EPOCHS=100 python run_supercritical.py full_rest               # settled start, variable steps (above 1)
RNN_EPOCHS=100 python run_supercritical.py sub_rest                # settled start, variable steps (below 1)
RNN_EPOCHS=100 python run_supercritical.py pilot
RNN_EPOCHS=100 python run_supercritical.py check
RNN_EPOCHS=300 python run_lag_sweep.py full 8                      # lag sweep, even lags (8 workers)
RNN_EPOCHS=300 python run_lag_sweep.py fill 8                      # in-between radii
RNN_EPOCHS=300 python run_lag_sweep.py oddlags 9                   # odd lags
python run_credit_gain.py 8                                        # about 10 s
python run_xor_gradient.py 8                                       # about 20 s
cd ..
jupyter nbconvert --to notebook --execute --inplace fig4_nonlinear_rnn.ipynb
python make_model_schematic.py . model_schematic.pdf
```

The lag-sweep runs take hours; the in-between-radii run took 484 min and the odd-lag run about 4.5 h.

## Main results

- **<i>d</i><sub>2</sub> predicts learning on both sides of criticality.** In the primary run (T = 18), Spearman <i>d</i><sub>2</sub> against error
  integral is +0.75 below ρ = 1 (n = 1,050) and +0.68 above (n = 1,000).
- **Learning is cheapest near ρ = 1 at every lag.** In the lag sweep it is cheapest at ρ ≈ 1.0–1.1, which also
  learns the longest lags. The boundary to chance falls faster above 1 than below it.
- **<i>d</i><sub>2</sub> sets how fast the task gradient decays with delay** (counterpart of the credit-assignment penalty of the analytical model, Fig. 4A).
  - Measured: the cross-entropy gradient on the cue-A input weights, averaged exactly over the four cue combinations.
    It decays exponentially with delay, at a per-step rate ordered by <i>d</i><sub>2</sub>.
  - At k* = 16, Spearman <i>d</i><sub>2</sub> against gradient is −0.99 below ρ = 1 and −0.98 at or above 1, over 410 networks.
  - Beyond k ≈ 30 it decays at the same per-step rate as the forward sensitivity of the state to cue A. The XOR
    structure adds an offset of at most 0.5 decades.

## Figure conventions

- **Output files.** Vector PDF only, Arial as live text (`pdf.fonttype` 42). `save_pdf` writes no clip masks,
  background rectangles or marker form objects, so the files open cleanly in Illustrator.
- **<i>d</i><sub>2</sub> colour.** Spectral_r, as in Fig. 4 A–C.
- **Lag maps.** The Fig. 4F map (black → purple → pink → orange → white): white is the fastest learning, and mid
  grey means never reached criterion.
