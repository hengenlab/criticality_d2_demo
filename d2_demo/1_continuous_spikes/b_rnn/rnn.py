"""A small recurrent neural network (RNN) whose distance from criticality we set by hand.

64 tanh units, h[t+1] = tanh(W h[t] + U u[t]), driven by random input u. The recurrent matrix W is symmetric, and
its largest eigenvalue - the spectral radius rho - belongs to the "population mode", all units moving together.
For small activity the population mean then follows m[t+1] ~ rho * m[t] + noise: an AR(1) process whose single
coefficient is rho. At rho = 1 a fluctuation of the population never decays (critical); at rho = 0.5 it halves every
step. So rho is a known distance from criticality, and d2 of the population mean should track it.

(Same network as the paper's simulator, ../../../chopra_zhong_2026/fig4_models/nonlinear_rnn/sim/rnn_criticality_sim.py,
without the training.)
"""
import numpy as np

N_UNITS = 64
N_INPUTS = 3
INPUT_SD = 0.25          # standard deviation of the random input
N_STEPS = 12_000
N_BURN = 2_000           # the first steps are dropped, while activity settles


def make_weights(spectral_radius, seed=1):
    """Symmetric recurrent weights whose largest eigenvalue is `spectral_radius`, along the population mode."""
    rng = np.random.default_rng(seed)
    population_mode = np.ones(N_UNITS) / np.sqrt(N_UNITS)

    # other directions: random, then made orthogonal to the population mode and to each other
    others = rng.normal(size=(N_UNITS, N_UNITS - 1))
    others -= np.outer(population_mode, population_mode @ others)
    others, _ = np.linalg.qr(others)
    basis = np.column_stack([population_mode, others])

    eigenvalues = np.concatenate([[1.0], rng.uniform(-0.95, 0.95, N_UNITS - 1)])   # largest = 1
    recurrent = basis @ np.diag(eigenvalues) @ basis.T
    recurrent = spectral_radius * (recurrent + recurrent.T) / 2                     # scale; remove rounding asymmetry
    input_weights = rng.normal(0, 0.22, size=(N_UNITS, N_INPUTS))
    return recurrent, input_weights


def simulate(recurrent, input_weights, seed=0):
    """Activity of every unit (time x units) after the burn-in, driven by Gaussian random input."""
    rng = np.random.default_rng(seed)
    inputs = rng.normal(0, INPUT_SD, size=(N_STEPS, N_INPUTS))
    h = np.zeros(N_UNITS)
    activity = np.zeros((N_STEPS - N_BURN, N_UNITS))
    for t in range(N_STEPS):
        h = np.tanh(recurrent @ h + input_weights @ inputs[t])
        if t >= N_BURN:
            activity[t - N_BURN] = h
    return activity
