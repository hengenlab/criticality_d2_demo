"""d2: how far a time series is from criticality.

Fit an autoregressive model of order p to the series,

    x[t] = phi_1 x[t-1] + phi_2 x[t-2] + ... + phi_p x[t-p] + noise,

then

    d2 = (1 - (phi_1 + ... + phi_p)) / sqrt(p).

The coefficients sum to 1 exactly at the critical point (a fluctuation neither dies out nor blows up), so d2 = 0
is critical and larger d2 is further from it. Dividing by sqrt(p) is the distance from the coefficient vector to the
plane sum(phi) = 1 (Sooter et al.).

The coefficients come from the Yule-Walker equations, solved by statsmodels (method='mle': the series is demeaned and
each lag's autocorrelation is divided by n).
"""
import numpy as np
import statsmodels.api as sm


def d2(sig, order=10):
    """d2 of one series."""
    coefs, _ = sm.regression.yule_walker(sig, order=order, method='mle')
    return (1 - np.sum(coefs)) / np.sqrt(order)


# ── helpers for spike data ──────────────────────────────────────────────────────────────────────────────────────────
def population_counts(spike_times, bin_s, start, end):
    """Total spike count of all neurons in consecutive bins of `bin_s` seconds between start and end.

    `spike_times` is a list with one array of spike times (seconds) per neuron.
    """
    edges = np.arange(start, end + bin_s / 2, bin_s)
    all_spikes = np.concatenate(spike_times)
    counts, _ = np.histogram(all_spikes, bins=edges)
    return counts


# ── helpers for choosing the parameters ─────────────────────────────────────────────────────────────────────────────
def gaussianity_score(counts):
    """How far binned spike counts are from a Gaussian series (0 = Gaussian).

    Sum of the fraction of empty bins, |skewness| and |excess kurtosis| of the Anscombe-transformed counts
    (sqrt(count + 3/8), which makes Poisson-like counts roughly Gaussian). Small bins give many zeros and a skewed,
    heavy-tailed distribution, so the score falls as the bins grow.
    """
    from scipy.stats import skew, kurtosis
    x = np.sqrt(counts + 3 / 8)
    return np.mean(counts == 0) + abs(skew(x, bias=False)) + abs(kurtosis(x, fisher=True, bias=False))


def bic_by_order(x, max_order):
    """Bayesian information criterion of AR(p) fits, p = 0..max_order, on the same samples.

    Each order is fitted by least squares with a constant, predicting x[t] for t >= max_order from the p samples before
    it, so every order is scored on the same data. BIC = n log(residual variance) + (p + 1) log n.
    """
    x = np.asarray(x, dtype=float)
    n = len(x) - max_order
    target = x[max_order:]
    bic = []
    for p in range(max_order + 1):
        columns = [np.ones(n)] + [x[max_order - lag:len(x) - lag] for lag in range(1, p + 1)]
        design = np.column_stack(columns)
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        residual = target - design @ coef
        bic.append(n * np.log(np.mean(residual ** 2)) + (p + 1) * np.log(n))
    return np.array(bic)
