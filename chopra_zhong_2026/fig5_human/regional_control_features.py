"""Scale-invariant EEG control features on the windows behind the regional human d2.

These are the comparator features of the Fig. 5 specificity panels (see ``fig5_human.ipynb``, section
"Specificity"): relative band powers from a Welch PSD (4 s Hann segments, 50% overlap, trapezoidal band
integrals over 1-240 Hz), theta/beta, gamma/theta and high-gamma/theta power ratios, normalized spectral
entropy over 1-240 Hz, and the coefficient of variation of the 70-250 Hz and 150-240 Hz Hilbert envelopes.

Every feature is computed on the cleaned 180 s segments that ``regional_d2_sweep.kept_windows`` yields,
which are exactly the windows, notches (fixed + adaptive) and artifact interpolation behind
``d2_gamma_env_ds1`` in the per-contact table. The window's d2 (order 10, sigma 75 ms) is computed
alongside as a check that the windows match that table. Contact values are the mean over windows, as for d2.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import welch

import regional_d2_sweep as rs

FREQ_BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30),
              'low_gamma': (30, 70), 'gamma': (70, 150), 'high_gamma': (150, 240)}
ENVELOPE_BANDS = {'gamma_70_250': (70, 250), 'high_gamma_150_240': (150, 240)}
FEATURES = (['d2_gamma_env_ds1'] + [f'{b}_rel_power' for b in FREQ_BANDS]
            + ['theta_beta_ratio', 'gamma_theta_ratio', 'high_gamma_theta_ratio',
               'spectral_entropy_1_240']
            + [f'{b}_env_cv' for b in ENVELOPE_BANDS])
_trapz = getattr(np, 'trapezoid', None) or np.trapz


def psd_features(segment, fs):
    """Welch-PSD features of one segment, restricted to the dimensionless outputs."""
    segment = np.asarray(segment, float)
    segment = segment[np.isfinite(segment)]
    nperseg = min(len(segment), int(4 * fs))
    freqs, psd = welch(segment, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    total_mask = (freqs >= 1) & (freqs <= min(240, fs / 2 * 0.99))
    total = _trapz(psd[total_mask], freqs[total_mask])
    out = {}
    p = psd[total_mask] / np.nansum(psd[total_mask])
    p = p[p > 0]
    out['spectral_entropy_1_240'] = -np.sum(p * np.log(p)) / np.log(len(p))
    power = {}
    for name, (lo, hi) in FREQ_BANDS.items():
        mask = (freqs >= lo) & (freqs < min(hi, fs / 2 * 0.99))
        power[name] = _trapz(psd[mask], freqs[mask]) if mask.sum() > 1 else np.nan
        out[f'{name}_rel_power'] = power[name] / total if total > 0 else np.nan
    out['theta_beta_ratio'] = power['theta'] / power['beta'] if power['beta'] > 0 else np.nan
    out['gamma_theta_ratio'] = power['gamma'] / power['theta'] if power['theta'] > 0 else np.nan
    out['high_gamma_theta_ratio'] = power['high_gamma'] / power['theta'] if power['theta'] > 0 else np.nan
    return out


def envelope_cv(segment, fs, low, high):
    """Envelope variability: std / mean of the unsmoothed Hilbert envelope."""
    _, env = rs.gamma_envelope(segment, fs, gamma_low=low, gamma_high=high,
                               filt_order=rs.PARAMS['gamma_filter_order'])
    mean = np.nanmean(env)
    return np.nanstd(env) / mean if mean > 0 else np.nan


def contact_features(signal_path, fs, fixed, order=rs.ANALYSIS_ORDER,
                     smoothing_ms=rs.ANALYSIS_SMOOTHING_MS):
    """One row per kept window: window index, d2 and every control feature."""
    fs_t = rs.TARGET_FS
    rows = []
    for win_idx, clean in rs.kept_windows(signal_path, fs, fixed):
        _, env = rs.gamma_envelope(clean, fs_t, gamma_low=rs.PARAMS['gamma_low'],
                                   gamma_high=rs.PARAMS['gamma_high'],
                                   filt_order=rs.PARAMS['gamma_filter_order'])
        row = {'window_idx': win_idx,
               'd2_gamma_env_ds1': rs.statmodel_d2(
                   gaussian_filter1d(env, sigma=fs_t * smoothing_ms / 1000), order=order)}
        row.update(psd_features(clean, fs_t))
        for name, (lo, hi) in ENVELOPE_BANDS.items():
            row[f'{name}_env_cv'] = envelope_cv(clean, fs_t, lo, hi)
        rows.append(row)
    return pd.DataFrame(rows, columns=['window_idx'] + FEATURES)


def _cache_file(cache_dir, contact_id, signal_path, fs, fixed):
    path = Path(signal_path)
    key = dict(name=path.name, size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns,
               fs=float(fs), fixed=list(fixed), params=rs.PARAMS, peak=rs.PEAK_CONFIG,
               order=rs.ANALYSIS_ORDER, smoothing_ms=rs.ANALYSIS_SMOOTHING_MS,
               features=FEATURES, bands=FREQ_BANDS, env_bands=ENVELOPE_BANDS)
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return Path(cache_dir) / f'{contact_id}_{digest}.csv'


def _run_one(args):
    contact_id, signal_path, fs, fixed, cache_dir = args
    cache = _cache_file(cache_dir, contact_id, signal_path, fs, fixed)
    if not cache.is_file():
        contact_features(signal_path, fs, fixed).to_csv(cache, index=False)
    return pd.read_csv(cache).assign(contact_id=contact_id)


def run(contacts, cache_dir, n_jobs=8):
    """contacts: DataFrame with contact_id, region_key, signal_path, fs_Hz.
    Returns one row per (contact, kept window). Each contact is cached on its own."""
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    jobs = [(r.contact_id, str(r.signal_path), float(r.fs_Hz), tuple(rs.fixed_notches(r.region_key)),
             str(cache_dir)) for r in contacts.itertuples()]
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        frames = list(pool.map(_run_one, jobs))
    return pd.concat(frames, ignore_index=True)[['contact_id'] + ['window_idx'] + FEATURES]
