"""AR-order x envelope-smoothing sweep of the human regional gamma-envelope d2.

The signal-processing functions below are the human d2 pipeline of the paper (Methods), the one that
produced ``d2_gamma_env_ds1`` in the restricted per-contact table (``all_regions_contact_d2_metadata*.csv``):
resample to 500 Hz, fixed (region-specific, see FIXED_NOTCHES_BY_REGION) + adaptive notches (narrow peaks
found in a full-signal Welch PSD), 180 s windows, 0.1 Hz high-pass, amplitude-artifact interpolation,
70-250 Hz Hilbert envelope, Gaussian smoothing, z-score, Yule-Walker AR fit, d2 = (1 - sum(phi)) / sqrt(p);
contact d2 = mean over windows. The envelope smoothing sigma and the AR order are looped over instead of
fixed, so the (ANALYSIS_ORDER, ANALYSIS_SMOOTHING_MS) cell must reproduce the d2 of the per-contact table.

The arithmetic is the same as in the code that made the per-contact table. The only differences are:
  * input-validation ``raise`` statements and the notch audit tables are omitted (they never
    change a d2 value; all analysed contacts pass those checks);
  * ``notch_filter`` always uses scipy. The original code calls ``neuraltoolkit.notch_filter``
    when it is installed, which is the same ``iirnotch`` + ``filtfilt`` design.
"""
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import (butter, filtfilt, find_peaks, get_window, hilbert, iirnotch,
                          peak_widths, resample_poly)

# ---- parameters of the human d2 pipeline (Methods) ----
PARAMS = dict(window_size_sec=180, keep_partial_windows=False, d2_order=10,
              amp_z=3, diff_z=5, pad_ms=50, max_interp_fraction=0.1,
              max_interp_ms=1000, gamma_low=70, gamma_high=250,
              gamma_filter_order=4, envelope_downsample_factor=1,
              target_fs=500)
PEAK_CONFIG = dict(
    adaptive_enabled=True, psd_window_sec=4.0, batch_windows=32,
    detect_min_freq_hz=0.5, detect_max_freq_hz=None,
    background_width_hz=5.0, min_excess_db=6.0,
    min_prominence_db=3.0, min_separation_hz=0.5,
    auto_min_freq_hz=70.0, auto_max_freq_hz=240.0,
    max_peak_width_hz=2.0, max_auto_notches=12, notch_q=30,
)
# Fixed notches. All regions share the adaptive notch step (narrow PSD peaks 70-240 Hz),
# which notches 180/240 Hz whenever a peak is present; only frontal cortex also has fixed
# notches at 180 and 240 Hz, so they are notched even without a peak.
FIXED_NOTCHES_BY_REGION = {'frontal': (60, 95, 120, 180, 240)}
DEFAULT_FIXED_NOTCHES_HZ = (60, 95, 120)


def fixed_notches(region_key):
    return FIXED_NOTCHES_BY_REGION.get(region_key, DEFAULT_FIXED_NOTCHES_HZ)
TARGET_FS = PARAMS['target_fs']
# The parameters used in the paper: AR order 10, sigma = 75 ms (the d2 of the restricted
# per-contact table all_regions_contact_d2_metadata_smoothwindow_75ms_ARorder_10.csv)
ANALYSIS_ORDER, ANALYSIS_SMOOTHING_MS = PARAMS['d2_order'], 75


# ---- signal processing (see module docstring) ----
def notch_filter(data, fs, freq, q=30):
    b, a = iirnotch(w0=freq, Q=q, fs=fs)
    return filtfilt(b, a, data)


def remove_spike_artifacts(x, fs, amp_z=5, diff_z=5, pad_ms=20, max_interp_ms=50,
                           max_interp_fraction=0.05, interp_kind='linear', use_diff=False):
    x = np.asarray(x, dtype=float).copy()
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    robust_std = 1.4826 * mad
    amp_bad = np.abs(x - med) > amp_z * robust_std
    dx = np.diff(x, prepend=x[0])
    dx_med = np.nanmedian(dx)
    dx_mad = np.nanmedian(np.abs(dx - dx_med))
    dx_std = 1.4826 * dx_mad
    diff_bad = np.abs(dx - dx_med) > diff_z * dx_std
    bad = amp_bad | diff_bad if use_diff else amp_bad
    pad = int(pad_ms * fs / 1000)
    if pad > 0:
        bad_idx = np.where(bad)[0]
        for idx in bad_idx:
            lo = max(0, idx - pad)
            hi = min(len(x), idx + pad + 1)
            bad[lo:hi] = True
    padded = np.r_[False, bad, False]
    starts = np.where(np.diff(padded.astype(int)) == 1)[0]
    ends = np.where(np.diff(padded.astype(int)) == -1)[0]
    max_gap = int(max_interp_ms * fs / 1000)
    interp_mask = np.zeros(len(x), dtype=bool)
    long_artifact_mask = np.zeros(len(x), dtype=bool)
    for s, e in zip(starts, ends):
        if (e - s) <= max_gap:
            interp_mask[s:e] = True
        else:
            long_artifact_mask[s:e] = True
    x_clean = x.copy()
    x_clean[bad] = np.nan
    good = ~np.isnan(x_clean)
    if good.sum() > 2 and interp_mask.sum() > 0:
        f = interp1d(np.where(good)[0], x_clean[good], kind=interp_kind,
                     bounds_error=False, fill_value='extrapolate')
        x_clean[interp_mask] = f(np.where(interp_mask)[0])
    interp_fraction = interp_mask.mean()
    long_artifact_fraction = long_artifact_mask.mean()
    keep_segment = (interp_fraction <= max_interp_fraction) and (long_artifact_fraction == 0)
    return x_clean, bad, interp_mask, long_artifact_mask, keep_segment, interp_fraction


def highpass_filter(data, fs, cutoff=60, order=3):
    nyq = fs / 2
    b, a = butter(order, cutoff / nyq, btype='high')
    return filtfilt(b, a, data)


def bandpass_filter(data, fs, lowcut, highcut, order=4):
    nyq = fs / 2
    if highcut >= nyq:
        highcut = nyq * 0.99
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='bandpass')
    return filtfilt(b, a, data)


def gamma_envelope(data, fs, gamma_low=30, gamma_high=100, filt_order=4):
    gamma = bandpass_filter(data, fs, lowcut=gamma_low, highcut=gamma_high, order=filt_order)
    return gamma, np.abs(hilbert(gamma))


def zscore_safe(x):
    x = np.asarray(x, dtype=float)
    mu, sd = np.nanmean(x), np.nanstd(x)
    if not np.isfinite(sd) or sd == 0:
        return x * np.nan
    return (x - mu) / sd


def statmodel_d2(sig, order=5, zscore_input=True):
    sig = np.asarray(sig, dtype=float)
    sig = sig[np.isfinite(sig)]
    if len(sig) <= order or np.nanstd(sig) == 0:
        return np.nan
    if zscore_input:
        sig = zscore_safe(sig)
        sig = sig[np.isfinite(sig)]
    if len(sig) <= order or np.nanstd(sig) == 0:
        return np.nan
    try:
        coefs, _ = sm.regression.yule_walker(sig, order=order, method='mle')
        return (1 - np.sum(coefs)) / np.sqrt(order)
    except Exception:
        return np.nan


def streaming_psd_for_peaks(data, fs):
    fs = float(fs)
    nperseg = int(round(PEAK_CONFIG['psd_window_sec'] * fs))
    hop = nperseg // 2
    n_windows = 1 + (len(data) - nperseg) // hop
    taper = get_window('hann', nperseg, fftbins=True)
    scale = 1.0 / (fs * np.sum(taper ** 2))
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    power_sum = np.zeros(len(freqs), dtype=np.float64)
    n_valid = 0
    for first in range(0, n_windows, PEAK_CONFIG['batch_windows']):
        count = min(PEAK_CONFIG['batch_windows'], n_windows - first)
        start = first * hop
        stop = start + (count - 1) * hop + nperseg
        block = np.asarray(data[start:stop], dtype=np.float64)
        windows = np.lib.stride_tricks.sliding_window_view(block, nperseg)[::hop]
        valid = np.isfinite(windows).all(axis=1)
        if not valid.any():
            continue
        work = np.array(windows[valid], copy=True)
        work -= work.mean(axis=1, keepdims=True)
        work *= taper
        power = np.abs(np.fft.rfft(work, axis=1)) ** 2 * scale
        if nperseg % 2 == 0:
            power[:, 1:-1] *= 2
        else:
            power[:, 1:] *= 2
        power_sum += power.sum(axis=0)
        n_valid += len(work)
    return freqs, power_sum / n_valid


def detect_spectral_peaks(data, fs):
    freqs, psd = streaming_psd_for_peaks(data, fs)
    valid = (freqs >= PEAK_CONFIG['detect_min_freq_hz']) & np.isfinite(psd) & (psd > 0)
    upper = PEAK_CONFIG['detect_max_freq_hz']
    if upper is not None:
        valid &= freqs <= upper
    f, p = freqs[valid], psd[valid]
    df = float(np.median(np.diff(f)))
    power_db = 10 * np.log10(p)
    width_bins = max(3, int(round(PEAK_CONFIG['background_width_hz'] / df)))
    if width_bins % 2 == 0:
        width_bins += 1
    width_bins = min(width_bins, len(f) if len(f) % 2 else len(f) - 1)
    background_db = median_filter(power_db, size=width_bins, mode='reflect')
    excess_db = power_db - background_db
    peaks, properties = find_peaks(
        excess_db, height=PEAK_CONFIG['min_excess_db'],
        prominence=PEAK_CONFIG['min_prominence_db'],
        distance=max(1, int(np.ceil(PEAK_CONFIG['min_separation_hz'] / df))))
    if len(peaks) == 0:
        return pd.DataFrame(columns=['frequency_hz', 'width_hz', 'above_background_db'])
    widths_hz = peak_widths(excess_db, peaks, rel_height=.5)[0] * df
    return pd.DataFrame({'frequency_hz': f[peaks], 'width_hz': widths_hz,
                         'above_background_db': excess_db[peaks]}
                        ).sort_values('above_background_db', ascending=False).reset_index(drop=True)


def plan_spectral_notches(data, fs, fixed=DEFAULT_FIXED_NOTCHES_HZ):
    detected = detect_spectral_peaks(data, fs)
    nyquist = float(fs) / 2
    notch_freqs = [float(f) for f in fixed if 0 < f < .98 * nyquist]
    auto_count = 0
    for _, row in detected.iterrows():
        frequency = float(row.frequency_hz)
        if not PEAK_CONFIG['adaptive_enabled']:
            continue
        if frequency < PEAK_CONFIG['auto_min_freq_hz']:
            continue
        if frequency > PEAK_CONFIG['auto_max_freq_hz'] or frequency >= .98 * nyquist:
            continue
        if not np.isfinite(row.width_hz) or row.width_hz > PEAK_CONFIG['max_peak_width_hz']:
            continue
        if auto_count >= PEAK_CONFIG['max_auto_notches']:
            continue
        if any(abs(frequency - center) < max(PEAK_CONFIG['min_separation_hz'],
                                              center / PEAK_CONFIG['notch_q'])
               for center in notch_freqs):
            continue
        notch_freqs.append(frequency)
        auto_count += 1
    return notch_freqs


def resample_to_target(data, fs):
    fs = float(fs)
    if np.isclose(fs, TARGET_FS, rtol=0, atol=1e-3):
        return data
    ratio = Fraction(TARGET_FS / fs).limit_denominator(10000)
    return resample_poly(data, up=ratio.numerator, down=ratio.denominator)


# ---- the sweep ----
def kept_windows(signal_path, fs, fixed):
    """Yield (window index, cleaned 500 Hz segment) for every kept 180 s window of one contact,
    with exactly the steps of the d2 pipeline up to the gamma envelope.
    Shared by the d2 sweep and the control-feature panel (regional_control_features.py), so both
    see the same windows and the same cleaned signal."""
    data = resample_to_target(np.load(signal_path, allow_pickle=False), fs)
    for frequency in plan_spectral_notches(data, TARGET_FS, fixed):
        data = notch_filter(data, fs=TARGET_FS, freq=frequency, q=PEAK_CONFIG['notch_q'])
    window_samples = int(PARAMS['window_size_sec'] * TARGET_FS)
    for win_idx in range(len(data) // window_samples):
        seg = data[win_idx * window_samples:(win_idx + 1) * window_samples]
        hdata = highpass_filter(seg, fs=TARGET_FS, cutoff=0.1, order=PARAMS['gamma_filter_order'])
        clean, _, _, _, keep, _ = remove_spike_artifacts(
            x=hdata, fs=TARGET_FS, amp_z=PARAMS['amp_z'], diff_z=PARAMS['diff_z'],
            pad_ms=PARAMS['pad_ms'], max_interp_ms=PARAMS['max_interp_ms'],
            max_interp_fraction=PARAMS['max_interp_fraction'], use_diff=False)
        if keep:
            yield win_idx, clean


def window_envelopes(signal_path, fs, fixed):
    """Kept 180 s windows of one contact as (window index, unsmoothed gamma envelope),
    with exactly the steps of the d2 pipeline."""
    out = []
    for win_idx, clean in kept_windows(signal_path, fs, fixed):
        _, env = gamma_envelope(clean, TARGET_FS, gamma_low=PARAMS['gamma_low'],
                                gamma_high=PARAMS['gamma_high'], filt_order=PARAMS['gamma_filter_order'])
        out.append((win_idx, env))
    return out


def contact_sweep(signal_path, fs, orders, smoothing_ms, fixed):
    """Per-window d2 array (n_windows, n_smoothing, n_orders) for one contact."""
    windows = window_envelopes(signal_path, fs, fixed)
    d2 = np.full((len(windows), len(smoothing_ms), len(orders)), np.nan)
    for w, (_, env) in enumerate(windows):
        for i, ms in enumerate(smoothing_ms):
            env_s = env if ms == 0 else gaussian_filter1d(env, sigma=TARGET_FS * ms / 1000)
            for j, p in enumerate(orders):
                d2[w, i, j] = statmodel_d2(env_s, order=p)
    return np.array([w for w, _ in windows]), d2


def _cache_file(cache_dir, contact_id, signal_path, fs, orders, smoothing_ms, fixed):
    path = Path(signal_path)
    key = dict(name=path.name, size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns, fs=float(fs), orders=list(orders),
               smoothing_ms=list(smoothing_ms), params=PARAMS, peak=PEAK_CONFIG,
               fixed=list(fixed))
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return Path(cache_dir) / f'{contact_id}_{digest}.npz'


def _run_one(args):
    contact_id, signal_path, fs, orders, smoothing_ms, fixed, cache_dir = args
    cache = _cache_file(cache_dir, contact_id, signal_path, fs, orders, smoothing_ms, fixed)
    if not cache.is_file():
        window_idx, d2 = contact_sweep(signal_path, fs, orders, smoothing_ms, fixed)
        np.savez(cache, window_idx=window_idx, d2=d2)
    z = np.load(cache)
    return contact_id, z['window_idx'], z['d2']


def run_sweep(contacts, orders, smoothing_ms, cache_dir, n_jobs=8):
    """contacts: DataFrame with contact_id, region_key, signal_path, fs_Hz. Returns {contact_id: (window_idx, d2)}.
    Each contact is cached as its own .npz, so an interrupted run resumes where it stopped."""
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    jobs = [(r.contact_id, str(r.signal_path), float(r.fs_Hz), list(orders), list(smoothing_ms),
             tuple(fixed_notches(r.region_key)), str(cache_dir))
            for r in contacts.itertuples()]
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        return {cid: (w, d2) for cid, w, d2 in pool.map(_run_one, jobs)}


# ---- consolidated results file (what gets handed to collaborators; no clinical data) ----
def save_results(path, sweep, orders, smoothing_ms):
    """Write {contact_id: (window_idx, d2)} as one .npz: one row per window."""
    ids = sorted(sweep)
    np.savez_compressed(
        path,
        contact_id=np.concatenate([[c] * len(sweep[c][0]) for c in ids]).astype(str),
        window_idx=np.concatenate([sweep[c][0] for c in ids]),
        d2=np.concatenate([sweep[c][1] for c in ids]),
        orders=np.asarray(orders), smoothing_ms=np.asarray(smoothing_ms))


def load_results(path, orders, smoothing_ms):
    """Read a save_results file back into {contact_id: (window_idx, d2)}.
    Returns None if it was computed for a different order or smoothing grid."""
    z = np.load(path)
    if list(z['orders']) != list(orders) or list(z['smoothing_ms']) != list(smoothing_ms):
        return None
    out = {}
    for c in np.unique(z['contact_id']):
        m = z['contact_id'] == c
        out[str(c)] = (z['window_idx'][m], z['d2'][m])
    return out
