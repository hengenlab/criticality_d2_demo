"""
Ferret control-panel features -- the spike-train analogues of the mouse (Figs. 1-2)
21-metric control panel, computed per (animal, pre-exposure epoch) on the SAME
valid windows d2 uses (sustained-activity periods; pooled-MUA detection).

Mouse panel has 21 metrics; the ferret (per-cell spike times, anesthetized) supports
the 14 spike-train ones. No LFP (delta/theta/alpha/gamma power) and no behaviour
(DLC_movement, Wake_prop) -> those 7 are omitted (documented in the notebook).

Per-unit metrics (computed per cell within the valid windows, then averaged across
cells -- the mouse "Mean_*" convention):
  FR, CV, CV2, LV, LVR, Fano(100ms), Fano(200ms), ISI min/max/median/mode/std.
Population metrics (on the pooled-MUA signal in the valid windows):
  d2 (from ferret_d2), lz_complexity_15ms.

Definitions match the mouse panel (README lines 300-310):
  CV  = std(ISI)/mean(ISI)
  CV2 = mean( 2|I_{n+1}-I_n| / (I_{n+1}+I_n) )                       (Holt 1996)
  LV  = (1/(N-1)) sum 3 (I_n-I_{n+1})^2 / (I_n+I_{n+1})^2            (Shinomoto)
  LVR = (3/(N-1)) sum [1 - 4 I_n I_{n+1}/(I_n+I_{n+1})^2]
                       [1 + 4R/(I_n+I_{n+1})],   R = 5 ms            (Shinomoto 2009)
  Fano = var(count)/mean(count) over bins of width binsz
  LZ   = Lempel-Ziv (LZ76) complexity of the median-binarized population
         count at 15 ms, normalized by n/log2(n).
ISIs are taken WITHIN each valid window (cross-window gaps excluded).
"""
import numpy as np
import ferret_d2 as fd

LVR_R = 0.005          # refractory constant (s) for LvR
LZ_BIN = 0.015         # s, population LZ bin
FANO_BINS = (0.100, 0.200)

# feature -> class, for the control-panel tick coloring (mouse scheme)
FEATURE_CLASS = {
    'd2': 'Criticality', 'lz_complexity_15ms': 'Criticality',
    'Mean_RSU_FR': 'Spike Regularity', 'Mean_CV': 'Spike Regularity',
    'Mean_CV2': 'Spike Regularity', 'Mean_LV': 'Spike Regularity',
    'Mean_LVR': 'Spike Regularity', 'Mean_fano_100ms': 'Spike Regularity',
    'Mean_fano_200ms': 'Spike Regularity',
    'Mean_min_ISI': 'ISI', 'Mean_max_ISI': 'ISI', 'Mean_median_ISI': 'ISI',
    'Mean_mode_ISI': 'ISI', 'Mean_std_ISI': 'ISI',
}
CLASS_COLORS = {'Criticality': '#9B59B6', 'Spike Regularity': '#E91E63', 'ISI': '#4CAF50'}


def _isis_in_windows(spk, windows):
    """ISIs computed within each valid window (no cross-window intervals)."""
    out = []
    for w0, w1 in windows:
        s = np.sort(spk[(spk >= w0) & (spk < w1)])
        if s.size >= 2:
            out.append(np.diff(s))
    return np.concatenate(out) if out else np.array([])


def _counts_in_windows(spk, windows, binsz):
    """Spike counts per bin of width binsz, concatenated across valid windows."""
    out = []
    for w0, w1 in windows:
        edges = np.arange(w0, w1, binsz)
        if edges.size >= 2:
            out.append(np.histogram(spk[(spk >= w0) & (spk < w1)], edges)[0].astype(float))
    return np.concatenate(out) if out else np.array([])


def _cv2(isi):
    if isi.size < 2:
        return np.nan
    a, b = isi[:-1], isi[1:]
    return float(np.mean(2 * np.abs(b - a) / (a + b)))


def _lv(isi):
    if isi.size < 2:
        return np.nan
    a, b = isi[:-1], isi[1:]
    return float(np.mean(3 * (a - b) ** 2 / (a + b) ** 2))


def _lvr(isi, R=LVR_R):
    if isi.size < 2:
        return np.nan
    a, b = isi[:-1], isi[1:]
    return float(np.mean((1 - 4 * a * b / (a + b) ** 2) * (1 + 4 * R / (a + b))) * 3)


def _mode_isi(isi, binsz=0.001):
    if isi.size < 2:
        return np.nan
    edges = np.arange(0, isi.max() + binsz, binsz)
    if edges.size < 2:
        return np.nan
    h, _ = np.histogram(isi, edges)
    k = int(np.argmax(h))
    return float((edges[k] + edges[k + 1]) / 2)


def _lz76(binary):
    """Lempel-Ziv (LZ76) production complexity of a 0/1 sequence, normalized by
    n/log2(n). Exhaustive-history parsing via str.find (C-speed) instead of a
    Python char loop, so it runs in <0.2 s on ~17k-bin sequences."""
    s = ''.join('1' if x else '0' for x in binary)
    n = len(s)
    if n < 2:
        return np.nan
    c, i = 0, 0
    while i < n:
        ln = 1
        # longest substring starting at i already seen in s[0:i+ln-1] (overlap allowed)
        while i + ln <= n and s.find(s[i:i + ln], 0, i + ln - 1) != -1:
            ln += 1
        c += 1
        i += ln
    return c / (n / np.log2(n))


def epoch_features(spike_data, sidx, dtfac=fd.DTFAC, order=fd.ORDER, rng=None):
    """All control-panel features for one animal-epoch, on the valid windows used by d2.
    Returns a dict; per-unit metrics are averaged across cells with spikes in-window."""
    rng = rng or np.random.default_rng(0)
    cells = [np.atleast_1d(c.epoch_info[sidx].spiketimes).astype(float)
             for c in spike_data if np.size(c.epoch_info[sidx].spiketimes)]
    feats = {k: np.nan for k in ['Mean_RSU_FR', 'Mean_CV', 'Mean_CV2', 'Mean_LV',
             'Mean_LVR', 'Mean_fano_100ms', 'Mean_fano_200ms', 'Mean_min_ISI',
             'Mean_max_ISI', 'Mean_median_ISI', 'Mean_mode_ISI', 'Mean_std_ISI',
             'lz_complexity_15ms']}
    if not cells:
        return feats
    st = np.sort(np.concatenate(cells))
    dt = dtfac * np.mean(np.diff(st))
    wins = fd.valid_windows(st, dt)[0]
    if len(wins) == 0:
        return feats
    win_dur = float(np.sum(wins[:, 1] - wins[:, 0]))

    per = {k: [] for k in ['fr', 'cv', 'cv2', 'lv', 'lvr', 'f100', 'f200',
                           'min', 'max', 'med', 'mode', 'std']}
    for spk in cells:
        n_in = int(np.sum([(spk >= w0).sum() - (spk >= w1).sum() for w0, w1 in wins]))
        per['fr'].append(n_in / win_dur if win_dur > 0 else np.nan)
        isi = _isis_in_windows(spk, wins)
        if isi.size >= 2:
            per['cv'].append(float(np.std(isi) / np.mean(isi)))
            per['cv2'].append(_cv2(isi)); per['lv'].append(_lv(isi)); per['lvr'].append(_lvr(isi))
            per['min'].append(float(isi.min())); per['max'].append(float(isi.max()))
            per['med'].append(float(np.median(isi))); per['std'].append(float(np.std(isi)))
            per['mode'].append(_mode_isi(isi))
        for binsz, key in zip(FANO_BINS, ['f100', 'f200']):
            c = _counts_in_windows(spk, wins, binsz)
            if c.size >= 2 and c.mean() > 0:
                per[key].append(float(np.var(c) / np.mean(c)))

    nanmean = lambda v: float(np.nanmean(v)) if len(v) else np.nan
    feats.update({'Mean_RSU_FR': nanmean(per['fr']), 'Mean_CV': nanmean(per['cv']),
        'Mean_CV2': nanmean(per['cv2']), 'Mean_LV': nanmean(per['lv']),
        'Mean_LVR': nanmean(per['lvr']), 'Mean_fano_100ms': nanmean(per['f100']),
        'Mean_fano_200ms': nanmean(per['f200']), 'Mean_min_ISI': nanmean(per['min']),
        'Mean_max_ISI': nanmean(per['max']), 'Mean_median_ISI': nanmean(per['med']),
        'Mean_mode_ISI': nanmean(per['mode']), 'Mean_std_ISI': nanmean(per['std'])})

    # population LZ on median-binarized 15 ms pooled count within valid windows
    pop = _counts_in_windows(st, wins, LZ_BIN)
    if pop.size >= 4:
        feats['lz_complexity_15ms'] = _lz76(pop > np.median(pop))
    return feats


def build_feature_table(recordings, seed=33):
    """Per-(animal, block) feature table aligned to ferret_d2.build_table rows."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(fd.N_ANIMALS):
        sd = recordings[i].spike_data
        for s in range(3):
            ep = 2 * (s + 1) - 1
            f = epoch_features(sd, ep, rng=rng)
            f.update(animal_idx=i, block=s + 1)
            rows.append(f)
    return pd.DataFrame(rows)
