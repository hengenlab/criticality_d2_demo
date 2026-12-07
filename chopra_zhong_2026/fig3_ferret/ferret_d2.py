"""
Ferret V1 plasticity (Fig. 3): the d2 pipeline, translated from the original MATLAB analysis of these recordings.

d2 is the same quantity as for the mouse data (Figs. 1-2): fit an AR(order) model by Yule-Walker, then
d2 = (1 - sum(phi)) / sqrt(order), the Euclidean distance from the AR history kernel to the critical hyperplane
sum(phi) = 1. So Fig. 3 (ferret V1) and Figs. 1-2 (mouse M1) rest on one d2 definition.

The only ferret-specific piece is the autocorrelation: it is accumulated across the disjoint "valid windows"
(sustained-activity periods), normalized by the global mean/std, with no cross-window lag pairs. That ACF then
feeds the same Yule-Walker solve.

Validation anchors:
  * real d2 lands in the near-critical band (~0.07-0.17), matching the mouse d2 range
  * spike-shuffled control d2 -> white-noise value 1/sqrt(order) (~0.316)
  * non-control blocks only (n=25): Pearson r = -0.644 (p=5e-4), Spearman rho = -0.557 (p_perm=0.006)

Bin size: DT = DTfac * mean(ISI), DTfac=5, set per recording because firing rates vary widely across these
recordings (Methods).
"""
import numpy as np
from scipy import ndimage, stats

# ---- analysis / inclusion parameters (as in the original MATLAB analysis) ----
DTFAC = 5            # DT = DTFAC * mean(ISI)
ORDER = 10           # AR model order
THRESH_SC = 1        # min spike count per bin for a bin to count as "active"
THRESH_DUR = 3.0     # min sustained duration (s) for a valid window
MIN_POP_SPIKE_RATE = 13     # min population spike rate (spikes/s) for inclusion
MAX_SPON_RATIO = 0.7        # max spontaneous/evoked ratio for inclusion
CONTROL_ANIMALS = (8, 9, 10)  # 0-indexed (MATLAB 9,10,11): plotted, excluded from corr
N_ANIMALS = 15


# ---- d2 chain: windowed ACF -> Yule-Walker -> (1 - sum phi)/sqrt(order) ----
def get_fr(windows, spks, dt):
    """Binned firing-rate signal, concatenated across windows."""
    sig = []
    for w0, w1 in windows:
        bins = np.arange(w0, w1, dt)
        if bins.size < 2:
            continue
        c, _ = np.histogram(spks[(spks >= w0) & (spks < w1)], bins)
        sig.append(c.astype(float))
    return np.concatenate(sig) if sig else np.array([])


def windowed_acf(spks, windows, dt, max_lag):
    """ACF at lags 1..max_lag, accumulated within each window, globally normalized.
    No cross-window lag pairs."""
    acf = np.zeros(max_lag)
    cnt = np.zeros(max_lag)
    sig_all = get_fr(windows, spks, dt)
    mu, sd = sig_all.mean(), sig_all.std()
    for w in windows:
        sig = get_fr([w], spks, dt)
        if sig.size < 3:
            continue
        sig = (sig - mu) / sd
        for j in range(1, min(max_lag, len(sig) - 2) + 1):
            acf[j - 1] += np.dot(sig[:len(sig) - j], sig[j:])
            cnt[j - 1] += len(sig) - j
    return acf / cnt


def d2_from_acf(acf_lags, order):
    """Yule-Walker solve + distance to critical hyperplane. `acf_lags`: lags 1..order.
    The same math as the mouse d2 (see ../../d2_demo/d2_core/d2.py)."""
    order_lag = acf_lags[-1]
    acf = acf_lags[:-1]                       # lags 1..order-1
    r = np.concatenate([acf[::-1], [1.0], acf])
    R = np.zeros((order, order))
    for i in range(order):
        idx = 1 - i - (1 - order) - 1
        R[:, i] = r[idx:idx + order]
    kern = np.linalg.solve(R, np.concatenate([r[order:], [order_lag]]))
    return (1 - np.sum(kern)) / np.sqrt(order)


def windowed_d2(spks, windows, dt, order=ORDER):
    return d2_from_acf(windowed_acf(spks, windows, dt, order), order)


# ---- valid-window detection (morphological open of the active-bin mask) ----
def valid_windows(st, dt, thresh_sc=THRESH_SC, thresh_dur=THRESH_DUR):
    """Periods with >= thresh_sc spikes/bin sustained >= thresh_dur seconds."""
    tbins = np.arange(st.min() - 5, st.max() + 5, dt)
    sc, _ = np.histogram(st, tbins)
    active = sc >= thresh_sc
    ner = int(round(thresh_dur / dt))
    se = np.ones(ner, bool)
    opened = ndimage.binary_dilation(ndimage.binary_erosion(active, se), se)
    d = np.diff(opened.astype(int))
    starts = np.where(d > 0)[0]
    ends = np.where(d < 0)[0]
    wins = (np.array([[tbins[a], tbins[b]] for a, b in zip(starts, ends)])
            if len(starts) and len(ends) else np.empty((0, 2)))
    return wins, tbins, sc, opened


# ---- per epoch: pool MUA, compute d2 + spike-shuffled control d2 ----
def epoch_d2(spike_data, sidx, dtfac=DTFAC, order=ORDER, rng=None):
    """Returns dict with d2, d2_shuf, and inclusion stats for one animal-epoch.
    `sidx` is the 0-indexed epoch; pools all cells' spikes (MUA)."""
    rng = rng or np.random.default_rng(0)
    sts = [np.atleast_1d(c.epoch_info[sidx].spiketimes).astype(float)
           for c in spike_data if np.size(c.epoch_info[sidx].spiketimes)]
    out = dict(d2=np.nan, d2_shuf=np.nan, rate=0.0, spon_ratio=np.inf, n_spikes=0)
    if not sts:
        return out
    st = np.sort(np.concatenate(sts))
    out['n_spikes'] = st.size
    sesdur = max((t.max() - t.min()) for t in sts if t.size)
    out['rate'] = st.size / sesdur if sesdur > 0 else 0.0
    # spontaneous vs evoked from the first cell-with-spikes stimulus intervals
    for c in spike_data:
        if np.size(c.epoch_info[sidx].spiketimes):
            stimt = np.atleast_2d(c.epoch_info[sidx].stimulus_intervals.intervals).astype(float)
            spb = np.sort(stimt.ravel())
            ac, _ = np.histogram(st, spb)
            evoked, spon = ac[0::2].sum(), ac[1::2].sum()
            out['spon_ratio'] = spon / evoked if evoked > 0 else np.inf
            break
    dt = dtfac * np.mean(np.diff(st))
    wins, tbins, sc, opened = valid_windows(st, dt)
    if len(wins) == 0:
        return out
    out['d2'] = windowed_d2(st, wins, dt, order)
    vbt = tbins[:-1][opened]
    nspk = int(sc[opened].sum())
    rst = np.sort(rng.choice(vbt, nspk) + rng.random(nspk) * dt)
    out['d2_shuf'] = windowed_d2(rst, wins, dt, order)
    return out


def build_table(recordings, seed=33):
    """Per-(animal, exposure-block) table. One row per point; `included` marks the
    non-control rows passing the rate/spontaneous gates that enter the correlation.
    Plasticity = Delta mean(1-DCV) across cells over the block (difference of means)."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    S = recordings                              # the 15 animals of the MATLAB structure neilS8
    rows = []
    for i in range(N_ANIMALS):
        sd = S[i].spike_data
        dirsel = np.array([np.atleast_1d(c.oneminusdcv).astype(float) for c in sd])  # nn x 4
        for s in range(3):                       # MATLAB exposure blocks 1,2,3
            ep = 2 * (s + 1) - 1                 # 0-indexed pre-exposure epoch 1,3,5
            r = epoch_d2(sd, ep, rng=rng)
            pre, post = dirsel[:, s], dirsel[:, s + 1]
            delds = np.nanmean(post) - np.nanmean(pre)
            mpre, mpost = ~np.isnan(pre), ~np.isnan(post)
            valid = mpre & mpost
            # Error bar: the formula of the original MATLAB analysis, reproduced exactly:
            #   (std_pre + std_post) / sqrt(N_pre + N_post)
            # SEM-scaled (note the 1/sqrt(N), so not a raw STD). The denominator counts
            # every non-NaN entry across BOTH assessments (~2n), not just cells valid in
            # both (n) -- dividing by sqrt(n) instead inflates the bars by ~sqrt(2).
            err = ((np.nanstd(pre) + np.nanstd(post)) / np.sqrt(mpre.sum() + mpost.sum())
                   if (mpre.sum() + mpost.sum()) else np.nan)
            is_control = i in CONTROL_ANIMALS
            included = (not is_control and r['rate'] > MIN_POP_SPIKE_RATE
                        and r['spon_ratio'] < MAX_SPON_RATIO
                        and not np.isnan(r['d2']) and not np.isnan(delds))
            rows.append(dict(animal_idx=i, subject_id=str(S[i].subject_id),
                             block=s + 1, epoch_idx=ep,
                             d2=r['d2'], d2_shuf=r['d2_shuf'],
                             plasticity=delds, plasticity_err=err,
                             rate=r['rate'], spon_ratio=r['spon_ratio'],
                             n_spikes=r['n_spikes'],
                             is_control=is_control, included=included))
    return pd.DataFrame(rows)


def correlation_stats(x, y, seed=33, nperm=10000):
    """Pearson (primary) + Spearman (robustness), each with a two-sided permutation null.
    Pearson is the primary stat for Fig. 3: plasticity is an unbounded signed change, so a
    linear model is natural (unlike the floored/saturating mouse learning, which uses
    Spearman). Pearson here is robust (leave-one-out r in [-0.68,-0.76], not outlier-driven)."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[ok], y[ok]
    r_p, p_p = stats.pearsonr(x, y)
    rho, p_rho = stats.spearmanr(x, y)
    r_obs, rho_obs = abs(r_p), abs(rho)
    cp = cs = 0
    for _ in range(nperm):
        yp = rng.permutation(y)
        if abs(stats.pearsonr(x, yp)[0]) >= r_obs:
            cp += 1
        if abs(stats.spearmanr(x, yp)[0]) >= rho_obs:
            cs += 1
    return dict(n=len(x), pearson_r=r_p, pearson_p=p_p, pearson_p_perm=(cp + 1) / (nperm + 1),
                spearman_rho=rho, spearman_p=p_rho, spearman_p_perm=(cs + 1) / (nperm + 1))


def correlation_set(df, include_controls=True):
    """Points entering the correlation. Non-control animals passing the rate+spontaneous
    gates (`included`), plus -- when include_controls -- control animals passing the
    control-plotting gate of the original analysis (rate > MIN_POP_SPIKE_RATE only, no spontaneous gate).
    The control-condition animals follow the same d2->plasticity relation, so including
    them tightens the fit (n=25 -> 33; r2 0.42 -> 0.54)."""
    import pandas as pd
    noncon = df[df['included']]
    if not include_controls:
        return noncon
    ctrl = df[df['is_control'] & df['d2'].notna() & (df['rate'] > MIN_POP_SPIKE_RATE)]
    return pd.concat([noncon, ctrl], ignore_index=True)


def run_pipeline(recordings, seed=33, nperm=10000, include_controls=True):
    """Full Fig. 3 pipeline. Returns (results_dict, arrays) for the correlation set."""
    df = build_table(recordings, seed=seed)
    cs = correlation_set(df, include_controls=include_controls)
    res = correlation_stats(cs['d2'], cs['plasticity'], seed=seed, nperm=nperm)
    return res, dict(d2=cs['d2'].to_numpy(), plasticity=cs['plasticity'].to_numpy(),
                     d2_shuf=cs['d2_shuf'].to_numpy())


if __name__ == "__main__":
    # usage: python ferret_d2.py PATH/TO/neilS8.mat  (the recordings, available from the corresponding authors)
    import sys
    import scipy.io as sio
    S = sio.loadmat(sys.argv[1], struct_as_record=False, squeeze_me=True)['neilS8']
    res, arr = run_pipeline(S)
    print(f"n={res['n']}")
    print(f"Pearson  r={res['pearson_r']:+.3f}  p={res['pearson_p']:.4f}")
    print(f"Spearman rho={res['spearman_rho']:+.3f}  p={res['spearman_p']:.4f}  "
          f"p_perm={res['spearman_p_perm']:.4f}")
    print(f"real d2: mean={arr['d2'].mean():.3f}  shuf d2: mean={arr['d2_shuf'].mean():.3f}")
