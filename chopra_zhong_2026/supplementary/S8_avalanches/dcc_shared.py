"""Code of pool_2hWake_dcc_vs_learning.ipynb (next to this file): avalanches in 2 h pools, one threshold per mouse.

Spikes come from a per-mouse cache of the spike times of every regular-spiking unit (not in this repository: the spike
recordings are available on request). Avalanches and fits use criticality_tumbleweed/ next to this file, a verbatim
copy of the avalanche modules of github.com/hengenlab/criticality_tumbleweed.
"""
import os
import io
import sys
import json
import time
import textwrap
import warnings
import contextlib

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, pearsonr, rankdata

NB_DIR = os.path.dirname(os.path.abspath(__file__))
if NB_DIR not in sys.path:
    sys.path.insert(0, NB_DIR)
import criticality_tumbleweed as cr   # avalanche code (see criticality_tumbleweed/__init__.py)

# ── paths ────────────────────────────────────────────────────────────────────
DATA         = os.path.normpath(os.path.join(NB_DIR, '..', '..', 'data', 'mouse'))
# The spike data are not in this repository (available on request): set SPIKE_CACHE_DIR to the folder holding the
# per-mouse RSU spike cache ({animal}_M1_rsu_spikes_5ms.npz, _neurons.csv, _blocks.csv) and the 300 s window table
# with the spike file of each window (baseline_criticality_df_300sTrunk.pkl; data/mouse/baseline_windows.csv holds
# the same windows without the file names).
CACHE_DIR    = os.environ.get('SPIKE_CACHE_DIR', 'spike_cache_not_public')
DF_PATH      = os.path.join(CACHE_DIR, 'baseline_criticality_df_300sTrunk.pkl')
RESULTS_DIR  = os.path.join(DATA, 'avalanches')            # the fits of every pool (read back if present)
PERF_CSV     = os.path.join(DATA, 'consolidated_animal_performance.csv')
MANIFOLD_CSV = os.path.join(DATA, 'ladder', 'canonical_fixed_per_animal.csv')
PAPER_D2_CSV = os.path.join(DATA, 'baseline_d2', 'd2_summary_300sTrunk_d2_order10_binz15_allWake.csv')
TABLE_DIR    = os.path.join(NB_DIR, 'output')

# ── avalanche settings ───────────────────────────────────────────────────────
CACHE_BIN_MS = 5        # resolution of the spike cache
TRUNK_S      = 300      # length of one d2 trunk
# AV_analysis settings. Avalanches larger than (largest avalanche)^0.8 are excluded before fitting (tails; 1.0 for the
# robustness set without that exclusion). max_time limits each p-value test, so that a pathological pool cannot hold a
# parallel run forever; every pool fitted took far less
AV_PARAMS = dict(bm=20, tm=10, plot=False, nfactor_bm=0, nfactor_tm=0, nfactor_bm_tail=0.8, nfactor_tm_tail=0.8,
                 none_fact=40, max_time=600, verbose=False)
FIT_KEYS = ['alpha', 'xmin', 'xmax', 'beta', 'tmin', 'tmax', 'pre', 'fit', 'dcc', 'P_burst', 'P_t']

# The 18 mice of the paper
PAPER_ANIMALS = [
    'RCC00036', 'RCC00040', 'RCC00041', 'RCC00042', 'RCC00045', 'RCC00052', 'RCC00058', 'RCC00059', 'RCC00083',
    'RCC00094', 'RCC00095', 'RCC00098', 'RCC00100', 'RCC00102', 'RCC00103', 'RCC00105', 'RCC00106', 'RCC00108',
]

# ── learning statistics (as in ../S8_criticality_measures.ipynb) ──────
N_PERM    = 200_000
RNG_SEED  = 2026
NULL_SEED = {13: RNG_SEED + 7, 16: 33}   # same null draws as fig2 (n = 13) and fig1 (n = 16)


def set_plot_style():
    mpl.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'mathtext.default': 'regular',
    })


def quiet(function, *args, **kwargs):
    '''run the avalanche code without its progress prints'''
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# ════════════════════════════════════════════════════════════════════════════
# data
# ════════════════════════════════════════════════════════════════════════════
def load_wake_sleep_df():
    '''every baseline M1 300 s trunk of the d2 analysis whose recording is fully on, whatever the state (wake + sleep):
    the filters of the paper's d2 without the Wake_prop one'''
    df = pd.read_pickle(DF_PATH)
    wake_sleep_df = df[(df['d2_order10_binz15'] < 5) & (df['Mean_LVR'] > 0) & (df['is_fully_on'] == True)
                       & df['status'].str.contains('baseline', na=False)
                       & df['brain_region'].str.contains('M1', na=False)]
    return wake_sleep_df


def load_wake_df():
    '''the 300 s trunks behind the paper's per-animal d2: the trunks of load_wake_sleep_df with Wake_prop > 0.9'''
    wake_sleep_df = load_wake_sleep_df()
    wake_df = wake_sleep_df[wake_sleep_df['Wake_prop'] > 0.9]
    return wake_df


def load_cache(animal):
    '''the cached spike arrays and the neuron / block tables of one mouse (spike data, not public)'''
    arrays = dict(np.load(os.path.join(CACHE_DIR, f'{animal}_M1_rsu_spikes_{CACHE_BIN_MS}ms.npz')))
    neurons = pd.read_csv(os.path.join(CACHE_DIR, f'{animal}_M1_neurons.csv'))
    blocks = pd.read_csv(os.path.join(CACHE_DIR, f'{animal}_M1_blocks.csv'), parse_dates=['block_start'])
    return arrays, neurons, blocks


def mouse_trunk_table(animal, blocks, trunk_df):
    '''the mouse's trunks in trunk_df (load_wake_df or load_wake_sleep_df), with their cache block, in time order'''
    trunks = trunk_df[trunk_df['animal'] == animal].copy()
    file_to_block = {}
    for block, file in zip(blocks['block'], blocks['file']):
        file_to_block[os.path.basename(file)] = block
    trunk_blocks = []
    for path in trunks['neuron_obj_path']:
        trunk_blocks.append(file_to_block[os.path.basename(path)])
    trunks['block'] = trunk_blocks
    trunks['block_start'] = blocks.loc[trunks['block'], 'block_start'].to_numpy()
    trunks['n_rsu'] = blocks.loc[trunks['block'], 'n_rsu'].to_numpy()   # RSUs in the cache (the df's neuron_count is stale in some trunks)
    return trunks.sort_values(['block_start', 'd2_start_infile'])


def network_activity(arrays, neurons, block, start_s, end_s, bin_ms):
    '''number of RSUs that fired in each bin_ms bin of [start_s, end_s) of a block (binarized per RSU, then summed)'''
    k = bin_ms // CACHE_BIN_MS
    first_bin = int(round(start_s * 1000 / CACHE_BIN_MS))
    n_out = int(round((end_s - start_s) * 1000 / bin_ms))
    activity = np.zeros(n_out, dtype=np.int32)
    for j in np.where(neurons['block'] == block)[0]:
        bins = arrays['spike_bins'][arrays['neuron_offsets'][j]:arrays['neuron_offsets'][j + 1]]
        bins = bins[(bins >= first_bin) & (bins < first_bin + n_out * k)] - first_bin
        fired = np.bincount(bins // k, minlength=n_out) > 0
        activity += fired
    return activity


def trunk_activities(animal, trunk_df, bin_ms):
    '''network activity of each of the mouse's trunks in trunk_df (list, time order) and the trunk table'''
    assert bin_ms % CACHE_BIN_MS == 0, f'the bin must be a multiple of the {CACHE_BIN_MS} ms cache'
    arrays, neurons, blocks = load_cache(animal)
    trunks = mouse_trunk_table(animal, blocks, trunk_df)
    activities = []
    for _, trunk in trunks.iterrows():
        activities.append(network_activity(arrays, neurons, trunk['block'], trunk['d2_start_infile'],
                                           trunk['d2_end_infile'], bin_ms))
    return activities, trunks


def avalanche_threshold(activities, perc):
    '''the perc percentile of the network activity of all trunks, computed as get_avalanches does
    (sorted value at round(n * perc))'''
    all_bins = np.sort(np.concatenate(activities))
    return all_bins[round(all_bins.size * perc)]


def avalanches(activities, threshold):
    '''avalanche sizes S and durations T (get_avalanches) of the trunks joined by one empty bin, so that no avalanche
    spans two trunks'''
    pieces = []
    for activity in activities:
        pieces.append(np.zeros(1))
        pieces.append(activity)
    pieces.append(np.zeros(1))
    network = np.concatenate(pieces).astype(float)
    result = quiet(cr.get_avalanches, network, 0, ncells=1, const_threshold=threshold)   # perc is unused with a threshold
    return result['S'], result['T']


def pool_avalanches(activities, threshold, pool_trunks):
    '''(S, T) of each pool of pool_trunks consecutive trunks (time order); the remainder (< 1 pool) is dropped'''
    result = []
    for pool in range(len(activities) // pool_trunks):
        first = pool * pool_trunks
        result.append(avalanches(activities[first:first + pool_trunks], threshold))
    return result


def make_pools(animal, trunk_df, bin_ms, perc, pool_trunks):
    '''the mouse's trunks in trunk_df (wake, or wake + sleep) in time order, grouped into pools of pool_trunks
    consecutive trunks, with one threshold per mouse: the perc percentile of the network activity of all those trunks.
    Returns one row per pool and the (S, T) avalanches of each pool'''
    activities, trunks = trunk_activities(animal, trunk_df, bin_ms)
    threshold = avalanche_threshold(activities, perc)
    mouse_avalanches = pool_avalanches(activities, threshold, pool_trunks)
    rows = []
    for pool in range(len(mouse_avalanches)):
        pool_trunk_table = trunks.iloc[pool * pool_trunks:(pool + 1) * pool_trunks]
        rows.append({'animal': animal, 'pool': pool, 'bin_ms': bin_ms, 'perc': perc, 'threshold': threshold,
                     'first_trunk_time': pool_trunk_table['d2_begin_time'].iloc[0],
                     'last_trunk_time': pool_trunk_table['d2_begin_time'].iloc[-1],
                     'mean_rsu': pool_trunk_table['n_rsu'].mean(),
                     'wake_fraction': pool_trunk_table['Wake_prop'].mean()})
    print(f'{animal}: {len(trunks)} trunks ({len(trunks) * TRUNK_S / 3600:.1f} h) -> {len(mouse_avalanches)} '
          f'pools, {bin_ms} ms, threshold {threshold} ({round(perc * 100)}th percentile)')
    return rows, mouse_avalanches


# ════════════════════════════════════════════════════════════════════════════
# fits
# ════════════════════════════════════════════════════════════════════════════
def run_av_analysis(S, T, flag):
    '''AV_analysis with AV_PARAMS, without its prints and warnings'''
    params = dict(AV_PARAMS)
    params['flag'] = flag
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)   # overflow warnings inside the likelihood
        result = quiet(cr.AV_analysis, S, T, **params)
    plt.close('all')       # pvaluenew opens a figure even with plot=False
    return result


def fit_dcc(S, T, flag, seed=0):
    '''AV_analysis with AV_PARAMS; flag 2 adds the 1000-surrogate power-law tests (P_burst, P_t).
    The fit ranges are checked first (flag 1, a second or two): a range that collapses to one value or less
    (xmax <= xmin or tmax <= tmin; seen at 20 ms with a threshold of 1) is no power law and gives a meaningless DCC,
    and the p-value test fails or does not finish on it, so it raises instead'''
    result = run_av_analysis(S, T, 1)
    if result['xmax'] <= result['xmin'] or result['tmax'] <= result['tmin']:
        raise RuntimeError(f"fit range collapsed: sizes {result['xmin']}-{result['xmax']}, "
                           f"durations {result['tmin']}-{result['tmax']}")
    if flag == 2:
        np.random.seed(seed)   # pvaluenew draws its surrogates from np.random
        result = run_av_analysis(S, T, 2)
    p_burst = np.nan
    p_t = np.nan
    if result['P_burst'] is not None:
        p_burst = result['P_burst']
    if result['P_t'] is not None:
        p_t = result['P_t']
    return {'n_avalanches': len(S), 'alpha': float(result['alpha']), 'xmin': float(result['xmin']),
            'xmax': float(result['xmax']), 'beta': float(result['beta']), 'tmin': float(result['tmin']),
            'tmax': float(result['tmax']), 'pre': float(result['pre']), 'fit': float(result['fit'][0]),
            'dcc': float(result['df']), 'P_burst': p_burst, 'P_t': p_t}


def fit_dcc_or_skip(S, T, flag, seed=0):
    '''fit_dcc; a fit that raises (fmin does not converge in tplfit, a fit range collapses, polyfit gets no durations
    between tmin and tmax, or a p-value test runs past max_time) gets NaN and the error message instead of stopping
    the run'''
    try:
        result = fit_dcc(S, T, flag, seed)
        result['fit_error'] = ''
    except (RuntimeError, TypeError, ValueError) as error:
        result = {'n_avalanches': len(S)}
        for key in FIT_KEYS:
            result[key] = np.nan
        result['fit_error'] = repr(error)
    return result


def fit_pools(pools, avalanche_list, flag, results_csv, n_jobs):
    '''fit_dcc_or_skip of every pool in parallel (seed = pool number, for the surrogate draws). The fit results are
    saved to results_csv and read back on later runs (delete the file to recompute). Returns pools + fit columns'''
    from joblib import Parallel, delayed
    if os.path.exists(results_csv):
        fit_table = pd.read_csv(results_csv)
        fit_table['fit_error'] = fit_table['fit_error'].fillna('')
        print('read', results_csv)
    else:
        os.environ['MPLBACKEND'] = 'Agg'   # worker processes: pvaluenew draws figures, so no GUI backend there
        t0 = time.time()
        jobs = []
        for i, (S, T) in enumerate(avalanche_list):
            jobs.append(delayed(fit_dcc_or_skip)(S, T, flag, i))
        fit_list = Parallel(n_jobs=n_jobs, verbose=10)(jobs)   # verbose: progress messages while it runs
        fit_table = pd.DataFrame(fit_list)
        fit_table.insert(0, 'animal', pools['animal'])
        fit_table.insert(1, 'pool', pools['pool'])
        os.makedirs(os.path.dirname(results_csv), exist_ok=True)
        fit_table.to_csv(results_csv, index=False)
        print(f'{len(fit_table)} pools fitted in {(time.time() - t0) / 60:.1f} min -> {results_csv}')
    same_pools = (len(fit_table) == len(pools) and (fit_table['animal'] == pools['animal']).all()
                  and (fit_table['pool'] == pools['pool']).all())
    assert same_pools, 'cached results are for other pools: delete the results file and rerun'
    fits = pd.concat([pools, fit_table.drop(columns=['animal', 'pool'])], axis=1)
    failed = fits[fits['fit_error'] != '']
    print(f'{len(failed)} of {len(fits)} pools could not be fitted (no DCC):')
    for _, row in failed.iterrows():
        print(f"   {row['animal']} pool {row['pool']}: {row['fit_error']}")
    return add_fit_columns(fits)


def per_mouse_summary(fits):
    '''per mouse: median DCC over its fitted pools and over the pools that pass both power-law tests'''
    rows = []
    for animal in PAPER_ANIMALS:
        all_pools = fits[fits['animal'] == animal]
        mouse = all_pools.dropna(subset=['dcc'])   # pools with a DCC
        passing = mouse[mouse['passes_power_law_tests']]
        median_passing = np.nan
        if len(passing) > 0:
            median_passing = passing['dcc'].median()
        rows.append({'animal': animal, 'pools': len(all_pools), 'pools_fitted': len(mouse),
                     'pools_passing': len(passing),
                     'dcc_median': mouse['dcc'].median(), 'dcc_median_passing': median_passing,
                     'dcc_sd': mouse['dcc'].std(), 'alpha_median': mouse['alpha'].median(),
                     'beta_median': mouse['beta'].median(),
                     'size_fit_decades': mouse['size_fit_decades'].median(),
                     'duration_fit_decades': mouse['duration_fit_decades'].median(),
                     'xmin_at_search_limit': mouse['xmin_at_search_limit'].mean()})
    return pd.DataFrame(rows).set_index('animal')


def add_fit_columns(table):
    '''fit range in decades, whether the size lower bound hit the search limit, and whether both power-law tests pass'''
    table['size_fit_decades'] = np.log10(table['xmax'] / table['xmin'])
    table['duration_fit_decades'] = np.log10(table['tmax'] / table['tmin'])
    table['xmin_at_search_limit'] = table['xmin'] >= AV_PARAMS['bm']
    table['passes_power_law_tests'] = (table['P_burst'] >= 0.05) & (table['P_t'] >= 0.05)
    return table


# ════════════════════════════════════════════════════════════════════════════
# per-mouse bin and threshold (Xu et al. 2024), scored on the 2 h wake pools
# ════════════════════════════════════════════════════════════════════════════
def first_pool_seeds(wake_df, pool_trunks):
    '''number (over all mice, in PAPER_ANIMALS order) of each mouse's first 2 h pool. Pool p of a mouse uses
    first + p as its surrogate seed, as in fit_pools, so a pool gets the same surrogate draws at every bin and
    threshold, and the 40 ms / 35th percentile candidate reproduces pool_2hWake_dcc_vs_learning'''
    seeds = {}
    first = 0
    for animal in PAPER_ANIMALS:
        seeds[animal] = first
        first = first + (wake_df['animal'] == animal).sum() // pool_trunks
    return seeds


def mouse_thresholds(animal, mouse_trunks, bins_ms, percs):
    '''the threshold of each candidate bin and percentile of one mouse (from all its wake trunks)'''
    rows = []
    for bin_ms in bins_ms:
        activities, trunks = trunk_activities(animal, mouse_trunks, bin_ms)
        for perc in percs:
            rows.append({'animal': animal, 'bin_ms': bin_ms, 'perc': perc,
                         'threshold': avalanche_threshold(activities, perc)})
    return rows


def candidate_file(grid_dir, animal, bin_ms, threshold):
    return os.path.join(grid_dir, f'{animal}_bin{bin_ms}ms_threshold{threshold}.csv')


def fit_candidate_pools(animal, mouse_trunks, bin_ms, threshold, pool_trunks, first_seed, flag, out_csv):
    '''fit_dcc_or_skip of every 2 h pool of one mouse at one bin and threshold; saved to out_csv'''
    activities, trunks = trunk_activities(animal, mouse_trunks, bin_ms)
    rows = []
    for pool, (S, T) in enumerate(pool_avalanches(activities, threshold, pool_trunks)):
        row = {'animal': animal, 'pool': pool, 'bin_ms': bin_ms, 'threshold': threshold}
        row.update(fit_dcc_or_skip(S, T, flag, first_seed + pool))
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def pool_grid(wake_df, bins_ms, percs, pool_trunks, flag, grid_dir, n_jobs):
    '''the 2 h pool fits of every candidate bin and threshold percentile of every mouse.
    1. the threshold of each candidate (percentiles that give the same integer threshold share their avalanches);
    2. one parallel job per mouse, bin and distinct threshold fits all the mouse's 2 h pools and writes one file to
       grid_dir. Files already in grid_dir are read, not refitted, so an interrupted run resumes where it stopped.
    Returns the candidates (animal, bin_ms, perc, threshold) and the pool fits'''
    from joblib import Parallel, delayed
    os.makedirs(grid_dir, exist_ok=True)
    os.environ['MPLBACKEND'] = 'Agg'   # worker processes: pvaluenew draws figures, so no GUI backend there

    thresholds_csv = os.path.join(grid_dir, 'thresholds.csv')
    if os.path.exists(thresholds_csv):
        candidates = pd.read_csv(thresholds_csv)
    else:
        jobs = []
        for animal in PAPER_ANIMALS:
            jobs.append(delayed(mouse_thresholds)(animal, wake_df[wake_df['animal'] == animal], bins_ms, percs))
        rows = []
        for mouse_rows in Parallel(n_jobs=n_jobs)(jobs):
            rows.extend(mouse_rows)
        candidates = pd.DataFrame(rows)
        candidates.to_csv(thresholds_csv, index=False)

    seeds = first_pool_seeds(wake_df, pool_trunks)
    distinct = candidates.drop_duplicates(['animal', 'bin_ms', 'threshold']).sort_values('bin_ms')   # slowest first
    jobs = []
    for _, candidate in distinct.iterrows():
        animal = candidate['animal']
        out_csv = candidate_file(grid_dir, animal, candidate['bin_ms'], candidate['threshold'])
        if not os.path.exists(out_csv):
            jobs.append(delayed(fit_candidate_pools)(animal, wake_df[wake_df['animal'] == animal], candidate['bin_ms'],
                                                     candidate['threshold'], pool_trunks, seeds[animal], flag, out_csv))
    print(f'{len(distinct)} distinct (mouse, bin, threshold) candidates; {len(jobs)} still to fit')
    if len(jobs) > 0:
        t0 = time.time()
        Parallel(n_jobs=n_jobs, verbose=10)(jobs)   # verbose: progress messages while it runs
        print(f'fitted in {(time.time() - t0) / 3600:.1f} h')

    tables = []
    for _, candidate in distinct.iterrows():
        tables.append(pd.read_csv(candidate_file(grid_dir, candidate['animal'], candidate['bin_ms'],
                                                 candidate['threshold'])))
    fits = pd.concat(tables, ignore_index=True)
    fits['fit_error'] = fits['fit_error'].fillna('')
    return candidates, add_fit_columns(fits)


def candidate_scores(candidates, fits):
    '''for each mouse and candidate (bin, percentile): the fraction of its 2 h pools that pass both power-law tests
    (pools that could not be fitted count as not passing), the median over its pools of min(P_burst, P_t), and the
    median DCC over its fitted pools and over its passing pools'''
    rows = []
    for _, candidate in candidates.iterrows():
        pools = fits[(fits['animal'] == candidate['animal']) & (fits['bin_ms'] == candidate['bin_ms'])
                     & (fits['threshold'] == candidate['threshold'])]
        fitted = pools.dropna(subset=['dcc'])
        passing = fitted[fitted['passes_power_law_tests']]
        row = dict(candidate)
        row['pools'] = len(pools)
        row['pass_fraction'] = len(passing) / len(pools)
        row['median_min_p'] = np.minimum(pools['P_burst'], pools['P_t']).median()
        row['dcc_median'] = fitted['dcc'].median()
        row['dcc_median_passing'] = passing['dcc'].median()   # NaN when no pool passes
        rows.append(row)
    return pd.DataFrame(rows)


def choose_params(scores):
    '''one candidate per mouse: the highest fraction of 2 h pools passing both power-law tests. Ties go to the higher
    median min(P_burst, P_t), then to the default 40 ms / 35th percentile, then to the smaller bin and the higher
    percentile. Returns one row per mouse (index animal)'''
    scores = scores.copy()
    scores['is_default'] = (scores['bin_ms'] == 40) & np.isclose(scores['perc'], 0.35)
    chosen_rows = []
    for animal in PAPER_ANIMALS:
        mouse = scores[scores['animal'] == animal]
        mouse = mouse.sort_values(['pass_fraction', 'median_min_p', 'is_default', 'bin_ms', 'perc'],
                                  ascending=[False, False, False, True, False])
        chosen_rows.append(mouse.iloc[0])
    return pd.DataFrame(chosen_rows).set_index('animal').infer_objects()


def default_params(scores):
    '''the 40 ms / 35th percentile candidate of each mouse (index animal)'''
    default = scores[(scores['bin_ms'] == 40) & np.isclose(scores['perc'], 0.35)]
    return default.set_index('animal').loc[PAPER_ANIMALS]


def pools_at(fits, settings):
    '''the pool fits of one candidate per mouse (settings: index animal, columns bin_ms and threshold)'''
    tables = []
    for animal in PAPER_ANIMALS:
        mouse = fits[(fits['animal'] == animal) & (fits['bin_ms'] == settings.loc[animal, 'bin_ms'])
                     & (fits['threshold'] == settings.loc[animal, 'threshold'])]
        tables.append(mouse)
    return pd.concat(tables, ignore_index=True)


def plot_selection(scores, chosen, bins_ms, percs):
    '''per mouse: fraction of 2 h pools passing both power-law tests for each bin and percentile (θ = the integer
    threshold); black box = chosen'''
    fig, axes = plt.subplots(3, 6, figsize=(13, 6.4), constrained_layout=True, sharex=True, sharey=True)
    for ax, animal in zip(axes.flat, PAPER_ANIMALS):
        mouse = scores[scores['animal'] == animal]
        fraction = np.full((len(percs), len(bins_ms)), np.nan)
        for _, row in mouse.iterrows():
            i = percs.index(row['perc'])
            j = bins_ms.index(row['bin_ms'])
            fraction[i, j] = row['pass_fraction']
            text_colour = 'black'
            if row['pass_fraction'] > 0.6:
                text_colour = 'white'
            ax.text(j, i, f"{row['pass_fraction']:.2f}\nθ={row['threshold']:.0f}", ha='center', va='center',
                    fontsize=5.5, color=text_colour)
        image = ax.imshow(fraction, cmap='Greens', vmin=0, vmax=1, aspect='auto', origin='lower')
        i = percs.index(chosen.loc[animal, 'perc'])
        j = bins_ms.index(chosen.loc[animal, 'bin_ms'])
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec='black', lw=2))
        ax.set_title(animal, fontsize=8)
        ax.set_xticks(range(len(bins_ms)), bins_ms, fontsize=6.5)
        percentile_labels = []
        for perc in percs:
            percentile_labels.append(f'{round(perc * 100)}th')
        ax.set_yticks(range(len(percs)), percentile_labels, fontsize=6.5)
    for ax in axes[-1]:
        ax.set_xlabel('bin (ms)', fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel('threshold', fontsize=7)
    fig.colorbar(image, ax=axes, shrink=0.6, label='fraction of 2 h pools passing both power-law tests')
    return fig


# ════════════════════════════════════════════════════════════════════════════
# plots of the fits
# ════════════════════════════════════════════════════════════════════════════
def pdf_of(values):
    '''values and their probability (each distinct value)'''
    distinct, counts = np.unique(values, return_counts=True)
    return distinct, counts / counts.sum()


def power_law_line(ax, values, probabilities, exponent, low, high):
    '''a power law with the fitted exponent over [low, high], anchored to the data at low'''
    anchor = probabilities[np.argmin(np.abs(values - low))]
    x = np.array([low, high])
    ax.loglog(x, anchor * (x / low) ** (-exponent), color='crimson', lw=1.6)
    ax.axvline(low, color='0.6', ls=':', lw=1)
    ax.axvline(high, color='0.6', ls=':', lw=1)


def plot_fits(axes, animal, S, T, fit, bin_ms, title_extra=''):
    '''size distribution, duration distribution and <S>(T) of one mouse, with the fitted and predicted slopes'''
    s_values, s_prob = pdf_of(S)
    axes[0].loglog(s_values, s_prob, '.', ms=3, color='0.45')
    power_law_line(axes[0], s_values, s_prob, fit['alpha'], fit['xmin'], fit['xmax'])
    axes[0].set_title(f"{animal}{title_extra}: size α = {fit['alpha']:.2f} [{fit['xmin']:.0f}–{fit['xmax']:.0f}]",
                      fontsize=8)
    t_values, t_prob = pdf_of(T)
    axes[1].loglog(t_values * bin_ms, t_prob, '.', ms=3, color='0.45')
    power_law_line(axes[1], t_values * bin_ms, t_prob, fit['beta'], fit['tmin'] * bin_ms, fit['tmax'] * bin_ms)
    axes[1].set_title(f"duration β = {fit['beta']:.2f} [{fit['tmin']:.0f}–{fit['tmax']:.0f} bins]", fontsize=8)
    durations = np.unique(T)
    mean_size = []
    for duration in durations:
        mean_size.append(np.mean(S[T == duration]))
    mean_size = np.array(mean_size)
    axes[2].loglog(durations * bin_ms, mean_size, '.', ms=3, color='0.45')
    in_range = (durations > fit['tmin']) & (durations < fit['tmax'])   # the durations the slope was fitted on
    if not in_range.any():
        in_range = durations >= fit['tmin']
    anchor_t = durations[in_range][0]
    anchor_s = mean_size[in_range][0]
    x = np.array([durations.min(), durations.max()])
    axes[2].loglog(x * bin_ms, anchor_s * (x / anchor_t) ** fit['fit'], color='crimson', lw=1.4,
                   label=f"fitted {fit['fit']:.2f}")
    axes[2].loglog(x * bin_ms, anchor_s * (x / anchor_t) ** fit['pre'], '--', color='royalblue', lw=1.4,
                   label=f"predicted {fit['pre']:.2f}")
    axes[2].set_title(f"DCC = {fit['dcc']:.3f}", fontsize=8)
    axes[2].legend(fontsize=6.5, frameon=False)
    axes[0].set_ylabel('P(S)', fontsize=7)
    axes[1].set_ylabel('P(T)', fontsize=7)
    axes[2].set_ylabel(r'$\langle S \rangle$(T)', fontsize=7)
    for ax in axes:
        ax.tick_params(labelsize=6.5)
        sns.despine(ax=ax)


# ════════════════════════════════════════════════════════════════════════════
# stability of a mouse's DCC across windows
# ════════════════════════════════════════════════════════════════════════════
# def reliability(table, value_column, order_columns):
#     '''split-half r (odd vs even units in time order), Spearman-Brown, split-half Spearman rho and its permutation p,
#     within-mouse SD, between-mouse SD'''
#     halves = []
#     within = []
#     medians = []
#     for animal in PAPER_ANIMALS:
#         mouse = table[table['animal'] == animal].sort_values(order_columns)
#         values = mouse[value_column].to_numpy()
#         if len(values) == 0:   # e.g. no pool of this mouse passes the power-law tests
#             continue
#         medians.append(np.median(values))
#         if len(values) >= 2:
#             within.append(np.std(values, ddof=1))
#         if len(values) >= 4:
#             halves.append((np.median(values[0::2]), np.median(values[1::2])))
#     halves = np.array(halves)
#     r = pearsonr(halves[:, 0], halves[:, 1])[0]
#     first_half = pd.Series(halves[:, 0])
#     second_half = pd.Series(halves[:, 1])
#     rho = spearmanr(first_half, second_half)[0]   # rank version of r
#     return {'mice in split-half': len(halves), 'split-half r': r, 'Spearman-Brown': 2 * r / (1 + r),
#             'split-half Spearman rho': rho,
#             'split-half Spearman p': spearman_p(first_half, second_half, rho),   # permutation p, as for learning
#             'within-mouse SD': np.mean(within), 'between-mouse SD': np.std(medians, ddof=1),
#             'between / within': np.std(medians, ddof=1) / np.mean(within)}


def reliability(table, value_column, order_columns):
    '''test-retest across mice, split as in ../../fig1_prey_capture/fig1E_S3_baseline_setpoint.ipynb (section 4):
    each mouse's units (pools or windows) in time order are split by count into a first half (the first len // 2 units)
    and a second half (the rest, which gets the extra unit when the count is odd), and each half is summarized by its
    median. Returns the split-half r, Spearman-Brown, the split-half Spearman rho and its permutation p, the
    within-mouse SD and the between-mouse SD'''
    first_half_values = []
    second_half_values = []
    within = []
    medians = []
    for animal in PAPER_ANIMALS:
        mouse = table[table['animal'] == animal].sort_values(order_columns)
        values = mouse[value_column].to_numpy()
        if len(values) == 0:   # e.g. no pool of this mouse passes the power-law tests
            continue
        medians.append(np.median(values))
        if len(values) >= 2:
            within.append(np.std(values, ddof=1))
        if len(values) >= 4:   # at least two units in each half
            middle = len(values) // 2
            first_half_values.append(np.median(values[:middle]))
            second_half_values.append(np.median(values[middle:]))
    first_half = pd.Series(first_half_values)
    second_half = pd.Series(second_half_values)
    r = pearsonr(first_half, second_half)[0]
    rho = spearmanr(first_half, second_half)[0]   # rank version of r
    return {'mice in split-half': len(first_half), 'split-half r': r, 'Spearman-Brown': 2 * r / (1 + r),
            'split-half Spearman rho': rho,
            'Spearman-Brown (rho)': 2 * rho / (1 + rho),   # full-length reliability from the rank split-half
            'split-half Spearman p': spearman_p(first_half, second_half, rho),   # permutation p, as for learning
            'within-mouse SD': np.mean(within), 'between-mouse SD': np.std(medians, ddof=1),
            'between / within': np.std(medians, ddof=1) / np.mean(within)}


# ════════════════════════════════════════════════════════════════════════════
# association with learning (outcomes, cohorts and statistics of ../S8_criticality_measures.ipynb)
# ════════════════════════════════════════════════════════════════════════════
def paper_d2():
    '''the paper's per-animal d2 (mean over its 300 s wake trunks)'''
    d2_table = pd.read_csv(PAPER_D2_CSV, index_col='animal').loc[PAPER_ANIMALS]
    d2_mean = []
    for windows in d2_table['d2_list']:
        d2_mean.append(np.mean(json.loads(windows)))
    return pd.Series(d2_mean, index=PAPER_ANIMALS)


def learning_outcomes():
    '''label: (per-animal outcome, its index is the cohort; expected sign of rho with distance to criticality)'''
    perf = pd.read_csv(PERF_CSV, index_col='animal')
    prey = perf.index[perf['in_prey_capture_cohort']]
    ladder = perf.index[perf['in_ladder_cohort']]
    manifold = pd.read_csv(MANIFOLD_CSV, index_col=0)
    return {
        'Prey-capture learning PC1 (Fig 1H)': (perf.loc[prey, 'prey_capture_learning_pc1'], -1),
        'Day-1 median capture time (Fig 1G)': (perf.loc[prey, 'day1_median_capture_time_s'], +1),
        'Ladder early learning PC1 (Fig 2D)': (perf.loc[ladder, 'ladder_early_learning_pc1'], -1),
        'Ladder late learning PC1 (Fig 2G)':  (perf.loc[ladder, 'ladder_late_learning_speed_pc1'], -1),
        'ALL/TW manifold ratio':              (manifold.loc[ladder, 'ratio_fixed'], -1),
    }


_permutations = {}
def permutations(n):
    '''the N_PERM random permutations of n animals behind the permutation nulls, cached per n'''
    if n not in _permutations:
        _permutations[n] = np.argsort(np.random.default_rng(NULL_SEED.get(n, RNG_SEED)).random((N_PERM, n)), axis=1)
    return _permutations[n]


_null = {}
def rho2_null(n):
    '''Spearman rho^2 under H0 for n animals (no ties), cached per n'''
    if n not in _null:
        P = permutations(n)
        _null[n] = (1 - 6 * ((P - np.arange(n)) ** 2).sum(axis=1) / (n * (n ** 2 - 1))) ** 2
    return _null[n]


def permutation_p(rho, n):
    '''fraction of null rho^2 at least as large as the observed one (1e-12 absorbs float rounding of exact ties)'''
    return np.mean(rho2_null(n) >= rho ** 2 - 1e-12)


def permutation_p_ties(x, y):
    '''the same permutation test when x or y has tied values (the shared null above assumes none): Spearman rho is the
    Pearson r of the average ranks, and the null permutes the ranks of y with the same random permutations'''
    rank_x = rankdata(x) - (len(x) + 1) / 2
    rank_y = rankdata(y) - (len(y) + 1) / 2
    scale = np.sqrt(np.sum(rank_x ** 2) * np.sum(rank_y ** 2))
    rho = np.sum(rank_x * rank_y) / scale
    null = (rank_y[permutations(len(y))] @ rank_x) / scale
    return np.mean(null ** 2 >= rho ** 2 - 1e-12)


def spearman_p(x, y, rho):
    '''permutation p of Spearman rho: the shared null without ties, the tie-aware one with ties'''
    if x.nunique() == len(x) and y.nunique() == len(y):
        return permutation_p(rho, len(x))
    return permutation_p_ties(x.to_numpy(), y.to_numpy())


def learning_table(row_values, row_labels, closeness_rows=()):
    '''d2 (first row) and each measure in row_values (column -> per-animal Series) against d2 and the learning
    outcomes. closeness_rows: measures for which a larger value means closer to criticality (e.g. a longer power-law
    fit), so their expected signs are the opposite of d2's. Returns the long table and the measure labels'''
    distance = pd.DataFrame({'d2': paper_d2()})
    for column, values in row_values.items():
        distance[column] = values.loc[PAPER_ANIMALS]
    measures = {'d2': 'd₂ (paper: AR 10, 15 ms)'}
    measures.update(row_labels)
    outcomes = learning_outcomes()

    rows = []
    for column in measures:
        direction = 1        # distance to criticality, like d2
        if column in closeness_rows:
            direction = -1   # closeness to criticality
        # rank agreement with d2 (all mice with a value)
        x = distance[column].dropna()
        d2 = distance.loc[x.index, 'd2']
        rho = spearmanr(x, d2)[0]
        rows.append({'measure': column, 'outcome': 'Agreement with d2', 'n': len(x), 'rho': rho,
                     'p': spearman_p(x, d2, rho), 'expected_direction': rho * direction > 0})
        for label, (outcome, expected_sign) in outcomes.items():
            if label == 'ALL/TW manifold ratio':
                continue   # the ratio enters only through its Fig 2J statistic below (log-log Pearson r)
            y = outcome.dropna()
            x = distance.loc[y.index, column].dropna()
            y = y.loc[x.index]
            rho = spearmanr(x, y)[0]
            rows.append({'measure': column, 'outcome': label, 'n': len(y), 'rho': rho,
                         'p': spearman_p(x, y, rho), 'expected_direction': np.sign(rho) == expected_sign * direction})
        # Fig 2J statistic for the ALL/TW ratio: log-log Pearson, parametric p
        ratio = outcomes['ALL/TW manifold ratio'][0].dropna()
        x = distance.loc[ratio.index, column].dropna()
        r, p = pearsonr(np.log10(x), np.log10(ratio.loc[x.index]))
        rows.append({'measure': column, 'outcome': 'ALL/TW manifold ratio r (Fig 2J)', 'n': len(x), 'rho': r, 'p': p,
                     'expected_direction': r * direction < 0})
    assoc = pd.DataFrame(rows)
    return assoc, measures


def wide_tables(assoc, measures):
    '''rho, p and n as measure x outcome tables'''
    columns = list(assoc['outcome'].unique())
    rho_table = assoc.pivot(index='measure', columns='outcome', values='rho').loc[list(measures), columns]
    p_table = assoc.pivot(index='measure', columns='outcome', values='p').loc[list(measures), columns]
    n_table = assoc.pivot(index='measure', columns='outcome', values='n').loc[list(measures), columns]
    return rho_table, p_table, n_table


def stars(p):
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return ''


def plot_learning_heatmap(rho_table, p_table, measures, title):
    '''signed rho per measure (rows) and outcome (columns); numbers and stars where p < 0.05; yellow box = d2'''
    columns = list(rho_table.columns)
    fig, ax = plt.subplots(figsize=(8.2, 0.75 + 0.48 * len(measures)), constrained_layout=True)
    colours = rho_table.to_numpy().astype(float).copy()
    colours[0, 0] = np.nan   # d2 vs itself
    cmap = sns.color_palette('vlag', as_cmap=True).copy()
    cmap.set_bad('white')
    im = ax.imshow(np.ma.masked_invalid(colours), cmap=cmap, vmin=-1, vmax=1, aspect='auto')
    ax.add_patch(mpl.patches.Rectangle((-0.5, -0.5), 1, 1, fill=False, hatch='////', ec='0.6', lw=0, zorder=3))
    for i in range(rho_table.shape[0]):
        for j in range(rho_table.shape[1]):
            if (i, j) == (0, 0) or p_table.iat[i, j] >= 0.05:
                continue
            text_colour = '#0b0b0b'
            if abs(rho_table.iat[i, j]) > 0.6:
                text_colour = 'white'
            ax.text(j, i, f'{rho_table.iat[i, j]:+.2f}{stars(p_table.iat[i, j])}', ha='center', va='center',
                    fontsize=8, color=text_colour, zorder=4)
    ax.axvline(0.5, color='0.25', lw=1.5)   # agreement with d2 | learning
    ax.set_xticks(np.arange(-0.5, rho_table.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, rho_table.shape[0]), minor=True)
    ax.grid(which='minor', color='white', lw=1.5)
    ax.tick_params(which='both', length=0, labelsize=7.5)
    column_labels = []
    for column in columns:
        column_labels.append(textwrap.fill(column, 14))
    row_labels = []
    for column in rho_table.index:
        row_labels.append(textwrap.fill(measures[column].replace('d₂', '$d_2$'), 34))
    ax.set_xticks(range(len(columns)), column_labels)
    ax.set_yticks(range(len(measures)), row_labels, fontsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.add_patch(mpl.patches.Rectangle((-0.5, -0.5), len(columns), 1, fill=False, ec='#FFC000', lw=2.5,
                                       clip_on=False, zorder=5))   # the paper's d2
    cb = fig.colorbar(im, ax=ax, shrink=0.7, aspect=20)
    cb.outline.set_visible(False)
    cb.set_label('Spearman ρ (Fig 2J column: log–log Pearson r)', fontsize=8)
    ax.set_title(title, fontsize=8.5)
    return fig


def save_learning(assoc, measures, fig, notebook_name):
    '''the table behind the heatmap -> output/{notebook_name}.csv; the figure -> {notebook_name}.pdf'''
    os.makedirs(TABLE_DIR, exist_ok=True)
    figure_table = assoc.copy()
    figure_table['label'] = figure_table['measure'].map(measures)
    figure_table.to_csv(os.path.join(TABLE_DIR, f'{notebook_name}.csv'), index=False)
    fig.savefig(os.path.join(NB_DIR, f'{notebook_name}.pdf'), bbox_inches='tight')
