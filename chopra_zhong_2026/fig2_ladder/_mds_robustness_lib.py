"""Embedding + manifold-area estimators for MDS_robustness_windows.ipynb.

Everything here is module-level so it pickles under multiprocessing 'spawn'
(Windows). The pipeline being stress-tested is the one behind Fig. 2I-J (fig2IJ_manifold.ipynb,
section on the embedding): 2-D metric SMACOF MDS of the first-200 ALL NW distance matrix
(random_state=MDS_SEED, default 42; n_init=10, max_iter=500), area of all 200 points
(ALL) and of the trot/walk subset in the same embedding (TW), ratio = ALL/TW. Also the quality of each
embedding (Kruskal stress-1, Shepard correlation).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')        # one BLAS thread per worker
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import multiprocessing
import pickle
import time
import warnings
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.manifold import MDS


# ── Embedding ─────────────────────────────────────────────────────────────────
def smacof(D, dim, seed, n_init=10, max_iter=500):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mds = MDS(n_components=dim, dissimilarity='precomputed', random_state=seed,
                  n_init=n_init, max_iter=max_iter, normalized_stress='auto')
        return mds.fit_transform(D)


def embedding_quality(D, coords):
    """Kruskal stress-1 (same formula as in fig2IJ_manifold.ipynb) and the Shepard rank correlation between the
    NW distances and the distances in the embedding."""
    iu = np.triu_indices(len(D), k=1)
    d_emb = pdist(coords)
    d_nw = D[iu]
    stress1 = float(np.sqrt(np.sum((d_nw - d_emb) ** 2) / np.sum(d_emb ** 2)))
    shepard = float(spearmanr(d_nw, d_emb)[0])
    return stress1, shepard


# ── Area estimators on a point cloud ──────────────────────────────────────────
def _hull(c):
    try:
        return float(ConvexHull(c).volume)
    except (QhullError, ValueError):
        return np.nan


def _trim(c, frac):
    """Drop the `frac` of points farthest from the cloud's own centroid."""
    r = np.sqrt(((c - c.mean(0)) ** 2).sum(1))
    keep = r <= np.quantile(r, 1 - frac)
    return c[keep]


def cloud_metrics(c, rng=None, match_n=None):
    out = {}
    out['hull'] = _hull(c)
    out['hull_trim5'] = _hull(_trim(c, 0.05))
    cov = np.cov(c.T)
    out['cov_ellipse'] = float(np.sqrt(max(np.linalg.det(cov), 0)))   # ∝ 1-SD ellipse area
    if match_n is not None and rng is not None:
        # Size-matched hull: mean hull of random size-`match_n` subsets → removes the
        # sample-size advantage of the 200-point ALL cloud over the n_TW-point TW cloud.
        vals = [_hull(c[rng.choice(len(c), match_n, replace=False)]) for _ in range(50)]
        out['hull_rarefied'] = float(np.nanmean(vals))
    return out


# ── Per-(penalty setting, animal) worker ──────────────────────────────────────
def analyse_one(task):
    """task = dict(cfg=..., animal=..., D=square ndarray, tw_mask=bool ndarray, seed=int).
    Returns dict(rows=one row per area estimator: dict(cfg, animal, metric, ALL, TW),
                 quality=dict(cfg, animal, stress1, shepard_rho) of the 2-D embedding)."""
    cfg, a, D, mask = task['cfg'], task['animal'], task['D'], task['tw_mask']
    coords = smacof(D, 2, seed=task['seed'])
    rng = np.random.default_rng(12345)
    m_all = cloud_metrics(coords, rng=rng, match_n=int(mask.sum()))
    m_tw = cloud_metrics(coords[mask])
    m_tw['hull_rarefied'] = m_tw['hull']              # TW is already at n_TW
    rows = []
    for k in m_all:
        rows.append(dict(cfg=cfg, animal=a, metric=k, ALL=m_all[k], TW=m_tw[k]))
    stress1, shepard = embedding_quality(D, coords)
    quality = dict(cfg=cfg, animal=a, stress1=stress1, shepard_rho=shepard)
    return dict(rows=rows, quality=quality)


def _init_worker():
    # Env vars alone are not enough under 'spawn': numpy may already be imported (while
    # unpickling task arrays) before this module sets them. Without a hard limit each
    # worker spins up a full BLAS thread pool → ~25x slowdown from oversubscription.
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def _task_key(t):
    return f"{t['cfg']}__{t['animal']}"


def _run_and_save(args):
    task, cache_dir = args
    res = analyse_one(task)
    if cache_dir:
        tmp = os.path.join(cache_dir, _task_key(task) + '.pkl.tmp')
        with open(tmp, 'wb') as f:
            pickle.dump(res, f)
        os.replace(tmp, tmp[:-4])                     # atomic: no half-written caches
    return res


def run_tasks(tasks, n_cores=None, progress=None, cache_dir=None, log_path=None):
    """Run analyse_one over tasks in a spawn pool. With `cache_dir`, every finished
    task is saved immediately and already-cached tasks are skipped (resumable).
    With `log_path`, one line per finished task is appended (for monitoring).
    Returns (rows, quality): all area-estimator rows, and one embedding-quality row per task."""
    rows, quality, todo = [], [], []
    for t in tasks:
        f = os.path.join(cache_dir, _task_key(t) + '.pkl') if cache_dir else None
        if f and os.path.exists(f):
            with open(f, 'rb') as fh:
                result = pickle.load(fh)
            rows += result['rows']
            quality.append(result['quality'])
        else:
            todo.append(t)
    print(f'{len(tasks) - len(todo)} tasks loaded from cache, {len(todo)} to run', flush=True)
    if todo:
        ctx = multiprocessing.get_context('spawn')
        n_cores = n_cores or max(1, multiprocessing.cpu_count() - 2)
        t0 = time.perf_counter()
        with ctx.Pool(n_cores, initializer=_init_worker) as p:
            for k, result in enumerate(p.imap_unordered(_run_and_save, [(t, cache_dir) for t in todo]), 1):
                rows += result['rows']
                quality.append(result['quality'])
                msg = f'{k}/{len(todo)} tasks done  ({time.perf_counter() - t0:.0f}s)'
                if log_path:
                    with open(log_path, 'a') as fh:
                        fh.write(msg + '\n')
                if progress and k % progress == 0:
                    print('  ' + msg, flush=True)
    return rows, quality


# ── Statistics ────────────────────────────────────────────────────────────────
def spearman_null(n, n_perm=200_000, seed=2033):
    """Shared exact-grade null for |ρ| at sample size n (continuous data, no ties)."""
    rng = np.random.default_rng(seed)
    a = np.arange(n)
    P = np.argsort(rng.random((n_perm, n)), axis=1)
    return np.abs(1.0 - 6.0 * ((P - a) ** 2).sum(1) / (n * (n ** 2 - 1)))
