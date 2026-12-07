"""Windows-safe (spawn) NW distance-matrix builder for the ladder manifold.

The same computation as `step_diff` / `global_align` / `collapse_cd_to_sequence` in
`fig2IJ_manifold.ipynb` (the start penalty uses the start-time difference; only
touches longer than min_duration = 100 ms are kept), but parametrised over the NW
weights so the robustness sweep can vary them. Worker functions live at module level so they
can be pickled by `multiprocessing` under the 'spawn' start method (Windows has
no 'fork').

Usage (from a notebook or script):
    from _nw_windows import collapse_cd_to_sequence, build_many
    for job, condensed in build_many(seqs_by_animal, [(animal, gap, dur, start, side), ...]):
        ...
"""
import multiprocessing
import numpy as np


def get_gait_touch(cd, min_duration=100):
    is_rtl = cd['direction'] == 'right_to_left'
    out = []
    for side, key in [('A', 'unmixed_touch_0x5A'), ('B', 'unmixed_touch_0x5B')]:
        for rung_idx, touches in enumerate(cd[key]):
            rung_num = rung_idx + 1
            for (s, e) in touches:
                dur = e - s
                if dur > min_duration:
                    canon_rung = (11 - rung_num) if is_rtl else rung_num
                    canon_side = ('B' if side == 'A' else 'A') if is_rtl else side
                    out.append({'start': s, 'duration': dur,
                                'side': canon_side, 'rungNum': canon_rung})
    out.sort(key=lambda x: x['start'])
    return out


def collapse_cd_to_sequence(cd, min_duration=100):
    gl = get_gait_touch(cd, min_duration=min_duration)
    cs = cd['cross_start']
    return [(g['start'] - cs, g['duration'], g['side'], g['rungNum']) for g in gl]


def align_cost(seq1, seq2, gap, dur_f, start_f, side_pen=2.0):
    """NW global alignment cost; identical arithmetic to global_align(step_diff)
    in fig2IJ_manifold.ipynb (min over match/delete/insert), plain-Python loops."""
    n, m = len(seq1), len(seq2)
    if n == 0 or m == 0:
        return round((n + m) * gap, 3)
    prev = [j * gap for j in range(m + 1)]
    for i in range(1, n + 1):
        s1, d1, sd1, r1 = seq1[i - 1]
        cur = [i * gap] + [0.0] * m
        for j in range(1, m + 1):
            s2, d2, sd2, r2 = seq2[j - 1]
            dd = d1 - d2 if d1 > d2 else d2 - d1
            sd = s1 - s2 if s1 > s2 else s2 - s1
            cost = ((side_pen if sd1 != sd2 else 0) + abs(r1 - r2)
                    + dd / (d1 if d1 < d2 else d2) * dur_f
                    + sd / (d1 + d2) * 2 * start_f)
            match = prev[j - 1] + cost
            dele = prev[j] + gap
            ins = cur[j - 1] + gap
            cur[j] = match if (match <= dele and match <= ins) else (dele if dele <= ins else ins)
        prev = cur
    return round(prev[m], 3)


# ── Batch mode: many (animal, penalty setting) jobs in one pool ───────────────
_SEQS = {}


def _init_batch(seqs_by_animal):
    _SEQS.update(seqs_by_animal)


def _job_worker(job):
    """job = (animal, gap, dur, start, side) → (job, condensed upper-tri vector,
    scipy `squareform` order). `_SEQS` is keyed by animal."""
    a, gap, dur, start, side = job
    seqs = _SEQS[a]
    n = len(seqs)
    out = []
    for i in range(n):
        s1 = seqs[i]
        for j in range(i + 1, n):
            out.append(align_cost(s1, seqs[j], gap, dur, start, side))
    return job, np.asarray(out, dtype=np.float64)


def build_many(seqs_by_animal, jobs, n_cores=None):
    """Run a list of (animal, gap, dur, start, side) jobs in parallel; one job per
    task (each ~20k alignments) so the pool stays saturated. Yields (job, condensed)."""
    ctx = multiprocessing.get_context('spawn')
    n_cores = n_cores or max(1, multiprocessing.cpu_count() - 2)
    with ctx.Pool(n_cores, initializer=_init_batch, initargs=(seqs_by_animal,)) as p:
        for res in p.imap_unordered(_job_worker, jobs):
            yield res
