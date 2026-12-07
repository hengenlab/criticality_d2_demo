"""Concept schematic: linear analytical model vs nonlinear RNN, joined by the shared d2 measurement."""
import sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

HERE = sys.argv[1]                      # this folder (nonlinear_rnn)
OUT_PDF = sys.argv[2]
PREVIEW = sys.argv[3] if len(sys.argv) > 3 else None
sys.path.insert(0, HERE + '/sim')
import rnn_criticality_sim as sim       # noqa: E402

mpl.rcParams.update({
    'pdf.fonttype': 42, 'font.family': 'Arial', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'font.size': 7, 'axes.linewidth': 0.6})
D2C = mpl.colormaps['Spectral_r']
DIST = mpl.colors.Normalize(0, 0.5)     # colour = distance |1 - x| (Spectral_r, as d2 elsewhere)
GREY, CRIT = '0.35', '0.45'
NEAR, FAR = D2C(DIST(0.05)), D2C(DIST(0.45))


def canvas(rect, xlim, ylim, equal=False):
    ax = fig.add_axes(rect); ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis('off')
    if equal:
        ax.set_aspect('equal')
    return ax


def arrow(ax, p, q, rad=0.0, lw=0.8, color='k', ms=7, style='-|>'):
    ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f'arc3,rad={rad}', arrowstyle=style, mutation_scale=ms,
                                 lw=lw, color=color, shrinkA=0, shrinkB=0))


def gradient_line(ax, x0, x1, y, h, fn):
    xs = np.linspace(x0, x1, 300)
    ax.imshow(D2C(DIST(fn(xs)))[None, :, :], extent=(x0, x1, y - h / 2, y + h / 2), aspect='auto', interpolation='bilinear',
              zorder=3)


fig = plt.figure(figsize=(7.0, 5.0))
L, R, W = 0.03, 0.53, 0.44

# ── headers ─────────────────────────────────────────────────────────────────
fig.text(L + W / 2, 0.975, 'Analytical: one linear mode', ha='center', va='top', fontsize=8, weight='bold')
fig.text(R + W / 2, 0.975, 'Numerical: nonlinear RNN (64 tanh units)', ha='center', va='top', fontsize=8, weight='bold')

# ── row 1: architecture ─────────────────────────────────────────────────────
ax = canvas([L, 0.70, W, 0.24], (0, 10), (0, 5), equal=True)
ax.add_patch(Circle((5, 2.6), 0.85, fc='white', ec='k', lw=0.9))
ax.text(5, 2.6, '$h$', ha='center', va='center', fontsize=9)
arrow(ax, (4.55, 3.33), (5.45, 3.33), rad=-2.2)
ax.text(5, 4.75, r'$\mu$', ha='center', va='center', fontsize=9)
arrow(ax, (1.6, 2.6), (4.1, 2.6)); ax.text(1.4, 2.6, '$I_t$', ha='right', va='center', fontsize=8)
arrow(ax, (5.9, 2.6), (8.4, 2.6)); ax.text(8.6, 2.6, 'readout', ha='left', va='center')
ax.text(5, 0.55, r'$h_t = \mu\, h_{t-1} + I_t$', ha='center', va='center', fontsize=8)

ax = canvas([R, 0.70, W, 0.24], (-0.2, 10.8), (0, 5), equal=True)
IO_FC = '0.88'
# recurrent layer: ring of tanh units with recurrent connections W
rng = np.random.default_rng(4)
cx, cy, rr = 5.2, 2.85, 1.15
ang = np.linspace(0, 2 * np.pi, 9)[:-1] + np.pi / 8
pts = np.c_[cx + rr * np.cos(ang), cy + rr * np.sin(ang)]
for a in range(len(pts)):
    for b in range(a + 1, len(pts)):
        if rng.random() < 0.45:
            ax.plot(*pts[[a, b]].T, color='0.7', lw=0.5, zorder=1)
for x, y in pts:
    ax.add_patch(Circle((x, y), 0.26, fc='white', ec='k', lw=0.8, zorder=3))
ax.text(cx, cy, '$W$', ha='center', va='center', fontsize=8.5, color=GREY, zorder=3)
ax.text(cx, cy - rr - 0.62, '$h$  (64 tanh units)', ha='center', va='center', fontsize=6.5)
# input layer: three channels of x_t, fanned into the units through U
ins = [(1.75, 3.75, 'cue A'), (1.75, 2.85, 'cue B'), (1.75, 1.95, 'timing')]
left = pts[np.argsort(pts[:, 0])[:4]]
for k, (x, y, lab) in enumerate(ins):
    for q in left[[k % 4, (k + 1) % 4, (k + 2) % 4]]:
        ax.plot([x, q[0]], [y, q[1]], color='0.55', lw=0.45, zorder=2)
    ax.add_patch(FancyBboxPatch((x - 0.22, y - 0.22), 0.44, 0.44, boxstyle='square,pad=0', fc=IO_FC, ec='k', lw=0.7, zorder=3))
    ax.text(x - 0.4, y, lab, ha='right', va='center', fontsize=6.5)
ax.text(1.75, 4.45, '$x_t$', ha='center', va='center', fontsize=8)
ax.text(3.05, 4.15, '$U$', ha='center', va='center', fontsize=8.5)
# output layer: two logits (same / different), read from the units through V at the last step
outs = [(8.9, 3.4, 'same'), (8.9, 2.3, 'different')]
right = pts[np.argsort(-pts[:, 0])[:4]]
for x, y, lab in outs:
    for q in right:
        ax.plot([q[0], x], [q[1], y], color='0.55', lw=0.45, zorder=2)
    ax.add_patch(Circle((x, y), 0.26, fc=IO_FC, ec='k', lw=0.7, zorder=3))
    ax.text(x + 0.42, y, lab, ha='left', va='center', fontsize=6.5)
ax.text(7.45, 4.15, '$V$', ha='center', va='center', fontsize=8.5)
ax.text(9.3, 1.55, 'read at step 17', ha='center', va='center', fontsize=6, color=GREY)
ax.text(cx, 0.35, r'$h_t = \mathrm{tanh}(W h_{t-1} + U x_t)$      $y = V h_T + b$', ha='center', va='center', fontsize=8)

# ── row 2: where the system sits relative to criticality ────────────────────
ax = canvas([L, 0.53, W, 0.14], (-0.15, 1.75), (-1, 1.6))
gradient_line(ax, 0, 1.0, 0, 0.22, lambda x: np.abs(1 - x))
ax.plot([1, 1], [-0.45, 0.75], color=CRIT, lw=0.8, ls=(0, (2, 1.5)))
mu = 0.8
ax.plot(mu, 0, 'o', ms=6, mfc='white', mec='k', mew=0.9, zorder=5)
ax.text(mu, 0.45, r'$\mu$', ha='center', va='bottom', fontsize=8.5)
arrow(ax, (mu + 0.07, 0.5), (0.95, 0.5), lw=0.6, ms=5, color=GREY)
for x, t in [(0, '0'), (1, '1')]:
    ax.text(x, -0.38, t, ha='center', va='top')
ax.text(1.08, 0.1, 'criticality\n$d_2 = 1-\\mu$', ha='left', va='center', fontsize=7, color=GREY)
ax.text(0.5, 1.45, 'the single mode sets the distance to criticality', ha='center', va='center', fontsize=7)

ax = canvas([R, 0.53, W, 0.14], (-1.6, 1.75), (-1, 1.6))
rho = 0.9
ev = np.sort(np.linalg.eigvalsh(sim.initial_weights(1)[0].astype(float) * rho))   # W is symmetric: real spectrum
ax.plot([-1.5, 1.5], [0, 0], color='0.8', lw=0.6, zorder=0)
gradient_line(ax, 0.5, 1.5, -0.62, 0.18, lambda x: np.abs(1 - x))
ax.text(1.55, -0.62, 'ρ tested', ha='left', va='center', fontsize=6.5, color=GREY)
bulk = ev[np.abs(ev - rho) > 1e-3]
ax.vlines(bulk, -0.16, 0.16, color='0.45', lw=0.4, zorder=2)
ax.plot([1, 1], [-0.75, 0.75], color=CRIT, lw=0.8, ls=(0, (2, 1.5)), zorder=4)
ax.plot(rho, 0, 'o', ms=6, mfc='white', mec='k', mew=0.9, zorder=5)
ax.text(rho, 0.45, r'$\rho$', ha='center', va='bottom', fontsize=8.5)
arrow(ax, (rho + 0.07, 0.5), (0.95, 0.5), lw=0.6, ms=5, color=GREY)
arrow(ax, (rho + 0.55, 0.5), (1.05, 0.5), lw=0.6, ms=5, color=GREY)
for x, t in [(-1, '−1'), (0, '0')]:
    ax.text(x, -0.25, t, ha='center', va='top')
ax.text(1, 0.8, '1', ha='center', va='bottom', color=CRIT)
ax.text(-0.45, -0.85, f'{len(bulk)} bulk eigenvalues within ±0.95ρ', ha='center', va='center', fontsize=6.5, color=GREY)
ax.text(0.05, 1.45, 'spectrum of $W$: population mode at $\\rho$, either side of 1', ha='center', va='center', fontsize=7)

# ── row 3: what learning has to bridge ──────────────────────────────────────
ax = fig.add_axes([L + 0.07, 0.31, W - 0.12, 0.15])
k = np.arange(0, 13)
for m, c, lab in [(0.95, NEAR, r'$\mu$ near 1'), (0.75, FAR, r'$\mu$ far from 1')]:
    ax.plot(k, m ** k, 'o-', color=c, ms=2.5, lw=0.8, label=lab)
ax.axvline(10, color=CRIT, lw=0.6, ls=':')
ax.text(10, 1.08, '$k^*$', ha='center', va='bottom')
ax.set(xlabel='steps back $k$', ylabel=r'credit  $\mu^{k}$', ylim=(0, 1.15), xlim=(-0.5, 12.5))
ax.spines[['top', 'right']].set_visible(False)
ax.text(12.8, 0.95 ** 12, r'$\mu$ near 1', ha='left', va='center', color=NEAR, fontsize=6.5)
ax.text(12.8, 0.75 ** 12, r'$\mu$ far from 1', ha='left', va='center', color=FAR, fontsize=6.5)

ax = canvas([R, 0.30, W, 0.17], (-1.5, 19.5), (-2.6, 2.4))
for t in range(18):
    fc = 'white'
    if t in (1, 5):
        fc = '0.85'
    if t == 17:
        fc = '0.6'
    ax.add_patch(FancyBboxPatch((t - 0.4, -0.4), 0.8, 0.8, boxstyle='round,pad=0,rounding_size=0.12', fc=fc, ec='k', lw=0.5))
ax.text(1, 0.75, 'A', ha='center', va='bottom', fontsize=7.5); ax.text(5, 0.75, 'B', ha='center', va='bottom', fontsize=7.5)
ax.text(17, 0.75, 'A ≠ B ?', ha='center', va='bottom', fontsize=7.5)
ax.annotate('', xy=(17, -0.8), xytext=(1, -0.8),
            arrowprops=dict(arrowstyle='<->', lw=0.7, color=GREY, shrinkA=0, shrinkB=0))
ax.text(9, -1.25, 'credit must cross $k^* = 16$ steps', ha='center', va='top', color=GREY)
ax.text(9, 2.2, 'delayed XOR: cues at steps 1 and 5, answer at step 17', ha='center', va='center', fontsize=7)

# ── bottom strip: the shared measurement ────────────────────────────────────
ax = canvas([0.03, 0.02, 0.94, 0.2], (0, 100), (0, 20))
ax.add_patch(FancyBboxPatch((0.5, 0.5), 99, 15.5, boxstyle='round,pad=0,rounding_size=1.5', fc='0.96', ec='0.75', lw=0.6))
ax.text(50, 14.3, 'Same measurement in both: $d_2$ from ongoing activity alone, without knowing $\\mu$ or $\\rho$',
        ha='center', va='center', fontsize=7.5, weight='bold')
y = np.zeros(400); e = np.random.default_rng(1).normal(0, 1, 400)
for t in range(1, 400):
    y[t] = 0.9 * y[t - 1] + e[t]
xs = np.linspace(3, 27, 400)
ax.plot(xs, 6.5 + y / np.abs(y).max() * 3.2, color='k', lw=0.45)
ax.text(15, 1.6, 'ongoing activity (no task)', ha='center', va='center')
arrow(ax, (29, 6.5), (34, 6.5))
ax.add_patch(FancyBboxPatch((35, 3.5), 19, 6, boxstyle='round,pad=0,rounding_size=1', fc='white', ec='k', lw=0.6))
ax.text(44.5, 7.9, 'autoregressive fit', ha='center', va='center')
ax.text(44.5, 5.2, r'$d_2 = |1-\Sigma\varphi|$ / √$p$', ha='center', va='center')
arrow(ax, (55, 6.5), (60, 6.5))
gradient_line(ax, 61, 74, 6.5, 2.2, lambda x: (x - 61) / 13 * 0.5)
ax.text(61, 3.6, 'near', ha='center', va='center', fontsize=6.5); ax.text(74, 3.6, 'far', ha='center', va='center', fontsize=6.5)
ax.text(67.5, 9.2, '$d_2$', ha='center', va='center', fontsize=8)
arrow(ax, (75.5, 6.5), (80.5, 6.5))
ax.text(90, 8.4, 'predicts learning cost', ha='center', va='center')
ax.text(90, 5.2, 'trials to criterion $M$ (analytical)\nerror integral (RNN)', ha='center', va='center', fontsize=6.5,
        color=GREY, linespacing=1.3)

# arrows from both columns into the strip
fa = fig.add_axes([0, 0, 1, 1]); fa.set_xlim(0, 1); fa.set_ylim(0, 1); fa.axis('off')
arrow(fa, (L + W / 2 + 0.06, 0.245), (0.40, 0.195), lw=0.7, color=GREY)
arrow(fa, (R + W / 2, 0.245), (0.60, 0.195), lw=0.7, color=GREY)


# ── save: vector PDF, no clip masks, no form objects ───────────────────────
from matplotlib.backends import backend_pdf
from matplotlib.backend_bases import RendererBase
fig.patch.set_visible(False)
for a in fig.axes:
    a.patch.set_visible(False)
    for art in a.get_children():
        try:
            art.set_clip_on(False)
        except Exception:
            pass
Rp = backend_pdf.RendererPdf
saved = Rp.draw_markers, Rp.draw_path_collection
Rp.draw_markers, Rp.draw_path_collection = RendererBase.draw_markers, RendererBase.draw_path_collection
try:
    fig.savefig(OUT_PDF, bbox_inches='tight')
finally:
    Rp.draw_markers, Rp.draw_path_collection = saved
if PREVIEW:
    fig.patch.set_visible(True); fig.patch.set_facecolor('white')
    fig.savefig(PREVIEW, dpi=200, bbox_inches='tight', facecolor='white')
print('wrote', OUT_PDF)
