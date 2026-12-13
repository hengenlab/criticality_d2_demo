"""Animated renormalization-group demo: renormalization.gif.

Two panels, drawn frame by frame with matplotlib and saved as a GIF with Pillow:
- left, a critical (scale-free) signal: after every coarse-graining step it looks the same;
- right, a signal away from criticality: scale-free at fine scales, white noise at coarse scales.

Each row is one renormalization step of the row below it: average every 3 neighbouring points (coarse-grain),
show a window 3 times longer (zoom out) and z-score the result (rescale). The yellow boxes mark the same stretch of
time in every row. The first two steps are animated slowly, the rest quickly.

The signals are synthetic: Gaussian noise with a power-law spectrum (left), and the same with a low-frequency
cutoff (right), which makes it white noise at scales longer than about 1 / FC samples.

Run:  python renormalization_plot_demo.py      (about 1-2 minutes; writes renormalization.gif next to this file)
"""
import io
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle
from PIL import Image

# ---------------------------------------------------------------- parameters
N_POINTS = 486               # points per row; divisible by 3**5 so the boxes hold whole points
N_ROWS = 8                   # row 0 = finest scale, row 7 = coarsest
BETA = 1.9                   # power-law exponent of the spectrum, 1/f**BETA
FC = 1 / 600                 # right panel: below this frequency (cycles per sample) the spectrum is flat
# height of one SD of a row, in row spacings, at the finest and at the coarsest row (linear in between):
AMPLITUDE_CRITICAL = (0.22, 0.34)   # left: rows get taller towards long time scales
AMPLITUDE_AWAY = (0.22, 0.14)       # right: rows get flatter, so the white noise is less crowded
SCALE_LABELS = ['1.6 s', '5 s', '14 s', '44 s', '133 s', '400 s', '1200 s', '3600 s']
SCALE_FREE_ROWS_RIGHT = 3    # right panel: rows 0-2 are still scale-free
MIN_BOX_WIDTH = 0.012        # boxes narrower than this (fraction of the row) are not drawn
FRAME_MS = 50                # duration of one ordinary frame
PLAY_ONCE = False             # the GIF stops on its last frame; False = loop forever
SHOW_CAPTIONS = True         # one line under the panels saying what each step does

ROW_COLORS = LinearSegmentedColormap.from_list('scales', ['#d9479b', '#7a3f8f', '#123c5a'])
GOLD = '#efb441'
OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'renormalization.gif')

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans']})


# ---------------------------------------------------------------- signals
def power_law_noise(n, flat_below, seed):
    """Gaussian noise of length n with spectrum 1/f**BETA, flattened below frequency `flat_below` (0 = never)."""
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    gain = np.zeros(len(f))
    gain[1:] = (f[1:] ** 2 + flat_below ** 2) ** (-BETA / 4)
    return np.fft.irfft(spectrum * gain, n)


def coarse_grained_rows(fine, amplitude):
    """Row k: the middle N_POINTS * 3**k samples of `fine`, averaged in blocks of 3**k, z-scored, offset to y = k.

    `amplitude` = (height of one SD at row 0, at the last row)."""
    heights = np.linspace(amplitude[0], amplitude[1], N_ROWS)
    center = len(fine) // 2
    rows = []
    for k in range(N_ROWS):
        block = 3 ** k
        start = center - N_POINTS * block // 2
        values = fine[start:start + N_POINTS * block].reshape(N_POINTS, block).mean(axis=1)
        values = (values - values.mean()) / values.std()
        rows.append(k + heights[k] * values)
    return rows


def make_signals():
    n_fine = N_POINTS * 3 ** (N_ROWS - 1)
    signals = {}
    signals['critical'] = coarse_grained_rows(power_law_noise(n_fine, flat_below=0.0, seed=1), AMPLITUDE_CRITICAL)
    signals['away'] = coarse_grained_rows(power_law_noise(n_fine, flat_below=FC, seed=2), AMPLITUDE_AWAY)
    return signals


X = (np.arange(N_POINTS) + 0.5) / N_POINTS          # x position of every point, 0-1


# ---------------------------------------------------------------- geometry of the boxes
def box_width(k):
    """Row k's box holds the same stretch of time as the whole of row 0: 1 / 3**k of the row."""
    return 1 / 3 ** k


def box_bottom(k):
    if k == 0:
        return -0.65
    return k - 0.5


def box_top(k):
    return k + 0.5


def box_points(k):
    """Indices of the points of row k that lie inside its box."""
    n_inside = N_POINTS // 3 ** k
    first = (N_POINTS - n_inside) // 2
    return np.arange(first, first + n_inside)


def smoothstep(s):
    return s * s * (3 - 2 * s)


# ---------------------------------------------------------------- drawing
def draw_box(ax, k, progress):
    """Box of row k. Row 0's box fades in; the others grow out of the box below (the trapezoid), then appear."""
    if box_width(k) < MIN_BOX_WIDTH:
        return
    left = 0.5 - box_width(k) / 2
    if k == 0:
        ax.add_patch(Rectangle((left, box_bottom(0)), box_width(0), box_top(0) - box_bottom(0), fill=False,
                               edgecolor=GOLD, lw=2, alpha=progress, zorder=4))
        return
    below_left = 0.5 - box_width(k - 1) / 2
    below_right = 0.5 + box_width(k - 1) / 2
    right = 0.5 + box_width(k) / 2
    y0 = box_top(k - 1)
    y1 = box_top(k)
    reach = smoothstep(min(progress / 0.7, 1.0))            # the trapezoid's sides grow first ...
    ax.plot([below_left, below_left + reach * (left - below_left)], [y0, y0 + reach * (y1 - y0)],
            color=GOLD, lw=2, zorder=4)
    ax.plot([below_right, below_right + reach * (right - below_right)], [y0, y0 + reach * (y1 - y0)],
            color=GOLD, lw=2, zorder=4)
    box_alpha = max(0.0, (progress - 0.6) / 0.4)              # ... then the box appears
    if box_alpha > 0:
        ax.add_patch(Rectangle((left, box_bottom(k)), box_width(k), box_top(k) - box_bottom(k), fill=False,
                               edgecolor=GOLD, lw=2, alpha=box_alpha, zorder=4))


def draw_morph(ax, rows, k, s):
    """The boxed stretch of row k-1 shrinks 3-fold into row k's box while its detail is averaged away."""
    inside = box_points(k - 1)
    x_from = X[inside]
    y_from = rows[k - 1][inside]
    x_to = 0.5 + (x_from - 0.5) / 3
    target = box_points(k)
    y_to = np.interp(x_to, X[target], rows[k][target])     # row k's line: the block averages of these points
    s = smoothstep(s)
    color = ROW_COLORS((k - 1 + s) / (N_ROWS - 1))
    ax.plot((1 - s) * x_from + s * x_to, (1 - s) * y_from + s * y_to, color=color, lw=1.6, zorder=5)


def draw_panel(ax, rows, state, title, scale_free_rows):
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.95, N_ROWS - 0.3)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_linewidth(1.5)
    ax.set_xlabel('Time', fontsize=15)
    ax.set_title(title, fontsize=16, loc='left', pad=12)

    # the rows already drawn, and the one being drawn left to right
    for k in range(state['n_rows']):
        ax.plot(X, rows[k], color=ROW_COLORS(k / (N_ROWS - 1)), lw=1, zorder=3)
    if state['row_frac'] > 0:
        k = state['n_rows']
        n_drawn = max(2, int(round(state['row_frac'] * N_POINTS)))
        ax.plot(X[:n_drawn], rows[k][:n_drawn], color=ROW_COLORS(k / (N_ROWS - 1)), lw=1, zorder=3)

    # boxes, the trapezoids between them, and the line through their centres
    for k in range(state['n_boxes']):
        draw_box(ax, k, 1.0)
    if state['box_frac'] > 0:
        draw_box(ax, state['n_boxes'], state['box_frac'])
    highest_row = state['n_rows'] - 1
    if state['row_frac'] > 0:
        highest_row = state['n_rows']
    last_box = 0
    while box_width(last_box + 1) >= MIN_BOX_WIDTH:
        last_box += 1
    if highest_row > last_box:                               # above the boxes, a line marks the same stretch
        ax.plot([0.5, 0.5], [box_top(last_box), highest_row + 0.45], color=GOLD, lw=2, zorder=4)

    if state['morph'] is not None:
        draw_morph(ax, rows, state['n_rows'], state['morph'])

    # the scale-free range, at the end
    if state['final'] > 0:
        top = scale_free_rows - 0.5
        ax.plot([1.05, 1.05], [box_bottom(0), top], color=GOLD, lw=2, alpha=state['final'], clip_on=False)
        ax.plot([1.035, 1.065], [box_bottom(0), box_bottom(0)], color=GOLD, lw=2, alpha=state['final'],
                clip_on=False)
        ax.plot([1.035, 1.065], [top, top], color=GOLD, lw=2, alpha=state['final'], clip_on=False)


def draw_arrow(fig):
    """The 'coarse-graining & zooming out' arrow: a pink-to-navy gradient clipped to an arrow shape."""
    ax = fig.add_axes([0.012, 0.1185, 0.05, 0.8077])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    outline = Polygon([(0.18, 0), (0.82, 0), (0.82, 0.88), (1, 0.88), (0.5, 1), (0, 0.88), (0.18, 0.88)],
                      closed=True, transform=ax.transData, facecolor='none', edgecolor='none')
    ax.add_patch(outline)
    gradient = np.linspace(0, 1, 256).reshape(-1, 1)
    image = ax.imshow(gradient, cmap=ROW_COLORS, origin='lower', extent=[0, 1, 0, 1], aspect='auto')
    image.set_clip_path(outline)
    ax.text(0.5, 0.44, 'coarse-graining & zooming out', rotation=90, ha='center', va='center', color='white',
            fontsize=14, fontweight='bold')


def render_frame(state, signals):
    fig = plt.figure(figsize=(10.5, 6.5), dpi=90)
    fig.patch.set_facecolor('white')
    draw_arrow(fig)
    ax_left = fig.add_axes([0.2, 0.1077, 0.31, 0.8185])
    ax_right = fig.add_axes([0.62, 0.1077, 0.31, 0.8185])
    draw_panel(ax_left, signals['critical'], state, 'Perfect criticality', N_ROWS)
    draw_panel(ax_right, signals['away'], state, 'Away from criticality', SCALE_FREE_ROWS_RIGHT)

    # time-scale labels, one per row, once the row has started
    n_labels = state['n_rows']
    if state['row_frac'] > 0 or state['morph'] is not None:
        n_labels = state['n_rows'] + 1
    for k in range(n_labels):
        color = ROW_COLORS(k / (N_ROWS - 1))
        ax_left.text(-0.2, k + 0.08, SCALE_LABELS[k], ha='center', va='bottom', fontsize=12, color=color,
                     clip_on=False)
        ax_left.plot([-0.3, -0.1], [k, k], color=color, lw=4, solid_capstyle='round', clip_on=False)

    if state['final'] > 0:
        fig.text(0.568, 0.506, 'Self similar / scale-free range:', rotation=270, ha='center', va='center',
                 fontsize=13, fontweight='bold', alpha=state['final'])
        fig.text(0.548, 0.506, 'Scales that carry information', rotation=270, ha='center', va='center',
                 fontsize=13, alpha=state['final'])
        fig.text(0.975, 0.8185, 'White noise\n(no information)', rotation=270, ha='center', va='center',
                 fontsize=12, alpha=state['final'])
        ax_right.annotate('', xy=(1.01, N_ROWS - 1), xytext=(1.1, N_ROWS - 1), alpha=state['final'],
                          arrowprops=dict(arrowstyle='-|>', color=ROW_COLORS(1.0), lw=2.5, mutation_scale=18),
                          annotation_clip=False)

    if SHOW_CAPTIONS and state['caption']:
        fig.text(0.56, 0.013, state['caption'], ha='center', va='bottom', fontsize=13, color='0.25')

    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', facecolor='white')
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert('RGB')


# ---------------------------------------------------------------- the sequence of frames
def new_state(**changes):
    state = {'n_rows': 0, 'row_frac': 0.0, 'n_boxes': 0, 'box_frac': 0.0, 'morph': None, 'final': 0.0,
             'caption': ''}
    state.update(changes)
    return state


def frame_list():
    """A list of (state, duration in ms)."""
    frames = []
    step_caption = 'Renormalization step: average every 3 neighbouring points, zoom out 3x, rescale'
    repeat_caption = 'Repeat: each row is the row below, averaged in blocks of 3 and zoomed out 3x'

    frames.append((new_state(), 600))

    # row 0, drawn left to right
    for i in range(1, 41):
        frames.append((new_state(row_frac=i / 40, caption='Activity at the finest time scale'), FRAME_MS))
    frames.append((new_state(n_rows=1, caption='Activity at the finest time scale'), 500))

    # two slow steps: rows 1 and 2
    for k in [1, 2]:
        if k == 1:                                       # row 0's box fades in
            for i in range(1, 11):
                frames.append((new_state(n_rows=1, box_frac=i / 10, caption=step_caption), FRAME_MS))
        for i in range(1, 17):                           # boxes 0..k-1 stay; the trapezoid grows up to row k's box
            frames.append((new_state(n_rows=k, n_boxes=k, box_frac=i / 16, caption=step_caption), FRAME_MS))
        for i in range(0, 31):                           # the boxed stretch shrinks into row k's box
            frames.append((new_state(n_rows=k, n_boxes=k + 1, morph=i / 30, caption=step_caption), FRAME_MS))
        frames[-1] = (frames[-1][0], 400)
        for i in range(1, 41):                           # row k, drawn left to right
            frames.append((new_state(n_rows=k, row_frac=i / 40, n_boxes=k + 1, morph=1.0, caption=step_caption),
                           FRAME_MS))
        frames.append((new_state(n_rows=k + 1, n_boxes=k + 1, caption=step_caption), 600))

    # fast steps: rows 3-7
    for k in range(3, N_ROWS):
        for i in range(1, 6):
            frames.append((new_state(n_rows=k, n_boxes=k, box_frac=i / 5, caption=repeat_caption), FRAME_MS))
        for i in range(1, 13):
            frames.append((new_state(n_rows=k, row_frac=i / 12, n_boxes=k + 1, caption=repeat_caption),
                           FRAME_MS))
    frames.append((new_state(n_rows=N_ROWS, n_boxes=N_ROWS), 300))

    # the scale-free range
    for i in range(1, 11):
        frames.append((new_state(n_rows=N_ROWS, n_boxes=N_ROWS, final=i / 10), FRAME_MS))
    frames.append((new_state(n_rows=N_ROWS, n_boxes=N_ROWS, final=1.0), 4000))
    return frames


def main():
    signals = make_signals()
    frames = frame_list()
    images = []
    durations = []
    for i, (state, duration) in enumerate(frames):
        images.append(render_frame(state, signals))
        durations.append(duration)
        if i % 50 == 0:
            print(f'frame {i} / {len(frames)}')
    if PLAY_ONCE:          # without a loop count, browsers play a GIF once and keep its last frame
        images[0].save(OUTPUT, save_all=True, append_images=images[1:], duration=durations, optimize=True)
    else:
        images[0].save(OUTPUT, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)
    print(f'wrote {OUTPUT}: {len(images)} frames, {sum(durations) / 1000:.1f} s, '
          f'{os.path.getsize(OUTPUT) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
