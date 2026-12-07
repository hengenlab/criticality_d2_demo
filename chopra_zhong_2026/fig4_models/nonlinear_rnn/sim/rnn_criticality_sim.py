"""RNN of baseline AR(10) d2 and delayed learning.

Run: python3 rnn_criticality_sim.py

Within a seed, initial input and output weights and all input sequences match.
The recurrent matrix is symmetric, with a population mode (all units equal)
planted at eigenvalue 1 and the other eigenvalues uniform in +-0.95, so its
spectral radius is 1; the only difference between conditions is the factor it
is scaled by (the spectral radius rho).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.linalg import toeplitz

plt.rcParams['font.family']       = 'Arial'
plt.rcParams['font.sans-serif']   = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['pdf.fonttype']      = 42
plt.rcParams['ps.fonttype']       = 42
plt.rcParams['svg.fonttype']      = 'none'


OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(1)

N = 64 # size of hidden network
T = 18 # time steps in a trial
CUE_TIMES = (1, 5) # here is where input happens, at t=1 and t=5 in each trial
EPOCHS = 120
BATCHES_PER_EPOCH = 8
BATCH_SIZE = 128
SEEDS = (1, 2, 3, 4, 5)
CONDITIONS = {"near": 1.0, "far": 0.5} # spectral radius of both models, criticality happens at spectral radius 1
AR_ORDER = 10 
BASELINE_STEPS = 12_000
BASELINE_BURN = 2_000 # burn some initial time because it will be too noisy. This is for d2 calculation before training
RANDOM_INPUT_SD = 0.25
TARGET_ACCURACY = 0.90
PALETTE = ("#2369a7", "#c65737", "#247449", "#6b3687")

# --- spectral-radius sweep (sweep(), independent of CONDITIONS) --------------
SWEEP_MIN = 0.5       # lowest spectral radius tested
SWEEP_MAX = 1.0       # highest spectral radius tested
SWEEP_POINTS = 11     # resolution: number of radii, inclusive of both ends
SWEEP_CMAP = "viridis"   # colour BY spectral radius (other figures)
LAG_CMAP = "viridis_r"   # colour BY learning cost: light = cheap, dark = expensive
SWEEP_EPOCHS = 80     # training budget per sweep run; raise for a longer search
LEARNING_RATE = 0.003    # Adam step size
SAVE_CURVES = False      # also store the full accuracy curve per run (large JSON)
FREEZE_RECURRENT = False  # True = reservoir computing: W fixed, train input+output only


def condition_color(condition: str) -> str:
    return PALETTE[list(CONDITIONS).index(condition) % len(PALETTE)]


def initial_weights(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A symmetric coupled matrix with a known population mode at eigenvalue 1."""
    rng = np.random.default_rng(seed)
    population_mode = np.ones(N) / np.sqrt(N) # unit-norm population mode p that d2 will track
    random_basis = rng.normal(size=(N, N - 1)) # the other random modes matrix R
    random_basis -= np.outer(population_mode, population_mode @ random_basis) # Remove component along p from every column in random basis, R - p(p^T R)
    other_modes, _ = np.linalg.qr(random_basis) #  orthonormalize columns of R, so the final matrix will be symmetric
    basis = np.column_stack((population_mode, other_modes)) # full basis
    eigenvalues = np.r_[1.0, rng.uniform(-0.95, 0.95, N - 1)] # random real e-values, largest=1
    recurrent = (basis * eigenvalues) @ basis.T # the weight matrix
    recurrent = (recurrent + recurrent.T) / 2 # redundant, but to get rid of tiny floating point asymmetry
    input_weights = rng.normal(0, 0.22, size=(N, 3))
    output_weights = rng.normal(0, 0.08, size=(2, N))
    return recurrent.astype("float32"), input_weights.astype("float32"), output_weights.astype("float32")




# def initial_weights(seed):
#     """A plain random recurrent matrix normalised to spectral radius 1.

#     The only condition imposed is rho(W) = 1. Entries are signed, W is
#     non-symmetric, nothing is planted, and the eigenvalues follow the circular
#     law (a disk of radius 1). main() then scales by each condition's radius,
#     so rho is exactly that radius.
#     """
#     rng = np.random.default_rng(seed)
#     W = np.abs(rng.normal(size=(N, N)))
#     W = W / np.abs(np.linalg.eigvals(W)).max()
#     return (W.astype("float32"),
#             rng.normal(0, 0.22, (N, 3)).astype("float32"),
#             rng.normal(0, 0.08, (2, N)).astype("float32"))


def plot_matrix(recurrent, condition, radius, seed):
    """Eigenvalue spectrum and weight heatmap for one generated matrix."""
    folder = OUT / "matrices"
    folder.mkdir(exist_ok=True)
    color = condition_color(condition)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)

    ev = np.linalg.eigvals(recurrent)
    theta = np.linspace(0, 2 * np.pi, 512)
    axes[0].plot(np.cos(theta), np.sin(theta), color="0.65", lw=1.0, ls="--",
                 label="unit circle")
    axes[0].plot(radius * np.cos(theta), radius * np.sin(theta), color=color, lw=1.4,
                 label=f"$\\rho$ = {radius:.2f}")
    axes[0].scatter(ev.real, ev.imag, s=26, color=color, edgecolor="white",
                    linewidth=0.5, zorder=3)
    axes[0].axhline(0, color="0.8", lw=0.7)
    axes[0].axvline(0, color="0.8", lw=0.7)
    lim = max(1.08, radius * 1.18)
    axes[0].set(xlim=(-lim, lim), ylim=(-lim, lim),
                xlabel="Re($\\lambda$)", ylabel="Im($\\lambda$)")
    axes[0].set_aspect("equal")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_title("Eigenvalue spectrum", loc="left", fontsize=11, weight="bold")

    scale = float(np.abs(recurrent).max())
    im = axes[1].imshow(recurrent, cmap="RdBu_r", vmin=-scale, vmax=scale,
                        interpolation="nearest")
    axes[1].set(xlabel="presynaptic unit", ylabel="postsynaptic unit")
    axes[1].set_title("Recurrent weights", loc="left", fontsize=11, weight="bold")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03, label="weight")

    asym = float(np.abs(recurrent - recurrent.T).max())
    fig.suptitle(f"Matrix id {seed} - {condition}: spectral radius {radius:.2f}  "
                 f"(max asymmetry {asym:.3f})", fontsize=13, weight="bold")
    stem = folder / f"matrix_id{seed:03d}_rho{radius:.2f}"
    fig.savefig(f"{stem}.png", dpi=200)
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)


def ar_d2(trace: np.ndarray) -> tuple[float, np.ndarray]:
    """Yule-Walker AR(p) estimate on a single population activity trace."""
    x = np.asarray(trace, dtype=float)
    x = x - x.mean()
    autocov = np.array([np.dot(x[: len(x) - k], x[k:]) / len(x) for k in range(AR_ORDER + 1)])
    phi = np.linalg.solve(toeplitz(autocov[:AR_ORDER]), autocov[1:])
    return float(abs(1 - phi.sum()) / np.sqrt(AR_ORDER)), phi


def susceptibility(trace: np.ndarray) -> float:
    """Order-parameter susceptibility of the population, chi = N Var(m).

    m_t is the population-mean activity. For a linear population mode with
    pole rho driven by white noise of variance s^2 the stationary variance is
    s^2/(1-rho^2), so chi = N s^2 / (1 - rho^2): it diverges as rho -> 1.
    Since d2 = (1-rho)/sqrt(p), the two satisfy
        chi * d2 = N s^2 / (sqrt(p) (1+rho)),
    roughly constant near criticality, i.e. chi ~ 1/d2.
    Under tanh the divergence is cut off by saturation.
    """
    return float(N * np.var(np.asarray(trace, dtype=float)))


def baseline_activity(recurrent: np.ndarray, input_weights: np.ndarray,
                      random_input: np.ndarray) -> np.ndarray:
    """Hidden states after burn-in, driven by the supplied shared random input."""
    w = torch.from_numpy(recurrent)
    u = torch.from_numpy(input_weights)
    h = torch.zeros(N)
    drive = torch.from_numpy(random_input)
    states = np.empty((BASELINE_STEPS - BASELINE_BURN, N), dtype="float32")
    with torch.no_grad():
        for t in range(BASELINE_STEPS):
            h = torch.tanh(w @ h + u @ drive[t])
            if t >= BASELINE_BURN:
                states[t - BASELINE_BURN] = h.numpy()
    return states


class RNN(torch.nn.Module):
    def __init__(self, weights: tuple[np.ndarray, np.ndarray, np.ndarray]):
        super().__init__()
        recurrent, input_weights, output_weights = weights
        self.recurrent = torch.nn.Parameter(torch.from_numpy(recurrent.copy()))
        self.input = torch.nn.Parameter(torch.from_numpy(input_weights.copy()))
        self.output = torch.nn.Parameter(torch.from_numpy(output_weights.copy()))
        self.output_bias = torch.nn.Parameter(torch.zeros(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.new_zeros((x.shape[0], N))
        for t in range(x.shape[1]):
            h = torch.tanh(h @ self.recurrent.T + x[:, t] @ self.input.T)
        return h @ self.output.T + self.output_bias


def make_batch(seed: int, epoch: int, batch: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Same examples and stochastic distractors for both paired conditions."""
    rng = np.random.default_rng(seed * 1_000_000 + epoch * 100 + batch)
    cues = rng.choice([-1.0, 1.0], size=(count, 2))
    x = rng.normal(0, 0.06, size=(count, T, 3)).astype("float32")
    x[:, CUE_TIMES[0], 0] += cues[:, 0]
    x[:, CUE_TIMES[1], 1] += cues[:, 1]
    x[:, CUE_TIMES[0], 2] = 1
    x[:, CUE_TIMES[1], 2] = 1
    y = (cues[:, 0] != cues[:, 1]).astype("int64")
    return torch.from_numpy(x), torch.from_numpy(y)


def train_one(weights: tuple[np.ndarray, np.ndarray, np.ndarray], seed: int,
              epochs: int | None = None, freeze: bool | None = None) -> dict:
    """Train one network.

    epochs : budget, default EPOCHS.
    freeze : True pins the recurrent matrix and trains only the input and
             output weights (reservoir computing / echo-state setup), which is
             the regime the single-mode M ~ mu^{-2k} result describes.
             Default: the module-level FREEZE_RECURRENT.
    """
    budget = EPOCHS if epochs is None else int(epochs)
    frozen = FREEZE_RECURRENT if freeze is None else bool(freeze)
    model = RNN(weights)
    if frozen:
        model.recurrent.requires_grad_(False)
    trained = [q for q in model.parameters() if q.requires_grad]
    assert trained, "nothing left to train"
    optimizer = torch.optim.Adam(trained, lr=LEARNING_RATE)
    validation_x, validation_y = make_batch(seed + 10_000, 0, 0, 2_048)
    accuracy = []
    losses = []
    for epoch in range(budget + 1):
        model.eval()
        with torch.no_grad():
            logits = model(validation_x)
            accuracy.append(float((logits.argmax(dim=1) == validation_y).float().mean()))
            losses.append(float(torch.nn.functional.cross_entropy(logits, validation_y)))
        if epoch == budget:
            break
        model.train()
        for batch in range(BATCHES_PER_EPOCH):
            x, y = make_batch(seed, epoch, batch, BATCH_SIZE)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trained, 1.0)
            optimizer.step()
    criterion_epoch = next((i for i in range(len(accuracy) - 2) if min(accuracy[i : i + 3]) >= TARGET_ACCURACY), None)
    # Area under the ERROR curve: integral of (1 - accuracy) over epochs.
    # Unlike criterion_epoch this is defined for EVERY run, converged or not,
    # so it removes censoring entirely. Units are "epochs of error": a network
    # that learns instantly scores ~0, one that never leaves chance scores
    # ~0.5 * budget. error_auc_norm is the same thing as a mean error in [0,1].
    err = 1.0 - np.asarray(accuracy, dtype=float)
    error_auc = float(np.trapezoid(err)) if hasattr(np, "trapezoid") else float(np.trapz(err))
    return {"accuracy": accuracy, "loss": losses, "criterion_epoch": criterion_epoch,
            "error_auc": error_auc, "error_auc_norm": float(err.mean()),
            "final_error": float(err[-1]),
            "epoch_budget": budget, "frozen": frozen,
            "trained_spectral_radius": float(np.max(np.abs(np.linalg.eigvals(model.recurrent.detach().numpy()))))}


def plot_baseline(records: dict) -> None:
    fig, axes = plt.subplots(len(CONDITIONS) + 1, 1, figsize=(10.5, 7), sharex=True,
                            constrained_layout=True,
                            gridspec_kw={"height_ratios": [1] + [1.2] * len(CONDITIONS)})
    colors = {c: condition_color(c) for c in CONDITIONS}
    shown = min(300, BASELINE_STEPS - BASELINE_BURN)
    time = np.arange(shown)
    random_input = records["random_input"][:shown]
    for channel in range(random_input.shape[1]):
        axes[0].plot(time, random_input[:, channel], lw=0.9, alpha=0.75,
                     label=f"Input {channel + 1}")
    axes[0].set_ylabel("Random input")
    axes[0].legend(ncol=3, frameon=False, loc="upper right", fontsize=9)
    axes[0].grid(alpha=0.2)
    for row_index, condition in enumerate(CONDITIONS, start=1):
        row = records[condition]
        ax = axes[row_index]
        ax.plot(time, row["mean_hidden"][:shown], color=colors[condition], lw=1.7)
        ax.set_title(f"{condition.capitalize()}: initial $\\rho(W)$ = {CONDITIONS[condition]:.2f}; "
                     f"hidden-layer $d_2$ = {row['d2']:.3f}", loc="left",
                     color=colors[condition], fontsize=11, weight="bold")
        ax.set_ylabel("Mean hidden\nactivity")
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Time steps")
    axes[-1].set_xlim(0, shown - 1)
    fig.suptitle(f"Identical random input; first {BASELINE_BURN:,} steps discarded",
                 fontsize=14, weight="bold")
    fig.savefig(OUT / "baseline_random_input_hidden_d2.png", dpi=220)
    fig.savefig(OUT / "baseline_random_input_hidden_d2.pdf")
    plt.close(fig)


def plot_task() -> None:
    """Show the exact delayed-XOR protocol and representative generated inputs."""
    x, y = make_batch(seed=123, epoch=0, batch=0, count=4096)
    x = x.numpy()
    y = y.numpy()
    cases = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    fig = plt.figure(figsize=(11, 7.4), constrained_layout=True)
    grid = fig.add_gridspec(5, 1, height_ratios=[0.85, 1, 1, 1, 1])
    timeline = fig.add_subplot(grid[0])
    timeline.set_xlim(-0.5, T + 2.8)
    timeline.set_ylim(-0.5, 1.2)
    timeline.axis("off")
    timeline.annotate("", xy=(T - 0.5, 0.27), xytext=(0, 0.27),
                      arrowprops={"arrowstyle": "->", "lw": 1.8, "color": "0.3"})
    for time, label, color in ((CUE_TIMES[0], "Cue A", "#2369a7"),
                               (CUE_TIMES[1], "Cue B", "#c65737"),
                               (T - 1, "XOR answer", "#454545")):
        timeline.plot(time, 0.27, "o", color=color, ms=8)
        timeline.text(time, 0.65, label, ha="center", va="bottom", color=color,
                      fontsize=11, weight="bold")
        timeline.text(time, 0.03, f"t = {time}", ha="center", va="top", fontsize=9)
    timeline.text((CUE_TIMES[1] + T - 1) / 2, 0.65, "delay and noisy distractor input", ha="center",
                  fontsize=10, color="0.3")
    timeline.set_title("Delayed XOR: remember two cues and report whether they differ",
                       loc="left", fontsize=15, weight="bold", pad=14)

    for row, (first, second) in enumerate(cases):
        ax = fig.add_subplot(grid[row + 1])
        indices = np.flatnonzero((np.sign(x[:, CUE_TIMES[0], 0]) == first) &
                                 (np.sign(x[:, CUE_TIMES[1], 1]) == second))
        sample = x[indices[0]]
        target = int(y[indices[0]])
        ax.axvspan(CUE_TIMES[0] - 0.36, CUE_TIMES[0] + 0.36, color="#2369a7", alpha=0.09)
        ax.axvspan(CUE_TIMES[1] - 0.36, CUE_TIMES[1] + 0.36, color="#c65737", alpha=0.09)
        ax.axvline(T - 1, color="0.4", ls="--", lw=1)
        ax.plot(np.arange(T), sample[:, 0], color="#2369a7", lw=1.8,
                label="Input channel A" if row == 0 else None)
        ax.plot(np.arange(T), sample[:, 1], color="#c65737", lw=1.8,
                label="Input channel B" if row == 0 else None)
        ax.plot(np.arange(T), sample[:, 2], color="0.52", lw=1.1, alpha=0.75,
                label="Cue timing channel" if row == 0 else None)
        ax.axhline(0, color="0.75", lw=0.8)
        ax.set_xlim(-0.5, T + 3.0)
        ax.set_ylim(-1.25, 1.34)
        ax.set_yticks([-1, 0, 1])
        ax.set_ylabel(f"A={first:+d}, B={second:+d}", fontsize=10)
        ax.text(T + 0.1, 0.57, f"Target {target}", fontsize=11, weight="bold",
                color="#6b3687" if target else "#247449")
        ax.text(T + 0.1, 0.13, "different" if target else "same", fontsize=9,
                color="#6b3687" if target else "#247449")
        ax.grid(axis="x", alpha=0.15)
        if row < len(cases) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time step (answer read at the final step)")
            ax.set_xticks(sorted(set((0, *CUE_TIMES, T - 1))))
        if row == 0:
            ax.legend(loc="upper center", bbox_to_anchor=(0.55, 1.22), ncol=3,
                      frameon=False, fontsize=9)
    fig.savefig(OUT / "delayed_xor_task.png", dpi=220)
    fig.savefig(OUT / "delayed_xor_task.pdf")
    plt.close(fig)


def plot_learning(results: dict) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.5), constrained_layout=True)
    x = np.arange(EPOCHS + 1)
    d2_parts = []
    for condition in CONDITIONS:
        color = condition_color(condition)
        radius = CONDITIONS[condition]
        runs = np.array([results[str(seed)][condition]["accuracy"] for seed in SEEDS])
        mean = runs.mean(axis=0)
        sem = runs.std(axis=0, ddof=1) / np.sqrt(len(SEEDS)) if len(SEEDS) > 1 else np.zeros_like(mean)

        # mean baseline d2 over every generated network in this condition
        d2_values = [results[str(seed)][condition]["baseline_d2"] for seed in SEEDS]
        d2_mean, d2_sd = float(np.mean(d2_values)), float(np.std(d2_values, ddof=1)) if len(SEEDS) > 1 else 0.0
        d2_parts.append(f"$\\rho$={radius:.2f}: $\\overline{{d_2}}$={d2_mean:.4f}")

        reached = [results[str(seed)][condition]["criterion_epoch"] for seed in SEEDS]
        learned = [e for e in reached if e is not None]
        median_epoch = int(np.median(learned)) if learned else None
        for line in runs:
            ax.plot(x, line, color=color, lw=0.8, alpha=0.2)
        criterion_label = f"median {median_epoch} ep" if median_epoch is not None else "not reached"
        ax.plot(x, mean, color=color, lw=2.6,
                label=f"{condition} ($\\rho$={radius:.2f}): {len(learned)}/{len(SEEDS)} learned, {criterion_label}")
        ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.15)
        if median_epoch is not None:
            ax.axvline(median_epoch, color=color, ls="--", lw=1.2, alpha=0.8)
    ax.axhline(0.5, color="0.45", ls=":", lw=1, label="Chance")
    ax.axhline(TARGET_ACCURACY, color="0.3", ls="--", lw=1,
               label=f"{TARGET_ACCURACY:.0%} criterion")
    ax.set(xlabel="Training epoch", ylabel="Held-out delayed-XOR accuracy", ylim=(0.42, 1.02),
           xlim=(0, min(EPOCHS, max(60, max((results[str(seed)][condition]["criterion_epoch"] or 0)
                                         for seed in SEEDS for condition in CONDITIONS) + 10))))
    ax.grid(alpha=0.2)
    ax.legend(loc="center right", frameon=False)
    ax.set_title("Learning from two cues separated in time\n"
                 + "mean baseline $d_2$ over "
                 + f"{len(SEEDS)} networks - " + "   ".join(d2_parts),
                 fontsize=12)
    fig.savefig(OUT / "learning_convergence.png", dpi=220)
    fig.savefig(OUT / "learning_convergence.pdf")
    plt.close(fig)


def plot_sweep(records: list, tag: str = "") -> None:
    """Two figures: d2 vs spectral radius, and d2 vs epochs to criterion."""
    _plot_d2_vs_radius(records, tag)
    _plot_d2_vs_epochs(records, tag)
    _plot_susceptibility(records, tag)
    fit = plot_exponent(records, tag)
    if fit.get("ok"):
        print(f"  [{tag or 'sweep'}] slope = {fit['slope']:+.2f} +- {fit['slope_se']:.2f}"
              f"   k_eff = {fit['k_eff']:.2f}   R^2 = {fit['r2']:.3f}"
              + (f"   | floor model k = {fit['floor_k']:.2f} "
                 f"+- {fit['floor_k_se']:.2f}, M0 = {fit['floor_M0']:.0f}"
                 if "floor_k" in fit else ""), flush=True)


def _sweep_budget(records: list) -> int:
    return max((r.get("epoch_budget") or 0) for r in records) or EPOCHS


def _plot_d2_vs_radius(records: list, tag: str = "") -> None:
    radii = sorted({r["radius"] for r in records})
    seeds = sorted({r["seed"] for r in records})
    mean, sem = [], []
    for x in radii:
        vals = np.array([r["d2"] for r in records if r["radius"] == x])
        mean.append(vals.mean())
        sem.append(vals.std(ddof=1) / np.sqrt(vals.size) if vals.size > 1 else 0.0)
    mean, sem = np.array(mean), np.array(sem)

    fig, ax = plt.subplots(figsize=(8.0, 5.4), constrained_layout=True)
    ax.scatter([r["radius"] for r in records], [r["d2"] for r in records],
               s=22, color="0.62", alpha=0.45, linewidth=0, zorder=2,
               label=f"individual networks (n={len(seeds)} per radius)")
    ax.fill_between(radii, mean - sem, mean + sem, color=PALETTE[0], alpha=0.25,
                    zorder=3, label="mean $\\pm$ s.e.m.")
    ax.plot(radii, mean, color=PALETTE[0], lw=2.4, marker="o", ms=5, zorder=4,
            label="mean")
    ax.set(xlabel="initial spectral radius  $\\rho(W)$",
           ylabel="baseline $d_2$ (population mean activity)")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Baseline $d_2$ against spectral radius", fontsize=12)
    stem = "sweep_d2_vs_radius" + (f"_{tag}" if tag else "")
    fig.savefig(OUT / f"{stem}.png", dpi=220)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)


def _plot_d2_vs_epochs(records: list, tag: str = "") -> None:
    budget = _sweep_budget(records)
    learned = [r for r in records if r["criterion_epoch"] is not None]
    failed = [r for r in records if r["criterion_epoch"] is None]

    fig, ax = plt.subplots(figsize=(8.0, 5.4), constrained_layout=True)
    sc = ax.scatter([r["criterion_epoch"] for r in learned], [r["d2"] for r in learned],
                    c=[r["radius"] for r in learned], cmap=SWEEP_CMAP, s=55,
                    edgecolor="white", linewidth=0.5, zorder=3)
    fig.colorbar(sc, ax=ax, label="initial spectral radius  $\\rho(W)$")
    if failed:
        ax.scatter([budget] * len(failed), [r["d2"] for r in failed], marker=">",
                   s=60, color="0.55", zorder=3,
                   label=f"censored at budget (n={len(failed)})")
        ax.axvline(budget, color="0.55", ls="--", lw=1.1, zorder=1)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    lo = min([r["criterion_epoch"] for r in learned], default=1)
    ax.set_xscale("log")
    ax.set(xlabel=f"epochs to reach {TARGET_ACCURACY:.0%} criterion "
                  f"(budget {budget}, log scale)",
           ylabel="baseline $d_2$ (population mean activity)",
           xlim=(max(lo * 0.75, 0.8), budget * 1.35))
    ax.grid(alpha=0.2)
    mode = ("recurrent weights FROZEN (reservoir)" if records[0].get("frozen")
            else "all weights trained")
    ax.set_title(f"Baseline $d_2$ against learning speed - {mode}\n"
                 f"{len(learned)}/{len(records)} reached criterion within {budget} epochs",
                 fontsize=12)
    stem = "sweep_d2_vs_epochs" + (f"_{tag}" if tag else "")
    fig.savefig(OUT / f"{stem}.png", dpi=220)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)


def _plot_susceptibility(records: list, tag: str = "") -> None:
    """Susceptibility against spectral radius, and against learning speed."""
    if not any("susceptibility" in r for r in records):
        return
    recs = [r for r in records if r.get("susceptibility") is not None]
    if not recs:
        return
    budget = _sweep_budget(recs)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), constrained_layout=True)

    # --- left: chi vs rho -------------------------------------------------
    ax = axes[0]
    rho = np.array([r["radius"] for r in recs])
    chi = np.array([r["susceptibility"] for r in recs])
    ax.scatter(rho, chi, s=16, color="0.70", alpha=0.35, linewidth=0, zorder=2,
               label="individual networks")
    radii = sorted(set(rho))
    med = [float(np.median(chi[rho == x])) for x in radii]
    ax.plot(radii, med, "o-", color=PALETTE[0], lw=2.2, ms=5, zorder=4,
            label="median")
    ax.set_yscale("log")
    ax.set(xlabel=r"initial spectral radius  $\rho(W)$",
           ylabel=r"susceptibility  $\chi = N\,\mathrm{Var}(m)$")
    ax.grid(alpha=0.2, which="both")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(r"$\chi$ diverges as $\rho \to 1$", loc="left",
                 fontsize=11, weight="bold")

    # --- right: chi vs epochs, coloured by rho ---------------------------
    ax = axes[1]
    learned = [r for r in recs if r["criterion_epoch"] is not None]
    failed = [r for r in recs if r["criterion_epoch"] is None]
    if learned:
        sc = ax.scatter([r["criterion_epoch"] for r in learned],
                        [r["susceptibility"] for r in learned],
                        c=[r["radius"] for r in learned], cmap=SWEEP_CMAP, s=42,
                        edgecolor="white", linewidth=0.4, zorder=3)
        fig.colorbar(sc, ax=ax, label=r"initial spectral radius  $\rho(W)$")
    if failed:
        ax.scatter([budget] * len(failed), [r["susceptibility"] for r in failed],
                   marker=">", s=46, color="0.55", zorder=3,
                   label=f"censored (n={len(failed)})")
        ax.axvline(budget, color="0.55", ls="--", lw=1.0, zorder=1)
        ax.legend(frameon=False, fontsize=9, loc="lower left")
    lo = min([r["criterion_epoch"] for r in learned], default=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set(xlabel=f"epochs to {TARGET_ACCURACY:.0%} criterion (budget {budget})",
           ylabel=r"susceptibility  $\chi$",
           xlim=(max(lo * 0.75, 0.8), budget * 1.35))
    ax.grid(alpha=0.2, which="both")
    ax.set_title(r"high $\chi$ goes with fast learning", loc="left",
                 fontsize=11, weight="bold")

    mode = ("recurrent FROZEN (reservoir)" if recs[0].get("frozen")
            else "all weights trained")
    fig.suptitle(f"Susceptibility, spectral radius and learning speed - {mode}",
                 fontsize=13, weight="bold")
    stem = "sweep_susceptibility" + (f"_{tag}" if tag else "")
    fig.savefig(OUT / f"{stem}.png", dpi=220)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)


def fit_exponent(records: list, min_frac: float = 0.5, floor: bool = True) -> dict:
    """Fit median epochs M against spectral radius.

    Power law   : log M = a log(rho) + b      ->  k_eff = -a/2
    Floor model : M = M0 + C rho^(-2k)        ->  k_eff = k, M0 the optimiser's
                  minimum time, which the single-mode derivation does not have.
    Only radii whose convergence fraction reaches `min_frac` are used, so the
    fit is not driven by heavily censored points.
    """
    from collections import defaultdict
    by, tot = defaultdict(list), defaultdict(int)
    for r in records:
        k = round(r["radius"], 6)
        tot[k] += 1
        if r["criterion_epoch"] is not None:
            by[k].append(r["criterion_epoch"])
    radii = sorted(k for k in by if len(by[k]) / tot[k] >= min_frac)
    out = {"radii": radii, "n_radii": len(radii),
           "median": [float(np.median(by[k])) for k in radii],
           "frac": [len(by[k]) / tot[k] for k in radii]}
    if len(radii) < 3:
        out["ok"] = False
        return out
    x, y = np.log(np.array(radii)), np.log(np.array(out["median"]))
    n = len(x)
    a, b = np.polyfit(x, y, 1)
    resid = y - (a * x + b)
    se = float(np.sqrt((resid @ resid) / (n - 2) / ((x - x.mean()) @ (x - x.mean()))))
    ss = float(1 - (resid @ resid) / (((y - y.mean()) ** 2).sum()))
    out.update(ok=True, slope=float(a), slope_se=se, intercept=float(b),
               r2=ss, k_eff=float(-a / 2), k_se=se / 2)
    if floor and n >= 4:
        try:
            from scipy.optimize import curve_fit
            rr = np.array(radii); mm = np.array(out["median"])

            def model(r, m0, c, k):
                return np.log(m0 + c * r ** (-2.0 * k))

            par, cov = curve_fit(model, rr, np.log(mm),
                                 p0=[max(mm.min() * 0.7, 1.0), 1.0, max(-a / 2, 0.5)],
                                 bounds=([0.0, 1e-9, 0.0], [mm.min(), np.inf, 60.0]),
                                 maxfev=40000)
            pred = model(rr, *par)
            r2f = float(1 - ((np.log(mm) - pred) ** 2).sum()
                        / ((np.log(mm) - np.log(mm).mean()) ** 2).sum())
            out.update(floor_M0=float(par[0]), floor_C=float(par[1]),
                       floor_k=float(par[2]), floor_k_se=float(np.sqrt(cov[2, 2])),
                       floor_r2=r2f)
        except Exception as exc:                       # fit is optional
            out["floor_error"] = repr(exc)
    return out


def plot_exponent(records: list, tag: str = "", k_task: int | None = None) -> dict:
    """Log-log median-epochs vs rho, with the fitted exponent annotated."""
    fit = fit_exponent(records)
    budget = _sweep_budget(records)
    k_task = (T - 1 - CUE_TIMES[0]) if k_task is None else k_task
    fig, ax = plt.subplots(figsize=(7.6, 5.6), constrained_layout=True)

    learned = [r for r in records if r["criterion_epoch"] is not None]
    ax.scatter([r["radius"] for r in learned], [r["criterion_epoch"] for r in learned],
               s=14, color="0.72", alpha=0.35, linewidth=0, zorder=2,
               label="individual networks")
    if fit.get("ok"):
        ax.plot(fit["radii"], fit["median"], "o-", color=PALETTE[0], lw=2.0, ms=6,
                zorder=4, label="median per radius")
        xs = np.linspace(min(fit["radii"]), max(fit["radii"]), 200)
        ax.plot(xs, np.exp(fit["intercept"]) * xs ** fit["slope"], "--",
                color=PALETTE[1], lw=1.8, zorder=5,
                label=(f"power law: slope {fit['slope']:+.2f}$\\pm${fit['slope_se']:.2f}"
                       f"  ($k_{{\\rm eff}}$={fit['k_eff']:.2f})"))
        if "floor_k" in fit:
            ax.plot(xs, fit["floor_M0"] + fit["floor_C"] * xs ** (-2 * fit["floor_k"]),
                    "-", color=PALETTE[2], lw=1.8, zorder=5,
                    label=(f"floor model: $k$={fit['floor_k']:.2f}"
                           f"$\\pm${fit['floor_k_se']:.2f}, "
                           f"$M_0$={fit['floor_M0']:.0f}"))
        # reference slope predicted by the single-mode result
        xm = float(np.mean(fit["radii"])); ym = float(np.median(fit["median"]))
        ax.plot(xs, ym * (xs / xm) ** (-2 * k_task), ":", color="0.35", lw=1.6,
                zorder=3, label=f"predicted $M\\propto\\rho^{{-2k}}$, $k$={k_task}")
    ax.axhline(budget, color="0.6", ls="--", lw=1.0, zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set(xlabel=r"initial spectral radius  $\rho(W)$",
           ylabel=f"epochs to {TARGET_ACCURACY:.0%} criterion   (1 epoch = "
                  f"{BATCHES_PER_EPOCH} updates)")
    ax.grid(alpha=0.2, which="both")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    mode = ("recurrent FROZEN (reservoir)" if records[0].get("frozen")
            else "all weights trained")
    ax.set_title(f"Learning time against spectral radius - {mode}", fontsize=12)
    stem = "sweep_exponent" + (f"_{tag}" if tag else "")
    fig.savefig(OUT / f"{stem}.png", dpi=220)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)
    return fit


def sweep(radii=None, seeds=None, epochs: int | None = None,
          freeze: bool | None = None, tag: str | None = None,
          save_matrices: bool = False, plots: bool = True) -> list:
    """Sweep spectral radius; measure baseline d2 and epochs to criterion.

    radii  : iterable of spectral radii (default: SWEEP_POINTS values spanning
             SWEEP_MIN..SWEEP_MAX inclusive).
    seeds  : iterable of network ids (default: SEEDS).
    epochs : training budget per run (default: SWEEP_EPOCHS). A run that has
             not reached criterion by then is recorded as criterion_epoch=None
             and drawn as a grey cross.
    Every network is built once and only rescaled, so a given seed is the same
    matrix at every radius -- the sweep is paired across radii.
    """
    radii = np.linspace(SWEEP_MIN, SWEEP_MAX, SWEEP_POINTS) if radii is None else np.asarray(radii, dtype=float)
    seeds = SEEDS if seeds is None else tuple(seeds)
    budget = SWEEP_EPOCHS if epochs is None else int(epochs)
    frozen = FREEZE_RECURRENT if freeze is None else bool(freeze)
    tag = (tag if tag is not None else ("frozen" if frozen else "trained"))
    assert budget >= 3
    assert radii.size and (radii > 0).all()
    records = []
    total = len(seeds) * radii.size
    for seed in seeds:
        base = initial_weights(seed)
        rng = np.random.default_rng(seed + 20_000)
        random_input = rng.normal(0, RANDOM_INPUT_SD, (BASELINE_STEPS, 3)).astype("float32")
        for radius in radii:
            recurrent = base[0] * np.float32(radius)       # keep float32 for torch
            assert recurrent.dtype == np.float32
            actual = float(np.max(np.abs(np.linalg.eigvals(recurrent))))
            assert abs(actual - radius) < 1e-4, (actual, radius)
            if save_matrices:
                plot_matrix(recurrent, f"rho{radius:.3f}", float(radius), seed)
            mean_hidden = baseline_activity(recurrent, base[1],
                                            random_input).mean(axis=1)
            d2, _ = ar_d2(mean_hidden)
            chi = susceptibility(mean_hidden)
            result = train_one((recurrent, base[1], base[2]), seed,
                               epochs=budget, freeze=frozen)
            records.append({"seed": int(seed), "radius": float(radius), "d2": d2,
                            "susceptibility": chi,
                            "criterion_epoch": result["criterion_epoch"],
                            "epoch_budget": result["epoch_budget"],
                            "frozen": frozen,
                            "error_auc": result["error_auc"],
                            "error_auc_norm": result["error_auc_norm"],
                            "final_accuracy": result["accuracy"][-1],
                            **({"accuracy_curve": result["accuracy"]}
                               if SAVE_CURVES else {}),
                            "trained_spectral_radius": result["trained_spectral_radius"],
                            # full per-epoch curves, needed for area-under-error-curve
                            # metrics; rounded to keep the JSON a sane size
                            "accuracy_curve": [round(float(a), 5) for a in result["accuracy"]],
                            "loss_curve": [round(float(l), 5) for l in result["loss"]]})
            print(f"[{len(records):>4}/{total}] seed {seed} rho {radius:.3f} "
                  f"d2 {d2:.4f} chi {chi:.4f} criterion {result['criterion_epoch']} "
                  f"auc {result['error_auc']:.1f} "
                  f"final {result['accuracy'][-1]:.3f}", flush=True)
    if plots:
        plot_sweep(records, tag=tag)
    with (OUT / f"sweep_results_{tag}.json").open("w") as f:
        json.dump({"settings": {"units": N, "radii": [float(r) for r in radii],
                                "seeds": list(seeds), "epochs": budget,
                                "freeze_recurrent": frozen, "tag": tag,
                                "criterion_accuracy": TARGET_ACCURACY,
                                "ar_order": AR_ORDER, "baseline_steps": BASELINE_STEPS,
                                "baseline_burn": BASELINE_BURN,
                                "sequence_length": T, "cue_times": list(CUE_TIMES),
                                "task_horizon_k": T - 1 - CUE_TIMES[0],
                                "batches_per_epoch": BATCHES_PER_EPOCH,
                                "batch_size": BATCH_SIZE,
                                "random_input_sd": RANDOM_INPUT_SD,
                                "learning_rate": LEARNING_RATE,
                                "save_curves": SAVE_CURVES},
                   "records": records}, f, indent=2)
    return records


def lag_sweep(radii=None, lags=None, seed: int = 1, epochs: int | None = None,
              freeze: bool | None = None, tag: str | None = None,
              plots: bool = True, networks: int = 1, seeds=None) -> list:
    """Sweep the task lag (sequence length T) against the spectral radius.

    radii    : spectral radii (default 0.50..1.00 step 0.05)
    lags     : sequence lengths T (default 8..100 step 2). Cue times stay fixed,
               so the delay from the last cue to the readout grows with the lag
               and the credit-assignment horizon is k = T - 1 - CUE_TIMES[0].
    networks : how many random networks per grid cell.  networks=1 reproduces
               the original single-network sweep exactly.  With N > 1 the seeds
               are seed, seed+1, ... seed+N-1 and every (lag, radius) cell holds
               N records.
    seeds    : explicit seed list; overrides `networks` when given.

    On aggregation.  The figures collapse a cell with a MEDIAN in which a run
    that never reached criterion counts as +inf, so a cell stays grey until
    fewer than half the networks solved.  Taking the mean of only the networks
    that DID solve would report the fastest draws of N and bias the hard cells
    toward "easy" -- on this task a cell with a 12% solve rate reports roughly a
    third of the true difficulty.  The error-curve integral avoids the issue
    entirely: it is defined for every run, so those panels are never censored.

    The baseline d2 and susceptibility do NOT depend on T -- they come from
    free-running activity -- so they are computed once per (network, radius) and
    reused across every lag.
    """
    global T
    radii = np.arange(0.50, 1.0001, 0.05) if radii is None else np.asarray(radii, dtype=float)
    lags = np.arange(8, 101, 2) if lags is None else np.asarray(lags, dtype=int)
    budget = SWEEP_EPOCHS if epochs is None else int(epochs)
    frozen = FREEZE_RECURRENT if freeze is None else bool(freeze)
    tag = (tag if tag is not None else ("frozen" if frozen else "trained"))
    if seeds is None:
        assert int(networks) >= 1, "networks must be >= 1"
        seed_list = tuple(int(seed) + i for i in range(int(networks)))
    else:
        seed_list = tuple(int(s) for s in seeds)
        assert seed_list, "seeds must not be empty"
    assert radii.size and (radii > 0).all()
    assert lags.size and (lags > CUE_TIMES[1] + 1).all(), "every lag must exceed CUE_TIMES[1]+1"

    original_T = T

    # --- baseline once per (network, radius): independent of the lag -------
    baseline = {}
    for s in seed_list:
        base = initial_weights(s)
        rng = np.random.default_rng(s + 20_000)
        random_input = rng.normal(0, RANDOM_INPUT_SD, (BASELINE_STEPS, 3)).astype("float32")
        for radius in radii:
            recurrent = base[0] * np.float32(radius)
            actual = float(np.max(np.abs(np.linalg.eigvals(recurrent))))
            assert abs(actual - radius) < 1e-4, (actual, radius)
            mean_hidden = baseline_activity(recurrent, base[1], random_input).mean(axis=1)
            baseline[(s, float(radius))] = (ar_d2(mean_hidden)[0], susceptibility(mean_hidden),
                                            recurrent, base[1], base[2], actual)
    print(f"baselines done ({len(seed_list)} networks x {len(radii)} radii); now "
          f"{len(radii)*len(lags)*len(seed_list)} trainings", flush=True)

    records = []
    total = len(radii) * lags.size * len(seed_list)
    try:
        for lag in lags:
            T = int(lag)                      # make_batch and forward read this
            for radius in radii:
                for s in seed_list:
                    d2, chi, recurrent, uin, vout, actual = baseline[(s, float(radius))]
                    result = train_one((recurrent, uin, vout), s,
                                       epochs=budget, freeze=frozen)
                    records.append({"seed": int(s), "radius": float(radius),
                                    "lag": int(lag),
                                    "task_horizon_k": int(lag) - 1 - CUE_TIMES[0],
                                    "d2": d2, "susceptibility": chi,
                                    "criterion_epoch": result["criterion_epoch"],
                                    "error_auc": result["error_auc"],
                                    "error_auc_norm": result["error_auc_norm"],
                                    "epoch_budget": result["epoch_budget"],
                                    "frozen": frozen,
                                    "final_accuracy": result["accuracy"][-1],
                                    "initial_spectral_radius": actual,
                                    "trained_spectral_radius": result["trained_spectral_radius"]})
                    print(f"[{len(records):>5}/{total}] lag {lag:>3} rho {radius:.2f} "
                          f"seed {s:<4} d2 {d2:.4f} criterion {result['criterion_epoch']} "
                          f"auc {result['error_auc']:.1f}", flush=True)
    finally:
        T = original_T                        # never leave the module mutated

    if plots:
        plot_lag_sweep(records, tag)
    with (OUT / f"lag_sweep_results_{tag}.json").open("w") as f:
        json.dump({"settings": {"units": N, "seed": int(seed_list[0]),
                                "seeds": [int(s) for s in seed_list],
                                "networks": len(seed_list),
                                "radii": [float(r) for r in radii],
                                "lags": [int(l) for l in lags],
                                "epochs": budget, "freeze_recurrent": frozen,
                                "tag": tag, "cue_times": list(CUE_TIMES),
                                "criterion_accuracy": TARGET_ACCURACY,
                                "ar_order": AR_ORDER,
                                "baseline_steps": BASELINE_STEPS,
                                "baseline_burn": BASELINE_BURN,
                                "batches_per_epoch": BATCHES_PER_EPOCH,
                                "batch_size": BATCH_SIZE,
                                "learning_rate": LEARNING_RATE},
                   "records": records}, f, indent=2)
    return records


def _lag_grid(records: list, xkey: str, ckey: str, agg: str = "median"):
    """Reshape records into (lags, xvalues, colour-grid) for pcolormesh.

    Several networks may share a (lag, radius) cell.  They are collapsed with:

      "median"  : a run that never reached criterion counts as +inf, so the cell
                  is grey only when fewer than half the networks solved.  This
                  is the censoring-safe choice for `criterion_epoch`.
      "geomean" : geometric mean, for quantities defined on every run such as
                  `error_auc`.  Any missing value makes the cell grey.

    With one network per cell both reduce to that network's own value, so the
    figure is identical to the original single-network version.
    """
    lags = np.array(sorted({r["lag"] for r in records}))
    radii = np.array(sorted({r["radius"] for r in records}))
    xs = np.array([np.median([r[xkey] for r in records if r["radius"] == q])
                   for q in radii])
    cells: dict = {}
    for r in records:
        v = r.get(ckey)
        cells.setdefault((r["lag"], r["radius"]), []).append(
            np.inf if v is None else float(v))
    grid = np.full((len(lags), len(radii)), np.nan)
    li = {l: i for i, l in enumerate(lags)}
    ri = {q: j for j, q in enumerate(radii)}
    for (lag, q), vals in cells.items():
        a = np.asarray(vals, dtype=float)
        if agg == "geomean":
            v = np.exp(np.mean(np.log(np.maximum(a, 1e-12))))
        else:
            v = float(np.median(a))
        grid[li[lag], ri[q]] = v if np.isfinite(v) else np.nan
    order = np.argsort(xs)
    return lags, xs[order], grid[:, order]


def plot_lag_sweep(records: list, tag: str = "") -> None:
    """Three heatmaps: lag against d2 / rho, coloured by learning cost."""
    from matplotlib.colors import LogNorm
    panels = [("d2", "criterion_epoch", r"baseline $d_2$",
               "epochs to criterion", "lag_d2_epochs"),
              ("radius", "criterion_epoch", r"spectral radius  $\rho(W)$",
               "epochs to criterion", "lag_radius_epochs"),
              ("d2", "error_auc", r"baseline $d_2$",
               "error-curve integral", "lag_d2_auc")]
    for xkey, ckey, xlabel, clabel, stem in panels:
        if not any(r.get(ckey) is not None for r in records):
            continue
        n_net = len({r["seed"] for r in records})
        lags, xs, grid = _lag_grid(records, xkey, ckey,
                                   "median" if ckey == "criterion_epoch" else "geomean")
        finite = grid[np.isfinite(grid) & (grid > 0)]
        if finite.size == 0:
            continue
        fig, ax = plt.subplots(figsize=(7.8, 5.8), constrained_layout=True)
        # light = cheap, dark = expensive; unsolved gets a dark swatch
        cmap = plt.get_cmap(LAG_CMAP).copy()
        cmap.set_bad("0.25")                  # never reached criterion
        mesh = ax.pcolormesh(xs, lags, grid, cmap=cmap, shading="nearest",
                             norm=LogNorm(vmin=finite.min(), vmax=finite.max()))
        cb = fig.colorbar(mesh, ax=ax)
        cb.set_label(f"{clabel}  (log scale)")
        ax.set(xlabel=xlabel, ylabel="task lag  $T$  (time steps)")
        xname = "$d_2$" if xkey == "d2" else r"$\rho$"
        budget_txt = records[0]["epoch_budget"]
        seed_txt = records[0]["seed"]
        who = (f"seed {seed_txt}" if n_net == 1
               else f"median of {n_net} networks")
        grey = (f"grey = never reached criterion within {budget_txt} epochs"
                if n_net == 1 else
                f"grey = fewer than half of {n_net} networks solved within "
                f"{budget_txt} epochs")
        ax.set_title(f"{clabel} across lag and {xname} - {who}\n{grey}",
                     fontsize=11)
        fig.savefig(OUT / f"{stem}_{tag}.png", dpi=220)
        fig.savefig(OUT / f"{stem}_{tag}.pdf")
        plt.close(fig)


def main() -> None:
    assert N >= 2 and AR_ORDER >= 1 and 0 <= CUE_TIMES[0] < CUE_TIMES[1] < T
    assert 0 <= BASELINE_BURN < BASELINE_STEPS and SEEDS
    assert len(CONDITIONS) >= 2 and all(r > 0 for r in CONDITIONS.values())
    baseline = {}
    results = {}
    for seed in SEEDS:
        base_weights = initial_weights(seed)
        rng = np.random.default_rng(seed + 20_000)
        random_input = rng.normal(0, RANDOM_INPUT_SD, (BASELINE_STEPS, 3)).astype("float32")
        results[str(seed)] = {}
        if seed == SEEDS[0]:
            baseline["random_input"] = random_input[BASELINE_BURN:]
        for condition, radius in CONDITIONS.items():
            weights = (base_weights[0] * radius, base_weights[1], base_weights[2])
            actual_radius = float(np.max(np.abs(np.linalg.eigvals(weights[0]))))
            assert abs(actual_radius - radius) < 1e-4, (actual_radius, radius)
            plot_matrix(weights[0], condition, radius, seed)
            activity = baseline_activity(weights[0], weights[1], random_input)
            mean_hidden = activity.mean(axis=1)
            d2, phi = ar_d2(mean_hidden)
            if seed == SEEDS[0]:
                baseline[condition] = {"mean_hidden": mean_hidden, "d2": d2}
            result = train_one(weights, seed)
            results[str(seed)][condition] = {"initial_spectral_radius": actual_radius,
                                            "baseline_d2": d2, "ar_coefficients": phi.tolist(), **result}
            print(seed, condition, "d2", round(d2, 4), "criterion", result["criterion_epoch"],
                  "final accuracy", round(result["accuracy"][-1], 3), flush=True)
    plot_baseline(baseline)
    plot_task()
    plot_learning(results)
    with (OUT / "simulation_results.json").open("w") as f:
        json.dump({"settings": {"units": N, "initial_spectral_radii": CONDITIONS, "epochs": EPOCHS, "seeds": SEEDS, "task": "delayed XOR",
                                "cue_times": CUE_TIMES, "sequence_length": T, "ar_order": AR_ORDER, "random_input_sd": RANDOM_INPUT_SD,
                                "baseline_steps": BASELINE_STEPS, "baseline_burn": BASELINE_BURN,
                                "criterion_accuracy": TARGET_ACCURACY}, "runs": results}, f, indent=2)


if __name__ == "__main__":
    main()



