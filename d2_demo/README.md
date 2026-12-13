# <i>d</i><sub>2</sub>: distance from criticality, from data

This folder shows, step by step, how we measure how far neural activity is from criticality (<i>d</i><sub>2</sub>) in different
kinds of recordings. Every notebook runs on the small data files included here.

## What <i>d</i><sub>2</sub> is

Fit an autoregressive (AR) model of order p to a z-scored activity series,

x[t] = φ₁ x[t−1] + … + φₚ x[t−p] + noise,

and take **<i>d</i><sub>2</sub> = (1 − Σφ) / √p**.

- <i>d</i><sub>2</sub> = 0 is critical: the coefficients sum to 1, so a fluctuation neither dies out nor grows.
- A series with no temporal structure (white noise) has every φ = 0, so <i>d</i><sub>2</sub> = 1/√p.

The coefficients come from the Yule–Walker equations, which need only the autocorrelation of the series. All
notebooks use `d2_core.d2` in [`d2_core/d2.py`](d2_core/d2.py), which fits the AR model with statsmodels'
Yule–Walker routine. The ferret data come in separate pieces, so that notebook pools the autocorrelation across
the pieces and solves the Yule–Walker equations from it with its own two short functions.

## The notebooks

| Folder | Data | What it shows |
|---|---|---|
| [`1_continuous_spikes/a_mouse`](1_continuous_spikes/a_mouse/mouse_d2.ipynb) | 1 h of spike times, 43 neurons, mouse motor cortex | choosing the bin size (Gaussianity) and AR order (BIC elbow), <i>d</i><sub>2</sub> per 5 min window, whether the ranking of the twelve windows holds at other orders and bin sizes |
| [`1_continuous_spikes/b_rnn`](1_continuous_spikes/b_rnn/rnn_d2.ipynb) | simulated: a 64-unit recurrent network (`rnn.py`) | <i>d</i><sub>2</sub> follows the network's known distance from criticality |
| [`2_truncated_spikes_ferret`](2_truncated_spikes_ferret/ferret_d2.ipynb) | 37 min of spike times, 32 cells, ferret visual cortex during gratings | <i>d</i><sub>2</sub> from separate pieces of activity: one autocorrelation pooled across the pieces |
| [`3_human_seeg`](3_human_seeg/human_d2.ipynb) | 6 min of raw signal (two 180 s windows) from a frontal-cortex contact in each of 10 patients | the full human pipeline: resampling, line-noise notches, artifact check, gamma envelope, Gaussian smoothing, <i>d</i><sub>2</sub>, and whether the ranking of the 20 windows holds across smoothing widths and AR orders |
| [`3_human_seeg`](3_human_seeg/contact_selection.ipynb) | one patient's frontal-cortex contacts (21 listed, 1 h of signal from the 4 candidates) | how the contact behind <i>d</i><sub>2</sub> is chosen: one candidate per rod from the anatomy, three signal scores, the pick |

## Running

From the top folder of the repository:

```
pip install -r requirements.txt
jupyter lab
```

Open a notebook in `d2_demo/` and run all cells. Each takes from a few seconds to about a minute.

## Folders

- `d2_core/`: <i>d</i><sub>2</sub>, the autocorrelation and AR fit behind it, and helpers for binning spikes and choosing parameters.
- `1_continuous_spikes/a_mouse/data/`, `2_truncated_spikes_ferret/data/`: cut from the full mouse and ferret
  recordings (ferret: Ritter et al., 2017, see References), which are available from the corresponding authors.
- `3_human_seeg/data/`: the human samples carry no dates, clock times, original file names or patient identifiers,
  and are numbered in random order; the script that made them is not public, because it would link them to patients.

## References

Chopra, Zhong et al., *Criticality predicts learning* (in revision).

The <i>d</i><sub>2</sub> computed here is defined by Euclidean distance:

Sooter JS, Fontenele AJ, Ly C, Barreiro AK, Shew WL. Cortex deviates from criticality during action and deep sleep: a
temporal renormalization group approach. *bioRxiv* (2024). https://doi.org/10.1101/2024.05.29.596499

The published method defines <i>d</i><sub>2</sub> with another method (Kullback–Leibler divergence):

Sooter JS, Fontenele AJ, Barreiro AK, Ly C, Hengen KB, Shew WL. Defining and measuring proximity to criticality based
on univariate time series. *Proc. Natl. Acad. Sci. USA* 123(44), e2526984123 (2026).
https://doi.org/10.1073/pnas.2526984123

The ferret recordings were collected and first published in:

Ritter NJ, Anderson NM, Van Hooser SD. Visual stimulus speed does not influence the rapid emergence of direction
selectivity in ferret visual cortex. *J. Neurosci.* 37(6), 1557–1567 (2017). https://doi.org/10.1523/JNEUROSCI.3365-16.2016
