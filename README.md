# Criticality predicts learning: code

Code for Chopra, Zhong et al., *A single dynamical property can account for the capacity to learn, from artificial
networks to the mammalian brain* (in revision).

A system is *critical* when it sits at a phase transition: the boundary between activity that dies out quickly (order) and growing exponentially (chaos). Near this boundary, signals can spread through the system without fading or saturating, so the system has its widest dynamic range and its greatest capacity to transmit and store information.

<table>
  <tr>
    <td align="center"><img src="d2_demo/images/order.gif" width="233" alt="Ordered: activity dies out"></td>
    <td align="center"><img src="d2_demo/images/critical.gif" width="233" alt="Critical: activity persists and fluctuates"></td>
    <td align="center"><img src="d2_demo/images/chaos.gif" width="233" alt="Chaotic: activity saturates"></td>
  </tr>
  <tr>
    <td align="center">Order: vanishing activity</td>
    <td align="center">Critical: activity persists and fluctuates</td>
    <td align="center">Chaos: exploding activity</td>
  </tr>
</table>

A real brain is never exactly critical; it sits some distance from the boundary, and that distance differs between individuals. We hypothesized that this distance, measured from resting activity before any learning, predicts how well a system learns. We tested it in recurrent neural networks, mice, ferrets and humans.

We measure the distance with <i>d</i><sub>2</sub>: fit an autoregressive model to a population's activity, and take how far its coefficients are from those of a critical system. All it needs is one time series of population activity, such as summed spike counts or the high-gamma envelope of intracranial EEG. To compute it on your own data, look at our tutorial: d2_demo/README.md.

<table>
  <tr>
    <td align="center"><img src="d2_demo/images/renormalization.gif" width="400" alt="Coarse-graining a critical signal leaves it self-similar; away from criticality it becomes white noise"></td>
    <td align="center"><img src="d2_demo/images/d2_calculation_workflow.png" width="387" alt="d2 workflow: measure a time series, fit an AR(p) model, calculate the distance to criticality"></td>
  </tr>
</table>

## What is here

1. [`d2_demo/`](d2_demo/README.md) shows how we measure proximity to criticality from a system's activity. The
   measure, <i>d</i><sub>2</sub>, comes from Sooter et al. (2024). The folder is a short, self-contained walk-through
   of how <i>d</i><sub>2</sub> is computed from population spike data (mouse and ferret), stereo-EEG data (human) and
   the simulated activity of a recurrent neural network, on small data sample in the folder.

2. [`chopra_zhong_2026/`](chopra_zhong_2026/README.md) holds the code that reproduces the figures and statistics of
   the paper. The animal (mouse and ferret) and model results (Figs. 1–4 and 5K) can be fully reproduced from this
   repository. The code of the human analyses is included, but the human clinical data are available only on request
   to the corresponding authors, with a data use agreement with Washington University (see the paper's Data
   availability statement).

Other READMEs in sub-folders describe things in more details:

```
.
├── README.md                                     this file
├── d2_demo/
│   ├── README.md                                 what d2 is, the notebooks, references
│   ├── 1_continuous_spikes/a_mouse/README.md     mouse data: electrodes, recording, spike sorting
│   ├── 2_truncated_spikes_ferret/README.md       ferret data: anesthetized recording with bursty spikes
│   └── 3_human_seeg/README.md                    human data: high-gamma envelope as a proxy for multi-unit activity
└── chopra_zhong_2026/
    ├── README.md                                 figure panels and stats stables in their own notebooks
    └── fig4_models/nonlinear_rnn/README.md       the nonlinear recurrent network of Fig. 4 D–F
```

## Setup

Python 3.12, with the pinned versions in `requirements.txt`:

```
pip install -r requirements.txt jupyterlab
jupyter lab
```

## License

MIT (see `LICENSE`).
