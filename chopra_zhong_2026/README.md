# Reproducing the figures of Chopra, Zhong et al. (2026)

Every figure of the paper, with the notebook that makes it and the tables it reads. Each notebook runs from its own
folder and reads only files in this repository. Figures are written to an `output/` folder next to the notebook.

See [`../d2_demo/`](../d2_demo/README.md), for a light demo on how <i>d</i><sub>2</sub> (proximity to criticality) is computed.

**Every number in the text and legends:** [`statistics_by_figure.csv`](statistics_by_figure.csv) lists each statistics quoted in the manuscript, by figure and panel, with the notebook or output table it comes from.
Some human numbers that come from the restricted data, so it's not shown.

## Figures and notebooks

### Main figures

| Figure | Panels | Notebook |
|---|---|---|
| 1 Prey capture | A–B | schematics (no code) |
| | C | example rasters: *not yet included* |
| | D | [`supplementary/S2_ar2_triangles.ipynb`](supplementary/S2_ar2_triangles.ipynb) (three of the Fig. S2 maps) |
| | E | [`fig1_prey_capture/fig1E_S3_baseline_setpoint.ipynb`](fig1_prey_capture/fig1E_S3_baseline_setpoint.ipynb) |
| | F–J | [`fig1_prey_capture/fig1_prey_capture.ipynb`](fig1_prey_capture/fig1_prey_capture.ipynb) |
| | learning metrics behind H–J (fits of each mouse's learning curve) | [`fig1_prey_capture/prey_capture_learning_metrics.ipynb`](fig1_prey_capture/prey_capture_learning_metrics.ipynb) |
| 2 Ladder | A | schematic (no code) |
| | B | [`fig2_ladder/fig2B_cross_types.ipynb`](fig2_ladder/fig2B_cross_types.ipynb) |
| | C | [`fig2_ladder/fig2C_trot_learning.ipynb`](fig2_ladder/fig2C_trot_learning.ipynb) |
| | D–H | [`fig2_ladder/fig2_ladder_learning.ipynb`](fig2_ladder/fig2_ladder_learning.ipynb) |
| | I–J | [`fig2_ladder/fig2IJ_manifold.ipynb`](fig2_ladder/fig2IJ_manifold.ipynb); robustness to the alignment penalties and the area estimator (Methods): [`fig2_ladder/MDS_robustness_windows.ipynb`](fig2_ladder/MDS_robustness_windows.ipynb) |
| 3 Ferret | A | schematic (no code) |
| | B–E | [`fig3_ferret/fig3_ferret.ipynb`](fig3_ferret/fig3_ferret.ipynb) |
| 4 Models | A–C | analytical model: [`fig4_models/fig4ABC_analytical_model.ipynb`](fig4_models/fig4ABC_analytical_model.ipynb) |
| | D–F | tanh RNN: [`fig4_models/nonlinear_rnn/fig4_nonlinear_rnn.ipynb`](fig4_models/nonlinear_rnn/fig4_nonlinear_rnn.ipynb) (simulation code and saved runs in the same folder; see its [README](fig4_models/nonlinear_rnn/README.md)) |
| 5 Human | A | patient counts: `fig5_human.ipynb` |
| | B–J | [`fig5_human/fig5_human.ipynb`](fig5_human/fig5_human.ipynb) (code only, see below) |
| | K | [`fig5_human/fig5K_coupled_modules.ipynb`](fig5_human/fig5K_coupled_modules.ipynb) (model code `coupled_modules.py` and its results in `fig5_human/coupled_modules/`) |

### Supplementary figures

| Figure | Notebook |
|---|---|
| S2 AR(2) maps | [`supplementary/S2_ar2_triangles.ipynb`](supplementary/S2_ar2_triangles.ipynb) |
| S3 Setpoint | [`fig1_prey_capture/fig1E_S3_baseline_setpoint.ipynb`](fig1_prey_capture/fig1E_S3_baseline_setpoint.ipynb) |
| S4 Prey-capture learning | A, E–G: [`supplementary/S4_S6_S9_S12_mouse.ipynb`](supplementary/S4_S6_S9_S12_mouse.ipynb); B–D: `fig1_prey_capture/fig1_prey_capture.ipynb` (§7d, §10) |
| S5 Asymptote vs rate | A–B: `fig1_prey_capture/fig1_prey_capture.ipynb` (§7); C–D: `fig2_ladder/fig2_ladder_learning.ipynb` |
| S6 Baseline movement | [`supplementary/S4_S6_S9_S12_mouse.ipynb`](supplementary/S4_S6_S9_S12_mouse.ipynb) |
| S7 <i>d</i><sub>2</sub> parameters | [`supplementary/S7_d2_parameters.ipynb`](supplementary/S7_d2_parameters.ipynb) |
| S8 Branching ratios, avalanches | [`supplementary/S8_criticality_measures.ipynb`](supplementary/S8_criticality_measures.ipynb); the avalanche pools it reads were made by [`supplementary/S8_avalanches/pool_2hWake_dcc_vs_learning.ipynb`](supplementary/S8_avalanches/pool_2hWake_dcc_vs_learning.ipynb) (saved outputs; needs the spike data, available on request) |
| S9 Ladder composites | [`supplementary/S4_S6_S9_S12_mouse.ipynb`](supplementary/S4_S6_S9_S12_mouse.ipynb) |
| S10 Ladder extras | A–B: `fig2_ladder/fig2_ladder_learning.ipynb`; C–D: `fig2_ladder/fig2IJ_manifold.ipynb` |
| S11 Human robustness | [`supplementary/S11_human_d2_robustness.ipynb`](supplementary/S11_human_d2_robustness.ipynb) (code only) |
| S12 M1 vs V1 | [`supplementary/S4_S6_S9_S12_mouse.ipynb`](supplementary/S4_S6_S9_S12_mouse.ipynb) |
| S13 Autocorrelation measures | [`supplementary/S13_autocorrelation_measures.ipynb`](supplementary/S13_autocorrelation_measures.ipynb); partial correlations of the legend: [`supplementary/S13_partial_correlations.ipynb`](supplementary/S13_partial_correlations.ipynb) |

### Additional analysis

| Item | Notebook |
|---|---|
| <i>d</i><sub>2</sub> from subsets of 15 neurons | [`effect_of_subsampling_to_d2/subsampled_d2.ipynb`](effect_of_subsampling_to_d2/subsampled_d2.ipynb) |
| RNN: which baseline measure predicts learning | [`fig4_models/nonlinear_rnn/rnn_baseline_predictors.ipynb`](fig4_models/nonlinear_rnn/rnn_baseline_predictors.ipynb) |
| Human: mean vs median over windows, leave-one-patient-out (insula, frontal), statistics of Fig. 5 I–J, other numbers in the text | [`fig5_human/fig5_human_text_stats.ipynb`](fig5_human/fig5_human_text_stats.ipynb) (code only) |
| Human: choice of the hour and of one contact per region | [`fig5_human/contact_selection/hour_contact_selection.ipynb`](fig5_human/contact_selection/hour_contact_selection.ipynb) (code only); the analyses behind the choices (<i>d</i><sub>2</sub> along the rod, deep targets, age and FSIQ): [`fig5_human/contact_selection/hour_contact_selection_supplement.ipynb`](fig5_human/contact_selection/hour_contact_selection_supplement.ipynb) (code only) |

Each notebook's first cell maps its sections and output files to the panels of the paper.

## Human data

The human recordings and clinical data were collected under a waiver of consent and cannot be shared publicly; no
human table of any kind is in this repository. The human notebooks are shared as code, with their outputs removed
(their outputs show patient-level values). With access to the data (request to the corresponding authors; a data use
agreement with Washington University is required), set `HUMAN_DATA_DIR` (and, for the contact selection,
`SEEG_DATA_ROOT`) and run them. The full human <i>d</i><sub>2</sub> pipeline can be run on de-identified sample recordings in
[`../d2_demo/3_human_seeg/`](../d2_demo/3_human_seeg/human_d2.ipynb).

## Data (`data/`)

Derived tables only; the raw mouse and ferret recordings are available from the corresponding authors.

| Folder / file | Contents |
|---|---|
| `mouse/baseline_d2/` | per-mouse baseline <i>d</i><sub>2</sub> (300 s wake windows of M1; mean and every window's value) |
| `mouse/baseline_other_neural_metrics/` | the 20 comparison features and the autocorrelation measures, per mouse, same windows |
| `mouse/baseline_d2_variants/` | per-mouse <i>d</i><sub>2</sub> at every AR order × bin size, branching ratios, <i>d</i><sub>2</sub> from subsets of neurons |
| `mouse/baseline_windows.csv` | one row per 300 s window of every recording (12,743 windows, 18 mice): animal, region, period, time, wake fraction, movement, <i>d</i><sub>2</sub> (also at every AR order and bin size, shuffled and subsampled), autocorrelation measures, susceptibility, branching ratios and the 20 control features; columns described in [`mouse/baseline_windows_columns.md`](data/mouse/baseline_windows_columns.md) |
| `mouse/d2_parameter_selection_300s_cache.pkl` | per-window Gaussianity and BIC results for Fig. S7 A–C |
| `mouse/avalanches/` | avalanche measures per 2 h pool |
| `mouse/prey_capture/` | prey-capture learning metrics (made by `fig1_prey_capture/prey_capture_learning_metrics.ipynb`), in-trial movement; `trials/`: one table of trials per mouse and one table of strikes per mouse that hunted |
| `mouse/ladder/` | every ladder crossing (`crossings/`), the rung touches of the first 300 crossings (`touches/`), trot probabilities (`trot_probability/`), trot milestone tables, manifold areas |
| `mouse/consolidated_animal_performance.csv` | the learning outcomes of all mice in one table |
| `ferret/` | per animal × exposure block: <i>d</i><sub>2</sub>, shuffled <i>d</i><sub>2</sub>, plasticity, comparator features; animal-level selectivity; mean tuning curves |
| `robustness/` | mouse and ferret <i>d</i><sub>2</sub> vs learning/plasticity at every AR order |

`shared/ladder_crossings.py` loads the ladder crossings of one mouse from `mouse/ladder/` in the form the ladder
notebooks use (one record per crossing).
