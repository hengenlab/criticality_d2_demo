# `baseline_windows.csv`: one row per 300 s window

Every 300 s window of every mouse recording (baseline and task periods, M1 and V1; 18 mice), with each per-window
measure used in the paper. The analysis notebooks filter it themselves; the baseline analyses use `status` containing
`baseline`, `brain_region == 'M1'`, `Wake_prop > 0.9`, `is_fully_on`, a valid d₂ (0.02 < d₂ < 5) and `Mean_LVR > 0`.
The per-mouse tables in `baseline_d2/` and `baseline_d2_variants/` (d₂ and branching ratios) list exactly these values
for each mouse's baseline wake windows. The tables in `baseline_other_neural_metrics/` (control features, autocorrelation
measures) were computed from an earlier version of the window table: for some mice they include a few windows more or
fewer, so recomputing a control feature from this file can differ slightly from the value the paper uses.

| Column | Meaning |
|---|---|
| `window_id` | window number (the same number is used wherever a window is matched, e.g. Fig. S7 A–C) |
| `animal`, `brain_region`, `status` | mouse, recorded region (M1 or V1), recording period (`baseline`, task periods) |
| `d2_begin_time`, `d2_start_infile` | start of the window: clock time, and seconds from the start of its recording file |
| `is_fully_on`, `is_light`, `is_active_wake` | recording complete for the whole window; lights on; active (vs quiet) wake |
| `Wake_prop` | fraction of the window scored as wake |
| `DLC_movement_sum` | movement in the window (DeepLabCut, pixels per 300 s; −1 = no tracking) |
| `neuron_count` | regular-spiking units in the window (stale in about 100 windows, where the d₂ unit set differs) |
| `d2_order10_binz15` | d₂ of the paper: AR order 10, 15 ms bins |
| `shuffled_d2_order10_binz15` | d₂ after shuffling spike times (white-noise reference; depends on the window's spike count, so use as a reference value only) |
| `sub15_…`, `sub20_…` | d₂ from 15 or 20 randomly drawn units (mean of 100 draws; `effect_of_subsampling_to_d2/`) |
| `tet15_…`, `tet20_…` | the same with whole tetrodes removed until 15 or 20 units remain |
| `d2_order{p}_binz{b}` | d₂ at AR order p and bin size b ms (Fig. S7) |
| `acf_integral_ms`, `acf_fit_tau` | area of the population autocorrelation to its first zero, and its exponential time constant (Fig. S13) |
| `ar_dominate_tau_order10_binz15` | timescale of the dominant root of the AR(10) model used for d₂ (Fig. S13) |
| `susceptibility_15ms`, `…_normalized` | N · Var of the fraction of active units per 15 ms bin, raw and normalized (Fig. S13) |
| `beggs_sigma_binz{4,15,IEI}`, `beggs_iei_ms` | branching ratio σ (Beggs) at 4 ms, 15 ms and inter-event-interval bins; the IEI bin (Fig. S8) |
| `mre_m_expoff_…`, `mre_wp_valid_…` | multistep-regression branching ratio m and whether the window passes its validity tests (Fig. S8) |
| `Mean_RSU_FR`, `Mean_CV`, `Mean_CV2`, `Mean_LV`, `Mean_LVR` (and `_120s`), `Mean_*_ISI`, `Mean_fano_*`, `lz_complexity_15ms`, `*_power`, `*_power_norm`, `Mean_gamma_alpha`, `Mean_gamma_beta` | the baseline control features of the specificity panels (Figs. 1J, 2E, 2H): firing rate, spike-train irregularity, ISI statistics, Fano factor, Lempel–Ziv complexity, LFP band power (δ, θ, α; raw and normalized) and γ/α, γ/β power ratios; means over units |
