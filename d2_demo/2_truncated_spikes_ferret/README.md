# Ferret: spike times from visual cortex under anesthesia

## What is in `data/ferret_V1_spikes.npz`

| Key | Content |
|---|---|
| `spike_times` | time of every spike, in seconds on the acquisition clock (the block starts at about 2,479,106 s) |
| `cell_ids` | the multiunit cluster that fired each spike (0–31; one cluster per probe channel, `n_cells` = 32) |
| `grating_intervals` | start and end time of each of the 240 gratings, in seconds on the same clock |

One 37-minute block of drifting gratings from one ferret kit, from the recordings of Ritter et al. (2017; see the
References in `../README.md`).

## The preparation

- **Animals.** Ferret kits around natural eye opening (31–34 days after birth). This age is chosen because neurons
  in visual cortex begin to prefer one direction of motion.
- **Anesthesia.** A terminal experiment. The kit is sedated with ketamine, then ventilated through a tracheostomy
  with 1.5–3% isoflurane in a 2:1 mix of nitrous oxide and oxygen. A neuromuscular blocker (gallamine) stops eye
  movements. The electrocardiogram is monitored to adjust the depth of anesthesia, and body temperature is held at
  37 °C.
- **Recording.** A 32-channel silicon probe (NeuroNexus A1x32-Poly2) is inserted through all layers of primary
  visual cortex (V1), 900–1100 µm deep, through a 4 × 4 mm craniotomy. Spikes are threshold at 5 standard deviations.
  Single neurons cannot be separated on these probes, so all spikes on a channel is pooled into 1 multiunit cluster.
- **Stimulus.** Full-field, high-contrast drifting sinusoidal gratings in 12 directions, 0.08 cycles per degree, on
  a monitor 45 cm away. Direction selectivity is measured before and after each of three 3-hour training blocks, in
  which the kit watches moving gratings (or, in control kits, a gray screen).

## Why the spikes come in bursts

In this block, the gratings last ~5 s each, with ~3.8 s of gray screen between them. The population fires at 94.5 Hz
during gratings and 4.7 Hz on the gray screen, so 96% of all spikes fall inside a grating. The spike trains are
5-second bursts separated by near silence, because:

1. **Anesthesia silences spontaneous activity.** Isoflurane and nitrous oxide suppress the ongoing firing of cortex,
   so with nothing on the screen V1 is nearly quiet.
2. **A drifting grating is a strong, synchronous drive.** A full-field, high-contrast grating excites most neurons
   in the column at the same moment.

## Why this matters for <i>d</i><sub>2</sub>

If the gray-screen gaps were included, the autocorrelation would mostly describe the stimulus switching on and off,
not the dynamics of the network. So <i>d</i><sub>2</sub> uses only periods of sustained activity (> 1 spike in every
bin for at least 3 s), and the autocorrelation is pooled across those pieces, never a gap (`ferret_d2.ipynb`,
section 3). Firing rates vary a lot between sessions/animals, so the bin is 5 times the mean inter-spike interval
of the pooled population.

The depth of anesthesia can drift over a multi-hour experiment. In the paper, blocks were kept only if the
population fired more than 13 spikes per second (not too deep) and, for kits shown gratings, if the ratio of
spontaneous to evoked firing was below 0.7 (not close to waking).
