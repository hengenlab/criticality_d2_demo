# Mouse: spike times from motor cortex

## What is in `data/mouse_M1_spikes.npz`

| Key | Content |
|---|---|
| `spike_times` | time of every spike, in seconds from the start of the recording |
| `neuron_ids` | the neuron unit that fired each spike (0–42, `n_neurons` = 43) |
| `duration_s` | 3600 |

One hour of spontaneous activity during wake in the home cage, from the motor-cortex array of one mouse, taken from
the baseline days before any task. The 43 neurons are well-isolated, regular-spiking (putative excitatory) single
units. Together they fire about 218 spikes per second, about 5 per neuron.

## The electrodes

- **Arrays.** Custom-built, 64-channel arrays of 16 tetrodes (4 hand-spun wires per tetrode; 16 tetrodes were soldered
  through a custom printed circuit board to a headstage (White Matter LLC); see Methods in the manuscript for details).

- **Implant.** Under isoflurane, a 1–1.5 mm craniotomy over the right primary motor cortex, caudal forelimb area
  (0.25 mm anterior, 1.25 mm lateral to bregma, 0.79 mm below the dura). Ground reference: a skull screw over the
  opposite hemisphere. The electronics sit in a 3D-printed case cemented to the skull; the whole implant weighs <3 g.
  The mice recover for at least 7 days before recording begins.

## The recording

The mice are freely behaving in their home cage, connected by a cable with a commutator (slip ring) so they can move
without restriction. Signals are amplified, digitized at 14 bits and sampled at 25 kHz (eCube, White Matter LLC), and
video is recorded alongside. Each mouse was recorded continuously for about two weeks: 24–48 h of baseline, then two
6-day learning tasks. Only the baseline enters <i>d</i><sub>2</sub>.

## From voltage to spike times

1. Band-pass filter the broadband signal at 500–7,500 Hz.
2. Detect spikes as crossings of a threshold 4.5–6 standard deviations below the mean (for each mouse, the threshold
   that yields the most single units).
3. Sort spikes with MountainSort5 through SpikeInterface, in consecutive 4-hour blocks.
4. Identify high-quality single unit clusters with a XGBoost model on waveform shape / consistency and inter-spike
   interval distribution. Trained scorers, blind to behavior, check every cluster. Only well-isolated single units are kept.
5. Classify single units as fast-spiking or regular-spiking units (RSU) from the spike waveform, and keep the RSUs.
6. Score sleep and wake in 4 s epochs from the local field potential spectrogram and from movement (DLC tracking).
  <i>d</i><sub>2</sub> uses 5-minute windows that are more than 90% wake.

## How the notebook uses the data

The spikes of all 43 RSUs are summed in 15 ms bins into one population count, and <i>d</i><sub>2</sub> is computed
in each 5-minute window: twelve values for the hour. `mouse_d2.ipynb` shows how the bin size and the AR order are
chosen from the data.
