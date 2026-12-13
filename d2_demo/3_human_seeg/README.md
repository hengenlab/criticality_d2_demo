# Human: stereo-EEG, used as a proxy for multi-unit activity

## What is in `data/`

`sample_01.npz` … `sample_10.npz`, one per patient. Each holds:

| Key | Content |
|---|---|
| `voltage` | 360 s of raw signal from one contact, in volts (360,000 samples, float32) |
| `fs` | sampling rate, 1000 Hz |

Each sample is a clean 6-minute stretch from the patient's frontal-cortex criterion contact (the contact chosen by
the fixed rule of the paper). The samples carry no dates, clock times, original file names or patient identifiers,
and they are numbered in random order. The full recordings and the clinical data are not public.

`sample_many_frontal_contacts.npz` shows how that contact is chosen, for one patient:

| Key | Content |
|---|---|
| `contact` | the 21 contacts of the patient's frontal-cortex recording rated quality 1–2: rod letter (relabelled) and position on the rod (1 = tip) |
| `depth` | whether the anatomy places each contact in deep (`D`) or superficial (`S`) frontal cortex |
| `quality` | the visual quality rating, 1 (high) or 2 (acceptable); contacts rated 3 (low) or 4 (unusable) are not listed |
| `voltage`, `voltage_contact` | the analysed hour (3600 s, float32, volts) of the 4 contacts that are candidates for the choice, and their names |
| `fs` | sampling rate, 1000 Hz |

`contact_selection.ipynb` runs the rule on this file.

## The recording

The patients were undergoing stereo-EEG monitoring for epilepsy. Stereo-EEG uses depth electrodes: thin shafts
inserted through the skull, each with many contacts along its length. Signals were recorded on a clinical Nihon Kohden
system with an AC-coupled amplifier at 1000 Hz (500 Hz in a few patients). Every contact was recorded against one
reference electrode that lies inside the skull but outside the brain, and the signals were not re-referenced.

## What we measure: multi-unit activity, not the LFP

A contact records the field potential around it. Below about 100 Hz, the field potential (the local field potential,
LFP) mostly reflects synaptic currents summed over a large volume of tissue, together with far-field signals from
distant sources and from the reference. Its timing is shaped by oscillations (alpha, beta), by its 1/f spectrum and by
the amplifier's filters.

Power at high frequencies (70–250 Hz, "high gamma") instead tracks the spiking of neurons close to the contact
(Manning et al., 2009; Ray & Maunsell, 2011). We therefore compute <i>d</i><sub>2</sub> on the amplitude envelope of
this band, as a stand-in for the population spike count used for mice and ferrets:

1. resample to 500 Hz and notch out line noise;
2. cut 180 s windows, high-pass each at 0.1 Hz, and reject windows with artifacts;
3. band-pass at 70–250 Hz and take the amplitude envelope (Hilbert transform);
4. smooth the envelope with a Gaussian kernel (σ = 75 ms) and z-score it;
5. fit an AR(10) model and compute <i>d</i><sub>2</sub>.

`human_d2.ipynb` runs each step on these samples.

## Which contact

Each brain region is crossed by several rods, so a patient has many contacts per region. The paper uses one, chosen
by a fixed rule that never looks at <i>d</i><sub>2</sub> or IQ. The anatomy first gives one candidate per rod, at the
same position on every rod (the deepest contact in superficial cortex), because <i>d</i><sub>2</sub> changes along a
rod. Each candidate is then scored on its hour of signal: how much of its power is below 2 Hz (drift, movement), how
bursty its amplitude is (intermittent artifacts), and how many of its twenty 180 s windows pass the artifact check.
The lowest combined score wins. `contact_selection.ipynb` runs the rule on one patient's frontal cortex.

## <i>d</i><sub>2</sub> of the LFP and <i>d</i><sub>2</sub> of spikes are different quantities

The formula is the same, but it measures different things. <i>d</i><sub>2</sub> of the raw LFP describes the
autocorrelation of the field (its oscillations and the shape of its spectrum). <i>d</i><sub>2</sub> of the high-gamma
envelope describes how the firing of the local population fluctuates, which is what spike <i>d</i><sub>2</sub>
measures in mice and ferrets.

On the 20 windows of these samples (500 Hz, AR order 10), the two rank the windows in unrelated orders (Spearman ρ = 0.05).
So <i>d</i><sub>2</sub> computed on the LFP cannot stand in for spike <i>d</i><sub>2</sub>.

The absolute values of envelope <i>d</i><sub>2</sub> (about 10<sup>−4</sup>) are also not comparable with spike
<i>d</i><sub>2</sub> in mice and ferrets (about 0.1). The AR lags here are 2 ms apart, not 15 ms, and the smoothed
envelope changes little over 2 ms. In the paper, human <i>d</i><sub>2</sub> is only compared between patients and
between regions.

## References

Manning JR, Jacobs J, Fried I, Kahana MJ. Broadband shifts in local field potential power spectra are correlated with
single-neuron spiking in humans. *J. Neurosci.* 29(43), 13613–13620 (2009).

Ray S, Maunsell JHR. Different origins of gamma rhythm and high-gamma activity in macaque visual cortex.
*PLoS Biol.* 9(4), e1000610 (2011).
