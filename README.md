# ADECO-CRN

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25790872.svg)](https://doi.org/10.5281/zenodo.25790872)

Code, results and figures for **ADECO-CRN: An Adaptive Deep-Learning Framework for Energy-Efficient and
Byzantine-Resilient Cooperative Spectrum Sensing in Cognitive Radio Networks**.

ADECO-CRN combines:

- a compact 1-D CNN detector on raw I/Q samples (29,857 parameters), trained with random gains for robustness
  to noise-power uncertainty;
- an LSTM predictor of primary-user (PU) activity;
- group-based sensing schedules whose configuration (alpha, beta) is chosen by a double DQN;
- a sensing assignment solved by a hybrid AVOA–PSO optimiser (HAP);
- trust-weighted Chair–Varshney fusion, whose trust combines report agreement with a report-rate
  consistency factor.

Every table and figure of the paper can be reproduced from this repository.

## Requirements

Python 3.10 or later:

```
pip install -r requirements.txt
```

A CUDA GPU is recommended for detector training (steps 02, 02b and 03). Everything else runs on the CPU and
uses all cores.

## Data

**RadioML 2016.10a** (DeepSig, CC BY-NC-SA 4.0) contains:

- 11 modulations;
- SNRs from −20 to 18 dB in 2 dB steps;
- 1000 vectors of 128 complex samples per (modulation, SNR).

Download it from <https://www.deepsig.ai/datasets> and place `RML2016.10a.tar.bz2` in `data/raw/`. The data set
is not redistributed here.

The archive holds a pickle. `adeco/data/radioml.py` reads it with a restricted unpickler that accepts only numpy
array classes.

### Noise-only class

White Gaussian noise is **not** a valid noise-only (H0) class for RadioML 2016.10a, for two reasons:

- every vector is L1-normalised;
- the noise of the data set is not white Gaussian: it has heavier tails, I/Q power imbalance and repeated
  samples.

A classifier that uses only scale, amplitude and repeat statistics separates white-Gaussian H0 from H1 with an
AUC of 1.000 at −20 dB.

Step 00 therefore builds H0 from donor surrogates. Each one is a −20 dB vector of the same split:

1. the non-repeated samples are permuted;
2. the repeat pattern is restored.

Both classes then receive the energy of a complex Gaussian vector of the right power, P·Gamma(L, 1).

Results with this H0:

- The energy detector matches its theoretical curve: 0.439 vs. 0.428 at −10 dB and 0.895 vs. 0.895 at −6 dB.
- The leak check falls to the level of the energy statistic alone: 0.537/0.545/0.631 vs. 0.523/0.550/0.629 at
  −20/−18/−14 dB.
- The values are stored in `data/processed/RML2016.10a_info.json`.
- `tests/test_donor_h0.py` and `tests/test_l1_matched.py` check the construction.

### Synthetic data set

`adeco/data/synthetic.py` generates a synthetic data set (`synth_rayleigh`) in the same format:

- 10 modulations;
- flat Rayleigh fading;
- carrier-frequency offset;
- white Gaussian noise.

It is used for the replication in the supplementary material, and it allows the whole pipeline to run without
downloading anything.

## Running

```
python -I run_all.py --dataset RML2016.10a --raw data/raw/RML2016.10a.tar.bz2
python -I run_all.py --dataset synth_rayleigh          # no download needed
python -I run_all.py --dataset synth_rayleigh --quick  # fast smoke test
```

| Step | Script | Content | Outputs |
|---|---|---|---|
| 00 | `00_prepare_data.py` | data set, H0/H1 construction, leak check | `data/processed/<ds>.npz`, `<ds>_info.json` |
| 01 | `01_benchmark_optimizers.py` | HAP, HAP-A, AVOA, PSO, GWO on plain and shifted F1–F13 | `results/optimizers/` |
| 02 | `02_train_detectors.py` | CNN, LSTM variants, energy detector; feature selection | `results/detectors/<ds>/` |
| 02b | `02b_robustness.py` | noise-power uncertainty, gain-augmented detectors, CAV | `results/detectors/<ds>/robustness*` |
| 05 | `05_train_predictor_drl.py` | LSTM PU predictor, DQN controller (5 seeds) | `results/models/<ds>/` |
| 03 | `03_transfer_learning.py` | SNR and modulation transfer | `results/transfer/<ds>/` |
| 04 | `04_fusion_byzantine.py` | fusion rules under five Byzantine attacks | `results/fusion/<ds>_CNN/` |
| 06 | `06_network_experiments.py` | load, number of SUs, PU activity, channel, harvesting | `results/network/<ds>/` |
| 07 | `07_ablation_sensitivity.py` | ablation, (alpha, beta) sensitivity, trade-off, network-level attacks, same detector | `results/ablation/<ds>/` |
| 12 | `12_overhead.py` | computation time per component vs. its time budget (run on an idle machine) | `results/overhead/<ds>/` |
| 08 | `08_make_report.py` | all tables in one report | `results/REPORT_<ds>.md` |
| 10 | `10_paper_figures.py` | additional result figures | `results/figures/<ds>/` |
| 11 | `11_architecture_diagrams.py` | system model, architecture, flowchart, HAP diagram | `results/figures/diagrams/` |
| 13 | `13_replot.py` | redraws every result figure from the saved files, with no re-simulation | same folders |

Useful options:

- `--steps 06,07` runs selected steps only.
- `--reuse` keeps trained networks when they exist.
- `python -I experiments/13_replot.py --dataset RML2016.10a` redraws all figures from the results in this
  repository.

## Simulation model and protocol

The network experiments use a slot-level Python simulator (`adeco/sim/simulator.py`). All parameters are in
`SimConfig`.

**Network**
- 20 SUs (5–50) in 1 km × 1 km, with random-waypoint mobility.
- 10 channels in three bands: 700 MHz/10 MHz, 2.4 GHz/20 MHz and 3.5 GHz/40 MHz.
- Channel: log-distance path loss (exponent 3.5), 6 dB shadowing and Rayleigh block fading.
- PU activity: four patterns (markov, bursty, fast, periodic) at three activity levels.

**Traffic and energy**
- Poisson traffic of 512-byte packets.
- A per-component SU energy model: sensing, processing, transmission, control, idle and sleep.
- A non-linear RF harvester.

**Medium access**
- Without a fusion centre, the distributed baselines (non-cooperative sensing and Q-learning) contend with
  CSMA/CA (contention window 32, 20 µs backoff slots).
- In the cooperative schemes, the fusion centre allocates the channels.

**Detection**
- Each scheme draws its local decisions from the measured Pd(SNR) curve of its detector.

**Protocol**
- 30 independent runs of 100 s per point.
- All schemes share the topology, PU activity and traffic of a run.
- Results are reported as mean ± 95 % t-interval and compared with paired Wilcoxon signed-rank tests
  (Holm-corrected where one policy is compared with several).

To avoid importing torch in every worker, the simulation workers run the LSTM predictor, the Q-network and the
DNN fusion rule in numpy (`adeco/sim/online.py`). `tests/test_online.py` checks that they match torch within
1e-7.

## Main results (RadioML 2016.10a, 500 packet requests/s)

| Scheme | Net power per SU (mW) | Throughput (kbit/s) | PU interference |
|---|---|---|---|
| ADECO-CRN | 41.8 | 2047.7 | 0.022 |
| Cooperative CV (same CNN, greedy assignment, Chair–Varshney) | 56.4 | 2047.7 | 0.014 |
| ECOM | 59.0 | 2000.0 | 0.331 |
| Q-learning | 50.5 | 2000.8 | 0.186 |
| Non-cooperative | 67.7 | 1834.2 | 0.484 |

The full tables are in `results/REPORT_RML2016.10a.md`, and the replication on synthetic data is in
`results/REPORT_synth_rayleigh.md`.

## Output layout

```
results/
  optimizers/        raw.csv summary.csv wilcoxon*.csv ranks.csv curves.npz convergence and box plots
  detectors/<ds>/    metrics_per_snr*.csv cost.csv robustness*.csv scores_*.npz models/ figures
  models/<ds>/       PU predictor and DQN weights (.pt/.npz), training logs, evaluation CSVs
  transfer/<ds>/     raw.csv summary.csv transfer_pd.png
  fusion/<ds>_CNN/   raw.csv summary.csv byzantine_accuracy.png
  network/<ds>/      <sweep>_raw.csv _summary.csv _tests.csv figures
  ablation/<ds>/     ablation_* sensitivity_* tradeoff_* byzantine_* same_det_* figures
  overhead/<ds>/     overhead_raw.csv overhead_summary.csv overhead.png
  figures/           diagrams/ and additional result figures per data set
  REPORT_<ds>.md     all tables
```

### Figures

Every figure is saved as a PNG (300 dpi) and as a vector PDF at its print size:

- full width: 7.0 in;
- single column: 3.4 in.

Methods differ in line style and marker as well as colour, so the figures remain readable in grayscale.

## Licence and citation

The code is released under the MIT licence (`LICENSE`). RadioML 2016.10a is © DeepSig Inc. and licensed under
CC BY-NC-SA 4.0; it is not included here.

The code and the results are archived on Zenodo:

- version used in the paper (v1.0.0): [10.5281/zenodo.25790872](https://doi.org/10.5281/zenodo.25790872);
- all versions: [10.5281/zenodo.25790871](https://doi.org/10.5281/zenodo.25790871).

To cite the code:

> Ahmed, M. M., Gomaa, I. A., Abd Elminaam, D. S., Alifan, B., & Abdelnapi, N. M. M. (2026). *ADECO-CRN: code,
> results and figures* (Version v1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25790872

The citation of the paper will be added after publication.
