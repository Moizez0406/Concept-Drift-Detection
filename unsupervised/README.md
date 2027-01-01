# Unsupervised distribution-change benchmark

This folder implements the individual unsupervised branch. It imports the
shared `make_stream_unsup` from the project root and leaves `river_impl.py` and
`main.py` untouched. The stream has two observed numeric features and no
labels. Detector functions accept only `X`; `t`, `mu` and `p` are used after
detection for onset scoring and plotting.

## Environment and commands (Windows PowerShell)

Run these commands from the project root. The virtual environment lives inside
this module; no global Python packages are changed.

```powershell
python -m venv unsupervised\.venv
.\unsupervised\.venv\Scripts\python.exe -m pip install -r unsupervised\requirements.txt
.\unsupervised\.venv\Scripts\python.exe -m unittest discover -s unsupervised\tests -v
.\unsupervised\.venv\Scripts\python.exe -m unsupervised.run_benchmark --seeds 0 --output unsupervised\outputs\smoke
.\unsupervised\.venv\Scripts\python.exe -m unsupervised.run_benchmark
```

The last command runs all configured modes and seeds, writing outputs to
`unsupervised/outputs/benchmark_adwin_median/`. `--seeds 0` is intended for a
quick smoke run; it is not enough to support scientific conclusions.

`config_adwin_fixed5.json` keeps the earlier ADWIN setting, a fixed threshold of
5.0, as a reference that uses knowledge of the generator. To run it:

```powershell
.\unsupervised\.venv\Scripts\python.exe -m unsupervised.run_benchmark --config unsupervised\config_adwin_fixed5.json --output unsupervised\outputs\benchmark
```

## Detector design

- **ADWIN:** one River detector per feature. Since a Gaussian value is
  unbounded, each detector receives the bounded indicator `X[:, j] > m_j`,
  where `m_j` is the median of the first 500 observations of feature `j`. It
  uses only `X`. Those 500 samples are buffered to fix the threshold and then
  replayed; they are the warm-up excluded from scoring. The median assumes the
  warm-up is stable. An alarm in either feature is a stream alarm.
- **Page-Hinkley:** one River detector per raw feature, monitoring a mean
  change. The initial configuration uses `min_instances=30`, `delta=0.005`,
  `threshold=200`, `alpha=0.9999`, and `mode="both"`. These are parameters to
  evaluate, not universally optimal settings.
- **KS:** SciPy two-sample test per feature, comparing a fixed 500-sample
  reference (the start of the stream) with disjoint 200-sample current windows
  at a step of 200. The per-feature look threshold uses Bonferroni alpha
  spending: `0.05 / (2 * j * (j + 1))` for look `j` starting at one. The sum
  across features and all looks is at most 0.05. The same reference is reused,
  so tests share reference-sample dependence; the Bonferroni union bound does
  not require independent tests. The reference is never reset.

For all methods, detections from the two feature monitors combine by OR. Alarm
timestamps within 250 samples are grouped as one event for scoring. This
cooldown affects event counting, not the underlying detectors.

### ADWIN threshold sensitivity

```powershell
.\unsupervised\.venv\Scripts\python.exe -m unsupervised.adwin_threshold_sensitivity
```

Repeats the benchmark protocol for ADWIN with fixed thresholds 1 to 9 and with
per-feature thresholds taken from the warm-up samples of `X` (median and 90th
percentile). Outputs go to `outputs/adwin_threshold_sensitivity/`. The median
rule was adopted after this sweep because it needs no generator knowledge and
does not presume a shift direction, not because it scores best. Choosing a rule
for its score on these seeds would be tuning on the evaluation data.

## Evaluation definitions

- Abrupt onset is `drift_at`.
- Gradual and incremental onset is the first sample with generator probability
  `p >= 0.1`. This is an operational convention, since those drifts have no
  single uniquely correct onset.
- The first 500 samples are warm-up/reference formation and excluded from false
  alarm counts. For abrupt drift, false alarms are event starts in
  `[500, drift_at)`. For gradual and incremental drift, the operational
  near-baseline region ends at the first `p >= 0.01`; alarms from there until
  the operational onset (`p >= 0.1`) are reported separately as transition
  alarms, not false alarms. Since the logistic schedule can start changing
  before either cutoff, these are explicit evaluation conventions rather than
  a claim of an exactly stationary distribution.
- A detection is the first event in `[onset, onset + 1000)`. Delay is its sample
  index minus onset; otherwise the run is a miss.
- The runner saves individual alarm timestamps, per-run results, means and
  sample standard deviations over available detection delays, and figures.
  Runtime is measured separately per detector.

The synthetic generator shifts both feature marginals, so independent feature
monitoring is justified here. It is not a general guarantee for multivariate
drift: changes in dependence or directions orthogonal to each marginal can be
missed. The benchmark measures changes in `P(X)` and does not establish a
change in predictive `P(y|X)`.

## Outputs

All paths below are inside `outputs/benchmark_adwin_median/`.

- `config_used.json`: parameters, versions and protocol.
- `run_results.csv`: one row per mode, seed and detector.
- `alarms.csv`: raw detector alarm indices.
- `summary.csv`: aggregated detection, delay, false-alarm,
  pre-onset transition, and runtime statistics.
- `stationary_results.csv` and
  `stationary_summary.csv`: 100-seed no-change negative-control alarm counts.
- `figures/`: one example plot per drift mode, with the
  generator center shown only as evaluation metadata.

No conclusions should be reported until the full outputs have been generated
and inspected. Limitations include synthetic 2-D Gaussian data, marginal
monitoring, parameter sensitivity, and lack of labels or real-world data.

`outputs/benchmark_adwin_median/` is the canonical full-run result set, and
`outputs/benchmark/` is the fixed-threshold reference. Results are generated
locally by the commands above and are not committed to the repository.
