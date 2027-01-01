"""Measure how sensitive the ADWIN results are to its binarization threshold.

ADWIN receives the indicator ``X[:, j] > threshold``. This sweep repeats the
benchmark protocol for fixed thresholds, including 5.0 (the midpoint of the
generator centers), and for thresholds estimated from the warm-up samples of
``X`` only, such as the median used by the main benchmark.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import river

from unsupervised.detectors import DetectorConfig, run_adwin
from unsupervised.evaluation import (
    evaluate_alarms,
    group_alarm_events,
    metrics_as_dict,
    operational_onset,
)
from unsupervised.run_benchmark import DEFAULT_CONFIG, MODULE_ROOT, detector_config, write_csv
from unsupervised.stream import load_unsupervised_generator


FIXED_THRESHOLDS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
# Rule name -> quantile of the warm-up samples, estimated separately per feature.
CALIBRATED_RULES = {"warmup_median": 0.5, "warmup_q90": 0.9}
DRIFT_TYPES = ("abrupt", "gradual", "incremental")
DEFAULT_OUTPUT = MODULE_ROOT / "outputs" / "adwin_threshold_sensitivity"


def rule_names() -> list[str]:
    return [f"fixed_{value:g}" for value in FIXED_THRESHOLDS] + list(CALIBRATED_RULES)


def resolve_thresholds(X: np.ndarray, rule: str, warmup: int) -> np.ndarray:
    """Return one threshold per feature; calibrated rules read only ``X[:warmup]``."""
    if rule in CALIBRATED_RULES:
        return np.quantile(X[:warmup], CALIBRATED_RULES[rule], axis=0)
    return np.full(X.shape[1], float(rule.removeprefix("fixed_")))


def run_adwin_with_thresholds(
    X: np.ndarray, thresholds: np.ndarray, config: DetectorConfig
) -> list[int]:
    """Reuse the benchmark ADWIN: ``x > threshold`` equals ``x - threshold > 0``."""
    fixed_at_zero = replace(config, adwin_binary_threshold=0.0, adwin_calibration_samples=None)
    return run_adwin(X - thresholds, fixed_at_zero)


def run(config_path: Path, output_dir: Path, seeds_override: list[int] | None = None) -> None:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = detector_config(raw)
    make_stream_unsup = load_unsupervised_generator()
    seeds = seeds_override if seeds_override is not None else raw["seeds"]
    stationary_seeds = (
        seeds_override
        if seeds_override is not None
        else list(range(raw["stationary_seed_start"],
                        raw["stationary_seed_start"] + raw["stationary_seed_count"]))
    )
    stream_args = {key: raw[key] for key in ("n", "width", "scale")}

    results: list[dict] = []
    for drift_type in DRIFT_TYPES:
        for seed in seeds:
            X, _, _, p = make_stream_unsup(
                drift_type, drift_at=raw["drift_at"], seed=seed, **stream_args
            )
            onset = operational_onset(
                drift_type, raw["drift_at"], p, raw["gradual_onset_probability"]
            )
            stable_end = (
                raw["drift_at"]
                if drift_type == "abrupt"
                else operational_onset(
                    drift_type, raw["drift_at"], p, raw["stable_probability_threshold"]
                )
            )
            for rule in rule_names():
                thresholds = resolve_thresholds(X, rule, raw["warmup_samples"])
                alarms = run_adwin_with_thresholds(X, thresholds, cfg)
                metrics = evaluate_alarms(
                    alarms,
                    onset,
                    raw["warmup_samples"],
                    raw["alarm_cooldown"],
                    raw["detection_horizon"],
                    stable_end,
                )
                results.append({
                    "rule": rule,
                    "drift_type": drift_type,
                    "seed": seed,
                    "threshold_feature_1": float(thresholds[0]),
                    "threshold_feature_2": float(thresholds[1]),
                    **metrics_as_dict(metrics),
                })

    stationary: list[dict] = []
    for seed in stationary_seeds:
        X, _, _, _ = make_stream_unsup("abrupt", drift_at=raw["n"], seed=seed, **stream_args)
        for rule in rule_names():
            thresholds = resolve_thresholds(X, rule, raw["warmup_samples"])
            events = [
                event
                for event in group_alarm_events(
                    run_adwin_with_thresholds(X, thresholds, cfg), raw["alarm_cooldown"]
                )
                if event >= raw["warmup_samples"]
            ]
            stationary.append({"rule": rule, "seed": seed, "alarm_events_after_warmup": len(events)})

    summary = summarize(results)
    stationary_summary = summarize_stationary(stationary)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "run_results.csv", results)
    write_csv(output_dir / "summary.csv", summary)
    write_csv(output_dir / "stationary_results.csv", stationary)
    write_csv(output_dir / "stationary_summary.csv", stationary_summary)
    record = {
        **raw,
        "seeds": list(seeds),
        "stationary_seeds": list(stationary_seeds),
        "fixed_thresholds": list(FIXED_THRESHOLDS),
        "calibrated_rules_warmup_quantile": CALIBRATED_RULES,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "numpy": np.__version__,
        "river": river.__version__,
    }
    (output_dir / "config_used.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    plot_sensitivity(summary, stationary_summary, output_dir / "sensitivity.png")


def summarize(results: list[dict]) -> list[dict]:
    rows = []
    for rule in rule_names():
        for drift_type in DRIFT_TYPES:
            group = [r for r in results if r["rule"] == rule and r["drift_type"] == drift_type]
            delays = [r["detection_delay"] for r in group if r["detection_delay"] is not None]
            rows.append({
                "rule": rule,
                "drift_type": drift_type,
                "runs": len(group),
                "detected": len(delays),
                "delay_mean_samples": statistics.mean(delays) if delays else "",
                "delay_sd_samples": statistics.stdev(delays) if len(delays) > 1 else "",
                "false_alarms_mean": statistics.mean(r["false_alarm_events"] for r in group),
                "pre_onset_transition_alarms_mean": statistics.mean(
                    r["pre_onset_transition_alarm_events"] for r in group
                ),
                "total_alarm_events_mean": statistics.mean(r["total_alarm_events"] for r in group),
            })
    return rows


def summarize_stationary(stationary: list[dict]) -> list[dict]:
    rows = []
    for rule in rule_names():
        counts = [r["alarm_events_after_warmup"] for r in stationary if r["rule"] == rule]
        rows.append({
            "rule": rule,
            "runs": len(counts),
            "runs_with_alarm": sum(count > 0 for count in counts),
            "run_alarm_rate": sum(count > 0 for count in counts) / len(counts),
            "alarm_events_mean": statistics.mean(counts),
        })
    return rows


def plot_sensitivity(summary: list[dict], stationary: list[dict], path: Path) -> None:
    """Three stacked panels: delay, detected runs, and stationary alarm rate."""
    positions = {f"fixed_{value:g}": value for value in FIXED_THRESHOLDS}
    positions.update({rule: 10.6 + 1.2 * i for i, rule in enumerate(CALIBRATED_RULES)})
    styles = {"abrupt": ("#257de0", "o", -0.12), "gradual": ("#f47230", "s", 0.0),
              "incremental": ("#00b894", "^", 0.12)}
    n_fixed = len(FIXED_THRESHOLDS)

    fig, (delay_ax, found_ax, false_ax) = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for drift_type, (color, marker, offset) in styles.items():
        rows = [r for r in summary if r["drift_type"] == drift_type]
        x = [positions[r["rule"]] + offset for r in rows]
        for axis, values in (
            (delay_ax, [r["delay_mean_samples"] if r["detected"] else np.nan for r in rows]),
            (found_ax, [r["detected"] for r in rows]),
        ):
            axis.plot(x[:n_fixed], values[:n_fixed], color=color, marker=marker,
                      linewidth=2, markersize=7, label=drift_type)
            axis.plot(x[n_fixed:], values[n_fixed:], color=color, marker=marker,
                      linestyle="none", markersize=7)

    rates = [100 * r["run_alarm_rate"] for r in stationary]
    x = [positions[r["rule"]] for r in stationary]
    false_ax.bar(x, rates, width=0.5, color="#666666")
    for xi, rate in zip(x, rates):
        false_ax.annotate(f"{rate:g}%", (xi, rate), textcoords="offset points",
                          xytext=(0, 3), ha="center", fontsize=8, color="#191919")

    runs = summary[0]["runs"]
    delay_ax.set_ylabel("Mean delay (samples)\ndetected runs only")
    found_ax.set_ylabel(f"Detected runs (of {runs})")
    found_ax.set_ylim(-0.5, runs + 0.8)
    false_ax.set_ylabel("Stationary streams\nwith an alarm (%)")
    false_ax.set_ylim(0, max(5.0, max(rates) * 1.3))
    false_ax.set_xlabel("ADWIN binarization threshold (fixed value, or warm-up quantile)")
    false_ax.set_xticks(
        list(positions.values()),
        [f"{v:g}" for v in FIXED_THRESHOLDS] + ["median\n(warm-up)", "q90\n(warm-up)"],
    )
    for axis in (delay_ax, found_ax, false_ax):
        axis.axvline(5.0, color="#999999", linewidth=1, linestyle="--", zorder=0)
        axis.axvline(9.8, color="#cccccc", linewidth=1, zorder=0)
        axis.grid(axis="y", color="#e8e8e8", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    delay_ax.set_title("ADWIN threshold sensitivity (dashed line: generator midpoint 5.0)")
    delay_ax.legend(title="Drift type", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", type=int, nargs="+", help="Override all seeds for a quick run")
    args = parser.parse_args()
    run(args.config, args.output, args.seeds)
    print(f"Saved ADWIN threshold sensitivity results under {args.output}.")


if __name__ == "__main__":
    main()
