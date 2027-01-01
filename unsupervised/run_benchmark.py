"""Run the reproducible multi-seed unsupervised detector benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import river
import scipy
from PIL import __version__ as pillow_version

from unsupervised.detectors import DetectorConfig, run_adwin, run_ks, run_page_hinkley
from unsupervised.evaluation import evaluate_alarms, group_alarm_events, metrics_as_dict, operational_onset
from unsupervised.stream import load_unsupervised_generator


MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = MODULE_ROOT / "config.json"


def detector_config(raw: dict) -> DetectorConfig:
    adwin = raw["adwin"]
    rule = adwin.get("threshold_rule", "fixed")
    if rule == "warmup_median":
        threshold_args = {"adwin_calibration_samples": adwin["calibration_samples"]}
    elif rule == "fixed":
        threshold_args = {"adwin_binary_threshold": adwin["binary_threshold"]}
    else:
        raise ValueError(f"Unknown ADWIN threshold_rule: {rule}")
    return DetectorConfig(
        adwin_delta=adwin["delta"],
        **threshold_args,
        ph_min_instances=raw["page_hinkley"]["min_instances"],
        ph_delta=raw["page_hinkley"]["delta"],
        ph_threshold=raw["page_hinkley"]["threshold"],
        ph_alpha=raw["page_hinkley"]["alpha"],
        ph_mode=raw["page_hinkley"]["mode"],
        ks_reference_window=raw["ks"]["reference_window"],
        ks_current_window=raw["ks"]["current_window"],
        ks_step=raw["ks"]["step"],
        ks_family_alpha=raw["ks"]["family_alpha"],
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_run(
    X: np.ndarray,
    mu: np.ndarray,
    p: np.ndarray,
    drift_type: str,
    onset: int,
    alarms: dict[str, list[int]],
    path: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    t = np.arange(len(X))
    alarm_colors = {"ADWIN": "#7B2CBF", "Page-Hinkley": "#F08C00", "KS": "#168B5B"}
    if drift_type == "gradual":
        old_center, new_center = float(np.min(mu)), float(np.max(mu))
        center_for_plot = (1.0 - p) * old_center + p * new_center
        center_label = "expected mixture center (evaluation only)"
    else:
        center_for_plot = mu
        center_label = "generator center (evaluation only)"
    for feature, color in enumerate(("#2878B5", "#D9534F")):
        axes[feature].plot(t, X[:, feature], color=color, linewidth=0.55, alpha=0.7)
        axes[feature].plot(t, center_for_plot, color="#333333", linewidth=1.2, alpha=0.85, label=center_label)
        axes[feature].axvline(onset, color="#222222", linestyle="--", label="operational onset")
        axes[feature].set_ylabel(f"Feature {feature + 1}")
        for name, indices in alarms.items():
            events = group_alarm_events(indices, cooldown=250)
            if events:
                axes[feature].scatter(
                    events,
                    X[np.asarray(events, dtype=int), feature],
                    label=name,
                    s=24,
                    color=alarm_colors[name],
                    zorder=4,
                )
    axes[1].set_xlabel("Sample index")
    axes[0].set_title(title)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(config_path: Path, output_dir: Path, seeds_override: list[int] | None = None) -> tuple[list[dict], list[dict]]:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    seeds = seeds_override if seeds_override is not None else raw["seeds"]
    cfg = detector_config(raw)
    make_stream_unsup = load_unsupervised_generator()
    results: list[dict] = []
    alarm_rows: list[dict] = []
    stationary_rows: list[dict] = []
    config_record = {
        **raw,
        "seeds": seeds,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "river": river.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "pillow": pillow_version,
        "protocol": {
            "alarm_aggregation": "OR across features; alarms within cooldown are one event",
            "false_alarm_interval": (
                "abrupt: [warmup_samples, drift_at); gradual/incremental: "
                "[warmup_samples, first p >= stable_probability_threshold); "
                "alarms before operational onset are recorded separately as transition alarms"
            ),
            "matching": "first alarm in [operational_onset, operational_onset + detection_horizon)",
            "smooth_drift_onset": f"first p >= {raw['gradual_onset_probability']}",
            "smooth_drift_stable_region": f"p < {raw['stable_probability_threshold']}; earlier transition alarms are reported separately",
            "ks_reference": "fixed initial reference; disjoint current windows; Bonferroni alpha spending across looks and two features",
            "detector_inputs": "X only",
            "stationary_negative_control": "abrupt stream with drift_at = n; the switch lies beyond the generated stream",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config_used.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")

    for drift_type in ("abrupt", "gradual", "incremental"):
        for seed in seeds:
            X, t, mu, p = make_stream_unsup(
                drift_type,
                n=raw["n"],
                drift_at=raw["drift_at"],
                width=raw["width"],
                scale=raw["scale"],
                seed=seed,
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
            detections: dict[str, list[int]] = {}
            runtimes: dict[str, float] = {}
            for name, detector in (
                ("ADWIN", run_adwin),
                ("Page-Hinkley", run_page_hinkley),
                ("KS", run_ks),
            ):
                start = time.perf_counter()
                detections[name] = detector(X, cfg)
                runtimes[name] = time.perf_counter() - start
            for name, alarms in detections.items():
                metrics = evaluate_alarms(
                    alarms,
                    onset,
                    raw["warmup_samples"],
                    raw["alarm_cooldown"],
                    raw["detection_horizon"],
                    stable_end,
                )
                results.append({
                    "drift_type": drift_type,
                    "seed": seed,
                    "detector": name,
                    **metrics_as_dict(metrics),
                    "runtime_seconds": runtimes[name],
                })
                for index in alarms:
                    alarm_rows.append({"drift_type": drift_type, "seed": seed, "detector": name, "alarm_index": index})
            if seed == seeds[0]:
                plot_run(
                    X,
                    mu,
                    p,
                    drift_type,
                    onset,
                    detections,
                    output_dir / "figures" / f"{drift_type}_seed_{seed}.png",
                    f"{drift_type.title()} drift, seed {seed}",
                )

    # Stationary negative control: place an abrupt change beyond the stream end.
    # Keep smoke runs quick by applying an explicit seed override to both
    # drifting streams and the stationary negative control.
    stationary_seeds = (
        seeds_override
        if seeds_override is not None
        else range(
            raw.get("stationary_seed_start", 0),
            raw.get("stationary_seed_start", 0) + raw.get("stationary_seed_count", len(seeds)),
        )
    )
    for seed in stationary_seeds:
        X_stationary, _, _, _ = make_stream_unsup(
            "abrupt",
            n=raw["n"],
            drift_at=raw["n"],
            width=raw["width"],
            scale=raw["scale"],
            seed=seed,
        )
        for name, detector in (
            ("ADWIN", run_adwin),
            ("Page-Hinkley", run_page_hinkley),
            ("KS", run_ks),
        ):
            start = time.perf_counter()
            alarms = detector(X_stationary, cfg)
            runtime = time.perf_counter() - start
            events = [
                event for event in group_alarm_events(alarms, raw["alarm_cooldown"])
                if raw["warmup_samples"] <= event < raw["n"]
            ]
            stationary_rows.append({
                "seed": seed,
                "detector": name,
                "alarm_events_after_warmup": len(events),
                "any_alarm": bool(events),
                "event_indices": ";".join(map(str, events)),
                "runtime_seconds": runtime,
            })

    write_csv(output_dir / "run_results.csv", results)
    write_csv(output_dir / "alarms.csv", alarm_rows)
    write_csv(output_dir / "stationary_results.csv", stationary_rows)
    summaries = []
    for drift_type in ("abrupt", "gradual", "incremental"):
        for detector in ("ADWIN", "Page-Hinkley", "KS"):
            group = [r for r in results if r["drift_type"] == drift_type and r["detector"] == detector]
            delays = [r["detection_delay"] for r in group if r["detection_delay"] is not None]
            summaries.append({
                "drift_type": drift_type,
                "detector": detector,
                "runs": len(group),
                "detected": sum(not r["missed"] for r in group),
                "missed": sum(r["missed"] for r in group),
                "delay_mean_samples": statistics.mean(delays) if delays else "",
                "delay_sd_samples": statistics.stdev(delays) if len(delays) > 1 else (0.0 if delays else ""),
                "false_alarms_mean": statistics.mean(r["false_alarm_events"] for r in group) if group else "",
                "pre_onset_transition_alarms_mean": statistics.mean(r["pre_onset_transition_alarm_events"] for r in group) if group else "",
                "runtime_mean_seconds": statistics.mean(r["runtime_seconds"] for r in group) if group else "",
            })
    write_csv(output_dir / "summary.csv", summaries)
    stationary_summary = []
    for detector in ("ADWIN", "Page-Hinkley", "KS"):
        group = [row for row in stationary_rows if row["detector"] == detector]
        counts = [row["alarm_events_after_warmup"] for row in group]
        stationary_summary.append({
            "detector": detector,
            "runs": len(group),
            "runs_with_alarm": sum(row["any_alarm"] for row in group),
            "run_alarm_rate": (sum(row["any_alarm"] for row in group) / len(group)) if group else "",
            "alarm_events_mean": statistics.mean(counts) if counts else "",
            "alarm_events_sd": statistics.stdev(counts) if len(counts) > 1 else (0.0 if counts else ""),
        })
    write_csv(output_dir / "stationary_summary.csv", stationary_summary)
    return results, summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=MODULE_ROOT / "outputs" / "benchmark_adwin_median")
    parser.add_argument("--seeds", type=int, nargs="+", help="Override configured seeds for a quick run")
    args = parser.parse_args()
    results, _ = run(args.config, args.output, args.seeds)
    print(f"Saved {len(results)} detector-run records under {args.output}.")


if __name__ == "__main__":
    main()
