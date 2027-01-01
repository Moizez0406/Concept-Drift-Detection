"""Ground-truth conventions and alarm bookkeeping for a single-drift stream."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class RunMetrics:
    onset: int
    stable_end: int
    alarm_time: int | None
    detection_delay: int | None
    missed: bool
    false_alarm_events: int
    pre_onset_transition_alarm_events: int
    total_alarm_events: int


def operational_onset(
    drift_type: str,
    drift_at: int,
    p: np.ndarray,
    onset_probability: float,
) -> int:
    """Use exact drift_at for abrupt, and first p crossing for smooth/mixture drift."""
    if drift_type == "abrupt":
        return int(drift_at)
    if drift_type not in {"gradual", "incremental"}:
        raise ValueError(f"Unsupported drift type: {drift_type}")
    crossed = np.flatnonzero(np.asarray(p) >= onset_probability)
    return int(crossed[0]) if len(crossed) else len(p)


def group_alarm_events(alarms: Iterable[int], cooldown: int) -> list[int]:
    """Collapse alarms separated by at most cooldown samples into one event."""
    if cooldown < 0:
        raise ValueError("cooldown must be non-negative")
    ordered = sorted(set(int(index) for index in alarms))
    if not ordered:
        return []
    events = [ordered[0]]
    last = ordered[0]
    for index in ordered[1:]:
        if index - last > cooldown:
            events.append(index)
        last = index
    return events


def evaluate_alarms(
    alarms: Iterable[int],
    onset: int,
    warmup: int,
    cooldown: int,
    horizon: int,
    stable_end: int | None = None,
) -> RunMetrics:
    """Score stable-region false events, transition events, and onset-matched detections."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if stable_end is None:
        stable_end = onset
    if not warmup <= stable_end <= onset:
        raise ValueError("stable_end must lie between warmup and onset")
    events = group_alarm_events(alarms, cooldown)
    false_alarms = sum(warmup <= event < stable_end for event in events)
    transition_alarms = sum(stable_end <= event < onset for event in events)
    match = next((event for event in events if onset <= event < onset + horizon), None)
    return RunMetrics(
        onset=int(onset),
        stable_end=int(stable_end),
        alarm_time=match,
        detection_delay=(match - onset) if match is not None else None,
        missed=match is None,
        false_alarm_events=false_alarms,
        pre_onset_transition_alarm_events=transition_alarms,
        total_alarm_events=len(events),
    )


def metrics_as_dict(metrics: RunMetrics) -> dict[str, int | bool | None]:
    return asdict(metrics)
