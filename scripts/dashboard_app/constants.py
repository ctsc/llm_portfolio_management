"""Shared labels for the dashboard UI and payloads."""

from __future__ import annotations

JOBS = ["J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8", "J9"]
JOB_NAMES = {
    "J1": "Snapshot",
    "J2": "Baseline",
    "J3": "Batch submit",
    "J4": "Open weights",
    "J5": "Batch collect",
    "J6": "Fallback plan",
    "J7": "Weights",
    "J8": "Replay",
    "J9": "Backup",
}
STRATEGY_LABELS = {
    "mvo": "MVO",
    "cvar": "Mean-CVaR",
    "robust": "Robust MVO",
    "resampled": "Resampled",
    "topk": "Top-K",
    "HRP": "HRP",
    "EW": "Equal weight",
}
PROMPT_LABELS = {
    "bare": "bare",
    "placebo": "placebo",
    "skills_1": "Buffett",
    "skills_2": "Munger",
    "skills_3": "Duan",
    "skills_4": "Li Lu",
    "skills_5": "skills_5",
}

