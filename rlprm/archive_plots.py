"""Redraw selected archived summary tables without recomputing their statistics."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _require(frame: pd.DataFrame, columns: tuple[str, ...], source: Path) -> None:
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in {source.name}: {sorted(missing)}")
    numeric = [name for name in columns if name not in {"scenario"}]
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError(f"Nonfinite archived values in {source.name}")


def _style(axes) -> None:
    axes.grid(axis="y", color="#DEE3E3", linewidth=.7)
    axes.spines[["top", "right"]].set_visible(False)
    axes.tick_params(labelsize=9)


def plot_archive(results: Path, output: Path) -> dict:
    """Read the published beta and OD-prior CSV summaries and render their values.

    Error bars are the saved standard deviations. This function performs no
    smoothing, resampling, statistical aggregation, inference, or optimization.
    """
    sources = {
        "beta": results / "sioux/beta/beta_reoptimization_summary.csv",
        "od_prior": results / "sioux/od_prior/od_prior_concentration_summary.csv",
    }
    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(f"Expected a run with manifest.json or archive results root; missing {source}")
    beta = pd.read_csv(sources["beta"])
    prior = pd.read_csv(sources["od_prior"])
    beta_cols = ("scenario", "jaccard_mean", "jaccard_std", "true_objective_delta_mean", "true_objective_delta_std")
    prior_cols = ("target_concentration", "jaccard_mean", "jaccard_std", "adapted_objective_delta_mean", "adapted_objective_delta_std")
    _require(beta, beta_cols, sources["beta"])
    _require(prior, prior_cols, sources["od_prior"])
    order = ["length_x0.8", "length_x1.2", "caplen_x0.8", "caplen_x1.2"]
    if set(order) - set(beta["scenario"]):
        raise ValueError("Archived beta summary is missing a required perturbation scenario")
    selected = beta.set_index("scenario").loc[order]
    if len(selected) != 4:
        raise ValueError("Archived beta summary must contain one row per perturbation scenario")
    if prior["target_concentration"].duplicated().any():
        raise ValueError("Archived OD summary must contain one row per concentration level")
    prior = prior.sort_values("target_concentration")
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    files = []
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)
    x = np.arange(4)
    for axis, mean, deviation, label in (
        (axes[0], "jaccard_mean", "jaccard_std", "Sensor-set Jaccard similarity"),
        (axes[1], "true_objective_delta_mean", "true_objective_delta_std", "Objective change under baseline beta"),
    ):
        axis.errorbar(x, selected[mean], yerr=selected[deviation], fmt="o", color="#ED008C",
                      ecolor="#343A40", capsize=4, markersize=7)
        axis.set_xticks(x, ["Length ×0.8", "Length ×1.2", "Capacity-length ×0.8", "Capacity-length ×1.2"], rotation=20, ha="right")
        axis.set_ylabel(label)
        _style(axis)
    axes[0].set_ylim(0, 1)
    axes[1].axhline(0, color="#7B8585", linewidth=1, linestyle="--")
    figure.suptitle("Beta sensitivity · Redraw from archived summary", fontsize=13)
    for suffix in ("png", "pdf"):
        path = output / f"beta_sensitivity.{suffix}"
        figure.savefig(path, dpi=180, facecolor="white")
        files.append(path)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)
    for axis, mean, deviation, label in (
        (axes[0], "jaccard_mean", "jaccard_std", "Sensor-set Jaccard vs. uniform prior"),
        (axes[1], "adapted_objective_delta_mean", "adapted_objective_delta_std", "Adapted objective change vs. uniform layout"),
    ):
        axis.errorbar(prior["target_concentration"], prior[mean], yerr=prior[deviation], fmt="o",
                      color="#ED008C", ecolor="#343A40", capsize=4, markersize=7)
        axis.set_xlabel("OD-prior concentration")
        axis.set_ylabel(label)
        axis.set_xticks(prior["target_concentration"])
        _style(axis)
    axes[0].set_ylim(0, 1.05)
    axes[1].axhline(0, color="#7B8585", linewidth=1, linestyle="--")
    figure.suptitle("OD-prior sensitivity · Redraw from archived summary", fontsize=13)
    for suffix in ("png", "pdf"):
        path = output / f"od_prior_concentration.{suffix}"
        figure.savefig(path, dpi=180, facecolor="white")
        files.append(path)
    plt.close(figure)
    manifest = {
        "status": "completed", "source_type": "archived_summary",
        "operation": "Direct redraw of saved means and standard deviations; no reaggregation or scientific rerun.",
        "sources": {name: {"path_relative_to_results": source.relative_to(results).as_posix(),
                             "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
                    for name, source in sources.items()},
        "used_columns": {"beta": list(beta_cols), "od_prior": list(prior_cols)},
        "figures": [path.name for path in files],
    }
    (output / "redraw_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"status": "completed", "source_type": "archived_summary", "figures": [str(path) for path in files]}
