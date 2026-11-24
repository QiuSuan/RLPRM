"""Configured Sioux Falls runs with explicit inputs, saved samples, and validation."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import time

import torch
import numpy as np

from .core.bayesian_surrogate_optimization_discrete import BOConfig, BayesianSurrogateOptimizerDiscrete
from .core.rlpr_layout_optimizer import EvalConfig, LayoutConfig, RLPRLayoutOptimizer
from .core.LinearSolveManager import SolveConfig
from .core.numerical_diagnostics import NumericalDiagnostics
from .network import build_model, sample_paths, select_od_pairs

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
METRIC_SCOPE = "Analytical segment-history route term plus sampled raw-label OD term; physical-route interpretation is conditional."


def write_json(path: Path, value) -> None:
    """Write finite JSON atomically so a partial write is never accepted as a result."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config(path: Path) -> tuple[dict, Path]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version", "experiment_id", "profile", "network_dir", "coefficients", "seed", "od_seed",
                "min_od_hops", "max_od_pairs", "search_samples_per_od", "final_samples_per_od", "detection_rate", "lambda_adr", "bo"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Missing configuration fields: {sorted(missing)}")
    if config["schema_version"] != 1:
        raise ValueError("Unsupported configuration schema_version")
    if not 0.0 <= float(config["detection_rate"]) <= 1.0:
        raise ValueError("detection_rate must be between zero and one")
    if len(config["coefficients"]) != 3:
        raise ValueError("coefficients must contain length, capacity-length and U-turn values")
    for field in ("search_samples_per_od", "final_samples_per_od"):
        if int(config[field]) < 1:
            raise ValueError(f"{field} must be positive")
    if config["max_od_pairs"] is not None and int(config["max_od_pairs"]) < 1:
        raise ValueError("max_od_pairs must be positive or null")
    bo = BOConfig(**config["bo"])
    if bo.n_init < 1 or bo.n_iter < 0 or not 0 <= bo.min_sensors <= bo.max_sensors:
        raise ValueError("Invalid BO sample count or sensor bounds")
    data = Path(config["network_dir"])
    if not data.is_absolute():
        data = path.resolve().parent / data
    for filename in ("node.csv", "link.csv"):
        if not (data / filename).is_file():
            raise FileNotFoundError(f"Network input is missing: {data / filename}")
    return config, data.resolve()


def _eval_config(prior, count: int, seed: int, diagnostics=None) -> EvalConfig:
    return EvalConfig(prior_seq_by_od=prior, num_outer_samples=count,
                      max_path_len=None, seed=seed, obs_truncation_mass=1.0,
                      od_observation_mode="raw", verbose=0,
                      solver_cfg=SolveConfig(numerical_diagnostics=diagnostics))


def evaluate(optimizer, detectors, config: dict, evaluation_config: EvalConfig) -> dict:
    """Evaluate one detector set using the retained RLPRM kernels, not saved metrics."""
    rates = {i: (float(config["detection_rate"]) if i in detectors else 0.0) for i in range(optimizer.L)}
    layout = LayoutConfig(detectors=list(detectors), detection_rates=rates)
    if evaluation_config.solver_cfg.numerical_diagnostics is not None:
        evaluation_config.solver_cfg.numerical_diagnostics.context = {
            "detectors": [int(d) for d in detectors], "detection_rate": float(config["detection_rate"]),
            "physical_link_count": optimizer.L}
    entropy = optimizer.estimate_expected_npre(layout=layout, cfg=evaluation_config)
    coverage = optimizer.estimate_pfcr(layout=layout, cfg=evaluation_config)
    npre = float(entropy["H_norm_total"])
    pfcr = float(coverage["mean_pfcr"])
    adr = len(set(detectors)) / optimizer.L
    values = {"npre": npre, "pfcr": pfcr, "adr": adr,
              "objective": npre - pfcr + float(config["lambda_adr"]) * adr,
              "H_od_prior_nats": float(entropy["H_od"]), "H_od_post_nats": float(entropy["H_od_post"]),
              "H_path_prior_nats": float(entropy["H_path_prior"]),
              "H_path_segment_post_nats": float(entropy["H_path_post"])}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Evaluator returned nonfinite metrics")
    return values


def run_experiment(config_path: Path, output: Path, *, numerical_checks: bool = False) -> dict:
    """Run the full simulate/search/independent-evaluate/save/validate lifecycle.

    The CLI remains a foreground computation. progress.json is owned and closed
    by this runner, including failures and keyboard cancellation. It counts
    validated, saved layout evaluations and never counts process launches.
    """
    if json.loads(config_path.read_text(encoding="utf-8")).get("workflow") == "paper_fixed_layout":
        from .paper_example import run_paper_example
        return run_paper_example(config_path, output, numerical_checks=numerical_checks)
    config, data = load_config(config_path)
    output = output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    total_evals = int(config["bo"]["n_init"]) + int(config["bo"]["n_iter"])
    progress = {"record_id": str(config["experiment_id"]), "title": "Sioux Falls layout search",
                "phase": "initialize", "status": "running", "completed_units": 0,
                "total_units": total_evals, "unit_label": "validated layout evaluations",
                "owning_task_title": "RLPRM configured simulation"}
    write_json(output / "progress.json", progress)
    diagnostics = NumericalDiagnostics() if numerical_checks else None
    try:
        torch.set_num_threads(1)
        torch.manual_seed(int(config["seed"]))
        model, nodes, links = build_model(data, config["coefficients"])
        od_pairs = select_od_pairs(links, int(config["min_od_hops"]), config["max_od_pairs"], int(config["od_seed"]))
        if not od_pairs:
            raise ValueError("The configuration selected no OD pairs")
        if int(config["bo"]["max_sensors"]) > len(links):
            raise ValueError("max_sensors exceeds the number of physical links")
        input_dir = output / "inputs"
        input_dir.mkdir()
        for name in ("node.csv", "link.csv"):
            (input_dir / name).write_bytes((data / name).read_bytes())
        saved_config = dict(config, network_dir="inputs")
        write_json(output / "config.resolved.json", saved_config)
        optimizer = RLPRLayoutOptimizer(model, od_pairs)
        model._eval_p(ods=od_pairs, save_p=True)
        np.savez_compressed(output / "transition.npz", **{
            f"P_{d}": model.p[d].detach().cpu().numpy() for d in sorted({d for _, d in od_pairs})})
        print(f"Selected {len(od_pairs)} ODs, {len(links)} links; sampling search paths.", flush=True)
        search_seed = int(config["seed"]) + 3000
        final_seed = int(config["seed"]) + 30000
        prior = sample_paths(model, od_pairs, int(config["search_samples_per_od"]), search_seed)
        np.savez_compressed(output / "prior_samples_search.npz", **{f"od_{o}_{d}": seq for (o,d), seq in prior.items()})
        evaluation_config = _eval_config(prior, int(config["search_samples_per_od"]), int(config["seed"]) + 9000, diagnostics)
        saved_evaluations = []
        def objective(detectors):
            values = evaluate(optimizer, detectors, config, evaluation_config)
            saved_evaluations.append({"evaluation": len(saved_evaluations) + 1,
                                      "detectors": [int(d) for d in detectors], "metrics": values})
            write_json(output / "search_evaluations.json", saved_evaluations)
            progress.update(phase="search", completed_units=len(saved_evaluations))
            write_json(output / "progress.json", progress)
            return values["objective"], values
        search_settings = dict(config["bo"], seed=int(config["seed"]))
        search = BayesianSurrogateOptimizerDiscrete(len(links), BOConfig(**search_settings))
        with torch.no_grad():
            result = search.optimize(objective, cache_key_fn=lambda detectors: tuple(sorted(detectors)))
            detectors = [int(d) for d in result["best_detectors"]]
            print("Search complete; drawing independent final-evaluation paths.", flush=True)
            progress.update(phase="final_evaluation")
            write_json(output / "progress.json", progress)
            final_prior = sample_paths(model, od_pairs, int(config["final_samples_per_od"]), final_seed)
            np.savez_compressed(output / "prior_samples_final.npz", **{f"od_{o}_{d}": seq for (o,d), seq in final_prior.items()})
            final_metrics = evaluate(optimizer, detectors, config,
                                     _eval_config(final_prior, int(config["final_samples_per_od"]), int(config["seed"]) + 39000, diagnostics))
        write_json(output / "layout.json", {"detectors": detectors, "physical_link_count": len(links),
                    "detection_rate": float(config["detection_rate"]), "internal_link_ids_are_zero_based": True})
        write_json(output / "metrics.json", {"schema_version": 1, "profile": config["profile"],
                    "metric_scope": METRIC_SCOPE, "observation_mode": "raw", "final": final_metrics,
                    "search_best": result["best"]["metrics"], "search_evaluations": len(saved_evaluations),
                    "elapsed_seconds": time.perf_counter() - started})
        with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["stage", *final_metrics])
            writer.writeheader()
            writer.writerow(dict(stage="search_best", **result["best"]["metrics"]))
            writer.writerow(dict(stage="independent_final", **final_metrics))
        history_fields = ["step", "phase", "objective", "num_sensors", "eval_time_s"]
        with (output / "search_history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=history_fields)
            writer.writeheader()
            writer.writerows({key: row[key] for key in history_fields} for row in result["history"])
        if diagnostics is not None:
            write_json(output / "numerical_diagnostics.json", diagnostics.report())
        manifest = {"schema_version": 1, "experiment_id": config["experiment_id"], "profile": config["profile"],
                    "numerical_checks_enabled": numerical_checks,
                    "metric_scope": METRIC_SCOPE, "boundary": "first_destination_arrival_then_dummy",
                    "observation_mode": "raw", "od_prior": "uniform_over_selected_link_ODs", "entropy_units": "nats",
                    "od_pairs": [list(od) for od in od_pairs], "physical_links": len(links),
                    "search_path_seed_base": search_seed, "final_path_seed_base": final_seed,
                    "python": platform.python_version(),
                    "packages": {name: importlib.metadata.version(name) for name in
                                 ("numpy", "scipy", "pandas", "networkx", "scikit-learn", "matplotlib", "torch")},
                    "code_sha256": {p.relative_to(PACKAGE_ROOT).as_posix(): sha256(p) for p in
                                    sorted((PACKAGE_ROOT / "rlprm").rglob("*.py"))},
                    "artifact_sha256": {p.relative_to(output).as_posix(): sha256(p) for p in
                                        sorted(output.rglob("*")) if p.is_file() and p.name != "progress.json"}}
        write_json(output / "manifest.json", manifest)
        plot_run(output, output / "figures", validate_first=False)
        report = validate_run(output)
        progress.update(status="completed", phase="completed", summary="Canonical metrics, samples and figures validated.")
        write_json(output / "progress.json", progress)
        return {"status": "completed", "output": str(output), "elapsed_seconds": time.perf_counter() - started,
                "metrics": final_metrics, "validation": report["status"]}
    except BaseException as exc:
        if diagnostics is not None:
            write_json(output / "numerical_diagnostics.json", diagnostics.report())
        progress.update(status="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                        phase="terminated", summary=f"{type(exc).__name__}: {exc}")
        write_json(output / "progress.json", progress)
        raise


def validate_run(run_dir: Path) -> dict:
    """Independently check finite metrics, hashes, boundaries and saved path counts."""
    run_dir = run_dir.resolve()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("workflow") == "paper_fixed_layout":
        from .paper_example import validate_paper_run
        return validate_paper_run(run_dir)
    config = json.loads((run_dir / "config.resolved.json").read_text(encoding="utf-8"))
    layout = json.loads((run_dir / "layout.json").read_text(encoding="utf-8"))
    metric_record = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    metrics = metric_record["final"]
    checks = {}
    checks["artifact_hashes_match"] = all((run_dir / name).is_file() and sha256(run_dir / name) == value
                                         for name, value in manifest["artifact_sha256"].items())
    checks["finite_metrics"] = all(math.isfinite(float(value)) for value in metrics.values())
    detectors = layout["detectors"]
    count = int(manifest["physical_links"])
    checks["valid_detector_ids"] = len(set(detectors)) == len(detectors) and all(0 <= d < count for d in detectors)
    checks["sensor_budget"] = config["bo"]["min_sensors"] <= len(detectors) <= config["bo"]["max_sensors"]
    checks["metric_constraints"] = metrics["npre"] >= -1e-10 and -1e-10 <= metrics["pfcr"] <= 1 + 1e-10
    checks["adr_consistent"] = abs(metrics["adr"] - len(detectors) / count) < 1e-12
    checks["objective_consistent"] = abs(metrics["objective"] - (metrics["npre"] - metrics["pfcr"] + config["lambda_adr"] * metrics["adr"])) < 1e-12
    evaluations = json.loads((run_dir / "search_evaluations.json").read_text(encoding="utf-8"))
    checks["saved_search_evaluations_are_valid"] = bool(evaluations) and all(
        all(math.isfinite(float(value)) for value in row["metrics"].values()) for row in evaluations)
    checked_paths = 0
    valid_paths = True
    for stage, field in (("search", "search_samples_per_od"), ("final", "final_samples_per_od")):
        with np.load(run_dir / f"prior_samples_{stage}.npz", allow_pickle=False) as arrays:
            for o, d in manifest["od_pairs"]:
                seq = arrays[f"od_{o}_{d}"]
                valid_paths &= seq.ndim == 2 and seq.shape[1] == int(config[field])
                valid_paths &= np.issubdtype(seq.dtype, np.integer) and bool(np.all((seq >= 0) & (seq <= count)))
                for path in seq.T:
                    hits = np.flatnonzero(path == d)
                    valid_paths &= int(path[0]) == o and bool(hits.size)
                    if hits.size:
                        valid_paths &= bool(np.all(path[hits[0] + 1:] == count))
                    checked_paths += 1
    checks["first_arrival_paths_and_sample_counts"] = bool(valid_paths)
    valid_transition = True
    with np.load(run_dir / "transition.npz", allow_pickle=False) as arrays:
        for _, d in manifest["od_pairs"]:
            matrix = arrays[f"P_{d}"]
            valid_transition &= matrix.shape == (count + 1, count + 1) and bool(np.isfinite(matrix).all())
            valid_transition &= bool(np.min(matrix) >= -1e-12)
            valid_transition &= bool(np.allclose(matrix.sum(axis=1), 1, rtol=0, atol=1e-10))
            valid_transition &= abs(matrix[d, count] - 1) < 1e-12 and bool(np.all(matrix[d, :count] == 0))
    checks["transition_probability_and_destination_boundary"] = bool(valid_transition)
    checks["figures_present"] = all((run_dir / "figures" / name).is_file() for name in ("layout.png", "search.png"))
    report = {"status": "passed" if all(checks.values()) else "failed", "checks": {k: bool(v) for k,v in checks.items()},
              "checked_paths": checked_paths, "scope": "Artifact integrity and numerical/structural constraints; not a global-optimality proof."}
    write_json(run_dir / "validation.json", report)
    if report["status"] != "passed":
        raise ValueError(f"Run validation failed: {[key for key,value in checks.items() if not value]}")
    return report


def plot_run(run_dir: Path, output: Path, validate_first: bool = True) -> dict:
    """Redraw a layout and BO trajectory from saved results only; no resimulation."""
    if not (run_dir / "manifest.json").is_file():
        from .archive_plots import plot_archive
        return plot_archive(run_dir, output)
    if validate_first:
        validate_run(run_dir)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    output.mkdir(parents=True, exist_ok=True)
    nodes = pd.read_csv(run_dir / "inputs/node.csv")
    links = pd.read_csv(run_dir / "inputs/link.csv")
    layout = json.loads((run_dir / "layout.json").read_text(encoding="utf-8"))
    metric_record = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    metrics = metric_record["final"]
    demo = metric_record.get("profile") == "demo"
    coordinates = nodes.set_index("fid")[["x", "y"]].to_dict("index")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(figsize=(9, 6.6), constrained_layout=True)
    for index, row in links.iterrows():
        source, target = coordinates[row["O"]], coordinates[row["D"]]
        selected = index in layout["detectors"]
        axes.plot([source["x"], target["x"]], [source["y"], target["y"]],
                  color="#ED008C" if selected else "#C3E5E1", linewidth=3.8 if selected else 1.5,
                  zorder=3 if selected else 1)
        if selected:
            axes.scatter([(source["x"] + target["x"]) / 2], [(source["y"] + target["y"]) / 2],
                         color="#ED008C", s=45, zorder=4)
    axes.scatter(nodes["x"], nodes["y"], color="#343A40", s=18, zorder=5)
    axes.set_aspect("equal")
    axes.set_axis_off()
    axes.set_title(f"Sioux Falls · {len(layout['detectors'])} sensors · detection {layout['detection_rate']:.2f}", fontsize=15, loc="left")
    figure.text(.06, .02, f"{'Demo' if demo else 'Configured'} final evaluation: segment NPRE {metrics['npre']:.4f}   PFCR {metrics['pfcr']:.4f}", fontsize=11)
    figure.savefig(output / "layout.png", dpi=180, facecolor="white")
    plt.close(figure)
    if metric_record.get("profile") == "paper_fixed_layout":
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
        before = metrics["H_od_prior_nats"] + metrics["H_path_prior_nats"]
        after = metrics["H_od_post_nats"] + metrics["H_path_segment_post_nats"]
        axes[0].bar(["Before observations", "After observations"], [before, after], color=["#C3E5E1", "#ED008C"])
        axes[0].set(ylabel="Entropy (nats)", title="OD + segment-history uncertainty")
        axes[1].bar(["NPRE", "PFCR", "ADR"], [metrics["npre"], metrics["pfcr"], metrics["adr"]],
                    color=["#ED008C", "#C3E5E1", "#9AA6A5"])
        axes[1].set(ylim=(0, 1.05), title="Current fixed-layout evaluation")
        figure.suptitle("Paper-scale Sioux Falls · 102 ODs × 10,000 frozen paths/OD")
        figure.savefig(output / "recoverability.png", dpi=180, facecolor="white")
        plt.close(figure)
        return {"status": "completed", "figures": [str(output / "layout.png"), str(output / "recoverability.png")]}
    rows = list(csv.DictReader((run_dir / "search_history.csv").open(encoding="utf-8")))
    objectives = np.array([float(row["objective"]) for row in rows])
    figure, axes = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    axes.plot(np.arange(1, len(rows)+1), objectives, "o", color="#9AA6A5", label="Evaluated layout")
    axes.step(np.arange(1, len(rows)+1), np.minimum.accumulate(objectives), where="post", color="#ED008C", linewidth=2, label="Best found")
    axes.set(xlabel="Layout evaluation", ylabel="NPRE − PFCR + λ ADR",
             title="Small-budget search (demo, not paper replication)" if demo else "Configured current-kernel search")
    axes.legend(frameon=False)
    figure.savefig(output / "search.png", dpi=180, facecolor="white")
    plt.close(figure)
    return {"status": "completed", "figures": [str(output / "layout.png"), str(output / "search.png")]}
