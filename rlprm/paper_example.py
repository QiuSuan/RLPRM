"""Reevaluate an archived Sioux layout at the paper's full simulation scale."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .network import build_model
from .core.rlpr_layout_optimizer import RLPRLayoutOptimizer
from .core.numerical_diagnostics import NumericalDiagnostics


class FrozenModel:
    """Read-only evaluator adapter: use the supplied fixed transition model.

    Recomputing a fitted/utility model is a different experiment. This adapter
    deliberately implements only the model methods needed by the evaluator.
    """
    def __init__(self, model, transitions):
        self.graph, self.model = model.graph, model.model
        self.p = {int(k[2:]): torch.from_numpy(v) for k, v in transitions.items()}

    def _eval_p(self, ods=(), observations=None, save_p=True):
        destinations = {int(d) for _, d in ods}
        if not destinations.issubset(self.p):
            raise ValueError("Frozen transitions do not cover requested destinations")
        return 1

    def _eval_prob_ds(self, destinations):
        if not set(destinations).issubset(self.p):
            raise ValueError("A required frozen destination is missing")
        return 1


def check_frozen_population(metadata, transitions, samples):
    """Check all saved paths, not a subsample; report the exact usable count."""
    count, size = int(metadata["sample_count_per_od"]), int(metadata["num_links"])
    pairs = [tuple(pair) for pair in metadata["od_pairs"]]
    if len(pairs) != int(metadata["num_od_pairs"]) or len(set(pairs)) != len(pairs):
        raise ValueError("Frozen OD metadata is inconsistent")
    if set(samples) != {f"{o}_{d}" for o, d in pairs}:
        raise ValueError("Frozen sample keys do not match the full OD population")
    if set(transitions) != {f"d_{d}" for _, d in pairs}:
        raise ValueError("Frozen transition keys do not match destinations")
    for _, d in pairs:
        p = transitions[f"d_{d}"]
        if (p.shape != (size + 1, size + 1) or not np.isfinite(p).all()
                or np.min(p) < 0 or not np.allclose(p.sum(axis=1), 1, atol=1e-10, rtol=0)
                or p[d, size] != 1 or np.any(p[d, :size] != 0)):
            raise ValueError(f"Invalid frozen transition/boundary for destination {d}")
    for o, d in pairs:
        a = samples[f"{o}_{d}"]
        if (a.ndim != 2 or a.shape[1] != count or not np.issubdtype(a.dtype, np.integer)
                or np.any((a < 0) | (a > size)) or not np.all(a[0] == o)):
            raise ValueError(f"Invalid frozen path array for OD {(o, d)}")
        hits = a == d
        if not np.all(hits.sum(axis=0) == 1):
            raise ValueError(f"Path must reach its destination exactly once: {(o, d)}")
        first = hits.argmax(axis=0)
        after = np.arange(a.shape[0])[:, None] > first
        if np.any(a[after] != size) or np.any((a == size) & ~after):
            raise ValueError(f"Non-first-arrival path boundary: {(o, d)}")
        if np.any(transitions[f"d_{d}"][a[:-1], a[1:]] <= 0):
            raise ValueError(f"Path contains an impossible transition: {(o, d)}")
    return len(pairs) * count


def run_paper_example(config_path, output, *, numerical_checks=False):
    from .pipeline import PACKAGE_ROOT, METRIC_SCOPE, _eval_config, evaluate, plot_run, sha256, write_json

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema_version") != 1 or config.get("workflow") != "paper_fixed_layout":
        raise ValueError("Unsupported paper-example configuration")
    output = output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    progress = {"record_id": config["experiment_id"], "title": "Sioux Falls paper-scale fixed-layout evaluation",
                "status": "running", "phase": "validate_inputs", "completed_units": 0,
                "total_units": 1, "unit_label": "validated fixed-layout result", "owning_task_title": "RLPRM paper example"}
    write_json(output / "progress.json", progress)
    diagnostics = NumericalDiagnostics() if numerical_checks else None
    try:
        base = config_path.resolve().parent
        network = (base / config["network_dir"]).resolve()
        frozen = (base / config["frozen_dir"]).resolve()
        archive = (base / config["saved_runs"]).resolve()
        sources = {"node.csv": network / "node.csv", "link.csv": network / "link.csv",
                   "metadata.json": frozen / "metadata.json", "samples.npz": frozen / "samples.npz",
                   "transition.npz": frozen / "transition.npz", "saved_runs.csv": archive}
        if any(sha256(path) != config["input_sha256"][name] for name, path in sources.items()):
            raise ValueError("Paper input hash mismatch: do not silently change a frozen experiment")
        metadata = json.loads(sources["metadata.json"].read_text(encoding="utf-8"))
        if (metadata["num_od_pairs"] != 102 or metadata["sample_count_per_od"] != 10000
                or metadata["num_links"] != 76 or metadata["od_prior"] != "uniform"
                or metadata["beta"] != [-2., 2., 0.]):
            raise ValueError("Frozen data do not match the declared paper-scale protocol")
        layout_source = next(x for x in metadata["layout_sources"] if x["name"] == config["layout_id"])
        rows = list(csv.DictReader(archive.open(encoding="utf-8")))
        historical = next(x for x in rows if x["source_json"] == Path(layout_source["source"]).name)
        detectors = layout_source["detectors"]
        if (sorted(json.loads(historical["detectors"])) != sorted(detectors)
                or float(historical["theta0"]) != 0 or float(historical["theta1"]) != layout_source["theta1"]
                or int(historical["num_od_pairs"]) != 102):
            raise ValueError("Frozen layout does not match its archived experiment row")
        with np.load(sources["transition.npz"], allow_pickle=False) as data:
            transitions = {k: data[k] for k in data.files}
        with np.load(sources["samples.npz"], allow_pickle=False) as data:
            samples = {k: data[k] for k in data.files}
        path_count = check_frozen_population(metadata, transitions, samples)
        print(f"Validated all {path_count:,} frozen paths across 102 ODs; evaluating {len(detectors)} archived sensors.", flush=True)
        inputs = output / "inputs"
        inputs.mkdir()
        for name, path in sources.items():
            (inputs / name).write_bytes(path.read_bytes())
        resolved = dict(config, network_dir="inputs", frozen_dir="inputs", saved_runs="inputs/saved_runs.csv",
                        detection_rate=layout_source["theta1"], lambda_adr=metadata["lambda_adr"])
        write_json(output / "config.resolved.json", resolved)
        torch.set_num_threads(1)
        model, _, _ = build_model(network, metadata["beta"])
        model = FrozenModel(model, transitions)
        pairs = [tuple(pair) for pair in metadata["od_pairs"]]
        prior = {pair: samples[f"{pair[0]}_{pair[1]}"] for pair in pairs}
        progress.update(phase="evaluate")
        write_json(output / "progress.json", progress)
        with torch.no_grad():
            metrics = evaluate(RLPRLayoutOptimizer(model, pairs), detectors, resolved,
                               _eval_config(prior, 10000, int(config["observation_seed"]), diagnostics))
        write_json(output / "layout.json", {"detectors": detectors, "physical_link_count": 76,
                   "detection_rate": layout_source["theta1"], "internal_link_ids_are_zero_based": True,
                   "layout_id": config["layout_id"], "archived_source_sha256": historical["source_sha256"]})
        write_json(output / "metrics.json", {"schema_version": 1, "profile": "paper_fixed_layout",
                   "metric_scope": METRIC_SCOPE, "observation_mode": "raw", "final": metrics,
                   "elapsed_seconds": time.perf_counter() - started})
        with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics))
            writer.writeheader()
            writer.writerow(metrics)
        archived = {"npre": float(historical["npre_rlpr"]), "pfcr": float(historical["pfcr_rlpr"]),
                    "adr": float(historical["adr_rlpr"]), "objective": float(historical["objective_own"])}
        write_json(output / "archive_comparison.json", {"archive_row": historical,
                   "archived_single_seed": archived, "current_fixed_layout": metrics,
                   "current_minus_archived": {k: metrics[k] - v for k, v in archived.items()},
                   "scope": "Current-kernel fixed-layout reevaluation on the frozen first-arrival population. Neither a new BO search nor the paper's ten-seed mean; historical execution-source hashes were not recorded."})
        if diagnostics is not None:
            write_json(output / "numerical_diagnostics.json", diagnostics.report())
        manifest = {"schema_version": 1, "workflow": "paper_fixed_layout", "profile": "paper_fixed_layout",
                    "experiment_id": config["experiment_id"], "od_pairs": metadata["od_pairs"],
                    "physical_links": 76, "samples_per_od": 10000, "checked_paths": path_count,
                    "od_prior": "uniform", "observation_mode": "raw", "metric_scope": METRIC_SCOPE,
                    "numerical_checks_enabled": numerical_checks,
                    "code_sha256": {p.relative_to(PACKAGE_ROOT).as_posix(): sha256(p) for p in sorted((PACKAGE_ROOT / "rlprm").rglob("*.py"))}}
        write_json(output / "manifest.json", manifest)
        plot_run(output, output / "figures", validate_first=False)
        manifest["artifact_sha256"] = {p.relative_to(output).as_posix(): sha256(p) for p in sorted(output.rglob("*"))
                                       if p.is_file() and p.name not in ("manifest.json", "progress.json", "validation.json")}
        write_json(output / "manifest.json", manifest)
        report = validate_paper_run(output)
        progress.update(status="completed", phase="completed", completed_units=1, summary="Full-scale fixed-layout result validated.")
        write_json(output / "progress.json", progress)
        return {"status": "completed", "workflow": "paper_fixed_layout", "output": str(output),
                "checked_paths": path_count, "elapsed_seconds": time.perf_counter() - started,
                "metrics": metrics, "validation": report["status"]}
    except BaseException as exc:
        if diagnostics is not None:
            write_json(output / "numerical_diagnostics.json", diagnostics.report())
        progress.update(status="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed", phase="terminated",
                        summary=f"{type(exc).__name__}: {exc}")
        write_json(output / "progress.json", progress)
        raise


def validate_paper_run(output):
    from .pipeline import sha256, write_json
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    layout = json.loads((output / "layout.json").read_text(encoding="utf-8"))
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))["final"]
    metadata = json.loads((output / "inputs/metadata.json").read_text(encoding="utf-8"))
    config = json.loads((output / "config.resolved.json").read_text(encoding="utf-8"))
    layout_source = next(x for x in metadata["layout_sources"] if x["name"] == layout["layout_id"])
    with np.load(output / "inputs/transition.npz", allow_pickle=False) as data:
        transitions = {k: data[k] for k in data.files}
    with np.load(output / "inputs/samples.npz", allow_pickle=False) as data:
        samples = {k: data[k] for k in data.files}
    count = check_frozen_population(metadata, transitions, samples)
    checks = {
        "artifact_hashes_match": all((output / name).is_file() and sha256(output / name) == digest for name, digest in manifest["artifact_sha256"].items()),
        "paper_scale": (count == 1020000 and metadata["num_od_pairs"] == 102
                        and metadata["sample_count_per_od"] == 10000 and metadata["num_links"] == 76
                        and metadata["od_prior"] == "uniform" and metadata["beta"] == [-2., 2., 0.]),
        "manifest_protocol_consistent": (manifest["od_pairs"] == metadata["od_pairs"]
                                         and manifest["checked_paths"] == count and manifest["samples_per_od"] == 10000
                                         and manifest["physical_links"] == 76 and manifest["od_prior"] == "uniform"
                                         and manifest["observation_mode"] == "raw"),
        "frozen_input_hashes_match": all(sha256(output / "inputs" / name) == digest
                                         for name, digest in config["input_sha256"].items()),
        "finite_metrics": all(math.isfinite(float(x)) for x in metrics.values()),
        "metric_constraints": metrics["npre"] >= 0 and 0 <= metrics["pfcr"] <= 1 + 1e-10,
        "archived_layout": layout["detectors"] == metadata["layouts"][layout["layout_id"]],
        "layout_protocol_consistent": (layout["physical_link_count"] == 76
                                       and len(set(layout["detectors"])) == len(layout["detectors"]) == 16
                                       and all(0 <= d < 76 for d in layout["detectors"])
                                       and layout["detection_rate"] == layout_source["theta1"] == config["detection_rate"]
                                       and layout_source["theta0"] == 0 and layout_source["budget"] == 16),
        "adr_consistent": abs(metrics["adr"] - len(layout["detectors"]) / 76) < 1e-12,
        "objective_consistent": abs(metrics["objective"] - (metrics["npre"] - metrics["pfcr"] + .05 * metrics["adr"])) < 1e-12,
        "entropy_normalization_consistent": abs(metrics["npre"] - (metrics["H_od_post_nats"] + metrics["H_path_segment_post_nats"])
                                                  / (metrics["H_od_prior_nats"] + metrics["H_path_prior_nats"])) < 1e-12,
        "figures_present": all((output / "figures" / n).is_file() for n in ("layout.png", "recoverability.png")),
    }
    if manifest.get("numerical_checks_enabled"):
        path = output / "numerical_diagnostics.json"
        checks["numerical_checks_accepted"] = False
        if path.is_file():
            diagnostic = json.loads(path.read_text(encoding="utf-8"))
            systems = diagnostic["systems"]
            checks["numerical_checks_accepted"] = (diagnostic["enabled"] and bool(systems)
                and diagnostic["unique_checks"] == len(systems)
                and all(r["status"] in ("verified", "empty") for r in systems))
    report = {"status": "passed" if all(checks.values()) else "failed", "checks": checks,
              "checked_paths": count, "scope": "Fixed-layout full-scale population and result validation; not reproduction of a ten-seed optimized mean."}
    write_json(output / "validation.json", report)
    if report["status"] != "passed":
        raise ValueError(f"Paper example validation failed: {checks}")
    return report
