"""A small command-line interface; importing it starts no computation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RLPRM: simulate, evaluate and visualize sensor layouts.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Evaluate the paper-scale fixed layout, or run a configured simulation/search.")
    run.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/paper_sioux.json")
    run.add_argument("--output", type=Path, default=Path("outputs/paper_sioux"))
    run.add_argument("--numerical-checks", action="store_true",
                     help="Before solving, check continuation-kernel spectral radius and actual coefficient conditioning.")
    plot = commands.add_parser("plot", help="Redraw a saved run or selected archived result summaries.")
    plot.add_argument("--input", type=Path, required=True)
    plot.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("validate", help="Check artifact integrity, schema and numerical constraints.",
        description="Check saved run artifact integrity, schema and numerical constraints. This does not compare to paper reference values.")
    check.add_argument("--input", type=Path, required=True)
    args = parser.parse_args(argv)

    # Runtime policy belongs to the executable, not imports of the scientific kernels.
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        from numpy.linalg import LinAlgError
        from .pipeline import plot_run, run_experiment, validate_run
        if args.command == "run":
            summary = run_experiment(args.config, args.output, numerical_checks=args.numerical_checks)
        elif args.command == "plot":
            if args.output.exists() and any(args.output.iterdir()):
                raise ValueError("Plot output must be a new or empty directory.")
            summary = plot_run(args.input, args.output)
        else:
            summary = validate_run(args.input)
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0
    except (ValueError, FileNotFoundError, KeyError, LinAlgError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if args.command == "run" and args.numerical_checks:
            report = args.output / "numerical_diagnostics.json"
            if report.is_file():
                print(f"Numerical diagnostic details: {report}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Run cancelled; see progress.json in the output directory.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
