"""Exact Bayes calculation for the paper's Appendix A three-route example.

Theta=1 reproduces the paper's stated example. Theta=.75 is an explicitly
labeled extension of the same example, used by the explanatory video.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def entropy(probabilities):
    return -sum(p * math.log(p) for p in probabilities if p > 0)


def calculate(sensor_link, theta):
    prior = [.5, .3, .2]
    route_index = sensor_link - 2
    if route_index not in (0, 1, 2) or not 0 <= theta <= 1:
        raise ValueError("Choose sensor link 2, 3 or 4 and detection in [0, 1]")
    detected_mass = prior[route_index] * theta
    undetected = [p * (1 - theta if i == route_index else 1) for i, p in enumerate(prior)]
    empty_mass = sum(undetected)
    empty_posterior = [p / empty_mass for p in undetected]
    # A detection identifies its single route; its posterior entropy is zero.
    mean_posterior_entropy = empty_mass * entropy(empty_posterior)
    return {"sensor_link": sensor_link, "detection_rate": theta,
            "scope": "paper Appendix A setting" if theta == 1 else "exact extension of the paper setting",
            "prior_entropy_nats": entropy(prior),
            "observations": {
                "detected": {"probability": detected_mass,
                             "posterior": [float(i == route_index) for i in range(3)] if detected_mass else None,
                             "entropy_nats": 0.0 if detected_mass else None},
                "empty": {"probability": empty_mass, "posterior": empty_posterior,
                          "entropy_nats": entropy(empty_posterior)}},
            "expected_posterior_entropy_nats": mean_posterior_entropy,
            "npre": mean_posterior_entropy / entropy(prior), "pfcr": detected_mass}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/paper_toy"))
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output must be a new or empty directory")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [calculate(link, theta) for theta in (1., .75) for link in (2, 3, 4)]
    report = {"source": "Paper Appendix A: An illustrative example of recoverability calculation",
              "routes": [[1, 2, 5], [1, 3, 5], [1, 4, 5]], "prior": [.5, .3, .2],
              "units": "nats (natural logarithm)", "single_OD": True, "results": rows,
              "note": "Finite acyclic exact calculation; do not transfer unconditional exactness to general cyclic segment-history kernels."}
    (args.output / "toy_results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, theta in zip(axes, (1., .75)):
        selected = [r for r in rows if r["detection_rate"] == theta]
        ax.bar(["Link 2", "Link 3", "Link 4"], [r["npre"] for r in selected], color=["#ED008C", "#C3E5E1", "#9AA6A5"])
        ax.set(ylim=(0, 1), ylabel="Expected posterior / prior entropy (NPRE)",
               title=f"Detection {theta:.0%}" + (" · paper example" if theta == 1 else " · exact extension"))
    fig.savefig(args.output / "toy_npre.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"status": "completed", "output": str(args.output), "results": rows}, indent=2))


if __name__ == "__main__":
    main()
