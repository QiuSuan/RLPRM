# RLPRM · Which routes fit the camera records?

[中文说明](README.zh-CN.md) · [Paper](https://doi.org/10.1016/j.trc.2026.106098) · [Run the paper example](#run-the-paper-scale-sioux-falls-example) · [Metric definitions](docs/method.md)

Two cameras record the same car. Which roads did it take between them? Several paths can produce the same sightings, and a camera along the way can miss the car. Given a road network, a sensing system and a route-choice model, RLPRM measures how much uncertainty remains about the car’s complete path.

[![Two sightings of the same car with several possible paths between them. Open the 10-minute project video.](docs/media/overview-en.png)](https://github.com/QiuSuan/RLPRM/releases/tag/v0.1.0)

[Watch the overview (10:09, English audio with English and Chinese subtitles)](https://github.com/QiuSuan/RLPRM/releases/tag/v0.1.0) · [Simulation data](data/README.md) · [Results and reproduction](docs/reproduction.md)

**Recursive Logit Path Reconstructor and Measurer**  
**Research paper**　[Measuring the recoverability of all individual vehicle paths with incomplete and imperfect roadside vehicle identification sensors](https://doi.org/10.1016/j.trc.2026.106098)  
Shuhan Qiu · Guoyang Qin · Chaoteng Wu · Melvin Wong · Xuejian Chen · Jian Sun  
*Transportation Research Part C: Emerging Technologies* · [Tongji University TOPS Research Group](https://tops.tongji.edu.cn/)

## Run the paper-scale Sioux Falls example

Use Python 3.10 in a new environment. From the repository root, in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py run --config configs/paper_sioux.json --output outputs/paper_sioux
```

If activation is restricted, use `.\.venv\Scripts\python.exe` for subsequent commands. Only Windows 11 / Python 3.10.20 / CPU has been tested here. The pinned requirements install the tested CPU stack; the original Conda environment is not needed.

This reevaluates a real archived 16-sensor layout from the paper's main Sioux Falls experiment: **76 links, 102 OD pairs, 10,000 frozen paths per OD (1,020,000 paths), uniform OD weights, detection rate 1.0**. It calls the released evaluator on the supplied transition matrices and samples. This is a current-kernel fixed-layout reevaluation, not a new optimization or reproduction of the paper's ten-seed mean. The same configuration is the default for `python main.py run`.

The full-size example, including optional numerical diagnostics, completed with artifact validation in 4.11 seconds inside the runner on an Intel Core i9-13900KF (Python imports excluded; one measurement, not a runtime guarantee). Its current NPRE is 0.199183 and PFCR is 0.996664. `archive_comparison.json` shows the separate archived single-seed values and their differences.

![Actual paper-scale fixed-layout evaluation](results/paper_sioux/figures/layout.png)

```text
outputs/paper_sioux/
├─ figures/                    layout.png, recoverability.png
├─ metrics.json                metrics.csv
├─ layout.json                 archive_comparison.json
├─ config.resolved.json        manifest.json
├─ inputs/                     frozen network, transitions, paths and provenance
└─ validation.json
```

```bash
python main.py validate --input outputs/paper_sioux
python main.py plot --input outputs/paper_sioux --output outputs/redraw
```

`validate` checks the full frozen population, provenance hashes and result constraints. It does not independently reproduce all paper experiments. Choose a new output directory for each run. A second archived layout at detection 0.6 is available through `configs/paper_sioux_imperfect.json`; it uses the same full-size population.

## Start with the paper's three-route calculation

```bash
python examples/paper_toy.py --output outputs/paper_toy
```

This exact Appendix A example starts with route probabilities 0.5, 0.3 and 0.2. It outputs prior entropy, observation probabilities, posteriors, expected posterior entropy, NPRE and PFCR for sensors on links 2, 3 and 4. Perfect detection reproduces the paper's rounded values; detection 0.75 is labeled as an exact extension of the same example. Read `toy_results.json` and `toy_npre.png` alongside the introductory video.

## Optional numerical checks and quick installation check

```bash
python main.py run --config configs/paper_sioux.json --output outputs/checked_paper --numerical-checks
```

The optional flag checks `rho(Q)` and the infinity-norm reciprocal condition estimate of each actual coefficient `I-Q` or `I-Q.T` before solving. It writes `numerical_diagnostics.json`, including failures. Invalid, near-singular (`rcond <= 1e-10`), and unconfirmed checks stop evaluation without adjusting probabilities. See [scope and statuses](docs/reproduction.md#optional-numerical-analysis).

For a small installation/search check only:

```bash
python main.py run --config configs/demo.json --output outputs/quickcheck
```

This uses 4 ODs, 8 layout evaluations and 1,280 paths across its search/final samples. Its [saved output](results/demo/) is retained and explicitly separate from the paper-scale example. The larger `configs/sioux_reference.json` is an extended current-kernel search preset (300 evaluations, detection 0.75), not a paper-table replication; it was not run in full for release testing. The updated regression suite has 44 passing tests.

## What to inspect

The optional four-OD search demo builds a route-choice model, generates paths, evaluates sensor layouts, performs a small Bayesian search, and reevaluates the best-found layout with a separately generated final sample. Its saved files make the calculation inspectable.

The selected **paper archive** includes the Sioux Falls accuracy–coverage surface, main-aligned behavioral/OD-prior sensitivity results, saved layouts and metrics, and scalability timings. The figure below is a saved paper-archive result, separate from the new small demo:

![Sioux Falls behavioral-prior sensitivity](results/sioux/beta/sf_beta_reoptimization.png)

Redraw the selected archived beta/OD-prior summary charts without rerunning optimization:

```bash
python main.py plot --input results --output outputs/paper_figures
```

This produces `beta_sensitivity.png/.pdf`, `od_prior_concentration.png/.pdf`, and a redraw manifest. It reads the saved means and standard deviations; it does not reestimate them or regenerate every paper figure.

[Watch or download the project overview (10 min, English narration and bilingual subtitles).](https://github.com/QiuSuan/RLPRM/releases)

## Method scope

- **Observation:** the default uses the raw ordered link labels recorded by sensors. Retaining an initial-origin detection flag supplies additional information and changes the conditional-entropy target.
- **Entropy:** the analytical segment expression equals physical-route entropy under the identification conditions stated in the paper. Outside those conditions, it is an approximation; the output-field definitions explain this distinction.
- **Layout search:** results are the best layouts found within the specified search budget, not a certificate of global optimality.
- **Comparison:** finite-path-support and unrestricted-model measures are labeled separately. OD weights, detection rates, and sensor budgets are part of each result's definition.

See [metric definitions](docs/method.md) for units and interpretation.

## Data and reproducibility

`data/sioux_falls/` contains the small benchmark network and a frozen, model-generated simulation asset. These are distinct from real vehicle trajectories. Sources, schemas, and academic-use terms are documented in [data/README.md](data/README.md).

`results/` contains selected saved outputs with checksums and provenance in `results/manifest.csv`. Historical paper results and later fixed-layout replays are kept separate. This release does not claim that current code will reproduce every historical optimization bit for bit. Shanghai raw trajectories and fitted checkpoints are not included; the saved Shanghai tables are derived case-study results.

## Repository guide

```text
main.py          run, plot, and validate
requirements.txt pinned CPU dependencies
rlprm/           model, evaluation, optimization, and IO
examples/        exact three-route calculation
configs/         paper-scale evaluation, four-OD demo, and extended search preset
data/            benchmark inputs and generated simulation data
results/         selected saved experiments and provenance
tests/           numerical and scientific regression checks
docs/            metric scope and reproduction guide
```

## Citation and licensing

Please cite the accompanying paper:

Shuhan Qiu, Guoyang Qin, Chaoteng Wu, Melvin Wong, Xuejian Chen, and Jian Sun. *Measuring the recoverability of all individual vehicle paths with incomplete and imperfect roadside vehicle identification sensors*. Transportation Research Part C: Emerging Technologies, 194 (2027), 106098. [DOI](https://doi.org/10.1016/j.trc.2026.106098).

`CITATION.cff` records the verified author and software-title metadata.

This is a release candidate. The code license remains to be selected by the authors; no open-source reuse license is granted by this candidate. Dataset terms and third-party attribution are recorded separately in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Do not infer a license from the repository being visible on GitHub.
