# Results and reproduction

Start with the paper's exact three-route calculation, then the full-scale Sioux Falls fixed-layout example. Saved historical experiments and optional layout search are separate workflows.

## Run the current implementation

```text
python main.py run --config configs/paper_sioux.json --output outputs/paper_sioux
python main.py validate --input outputs/paper_sioux
python main.py plot --input outputs/paper_sioux --output outputs/redraw
```

This default evaluates the actual archived 16-sensor layout `main_theta1.00_seed2026`, with detection 1.0, all 102 equally weighted OD pairs and all 10,000 frozen paths per OD. The route coefficients are `[-2, 2, 0]`; the supplied model uses first-arrival termination. The output is a current-kernel fixed-layout recoverability calculation, not a new 300-evaluation optimization or the paper's ten-seed average. The archived single-seed source row and differences are saved in `archive_comparison.json`.

Use a fresh output directory. `config.resolved.json`, `manifest.json`, and `inputs/` identify and preserve the full population, transition model and layout provenance. Input hashes are pinned in the configuration and checked before evaluation. All 1,020,000 paths are checked for their origin, first destination arrival, dummy padding and feasible transitions. `validate` checks the resulting artifacts and constraints; it does not independently reproduce every paper result.

The archived layout comes from `20260126_233339_unified_exp_rlpr_bo_adr0.21_K00_theta00.00_theta11.00_seed2026.json`, indexed with its original SHA256 in `results/sioux/main/saved_runs.csv`. The frozen arrays and layout mapping are documented in `data/sioux_falls/frozen/metadata.json`. The frozen simulation uses seed `19000 + OD_index`; it is a reproducible first-arrival population, not a claim to recover every random draw used during the original January optimization. Missing historical execution-source hashes remain explicit.

The manuscript describes the OD threshold as “at least 6”, while the archived implementation and frozen metadata use **strictly greater than 6** link-state hops to obtain these 102 pairs. This entry preserves the explicit frozen 102-pair list; it does not silently change the OD population to reinterpret that wording.

`configs/paper_sioux_imperfect.json` reevaluates the separately archived 16-sensor layout at detection 0.6 on the same full population. Both settings have been executed in the requirements environment. They are different historical layouts, not a controlled change of detection rate on one fixed layout.

For the exact Appendix A example:

```text
python examples/paper_toy.py --output outputs/paper_toy
```

The three routes `1→2→5`, `1→3→5`, `1→4→5` have probabilities 0.5, 0.3, 0.2 and prior entropy 1.029653 nats. At perfect detection, placing one sensor on links 2, 3 or 4 gives mean posterior entropies 0.336506, 0.418789 and 0.529251 nats, matching the manuscript's rounded values. Detection 0.75 is a clearly labeled exact extension; it is not presented as a separately reported paper result. The JSON includes observation probabilities and conditional posteriors, so their weighted mean can be checked directly.

For a reduced installation/search check only:

```text
python main.py run --config configs/demo.json --output outputs/quickcheck
```

That check uses 4 ODs, 64 search samples/OD, 256 final samples/OD and 8 layout evaluations. Its separate saved output remains at `results/demo/`. For a longer current-kernel search, `configs/sioux_reference.json` uses 102 ODs, 10,000 samples/OD, 50 initial plus 250 sequential evaluations, 200 Extra Trees estimators and a 2,500-candidate pool. It uses detection 0.75 and newly generated samples, so it is explicitly an extended current-kernel protocol, not the main table's perfect-detection ten-seed protocol. This full search has not been executed as part of release testing.

## Optional numerical analysis

```text
python main.py run --config configs/paper_sioux.json --output outputs/checked_paper --numerical-checks
```

The flag enables optional computation-time diagnostics and is off by default. Before each executed continuation-system solve, the observer receives the actual coefficient matrix from `LinearSolveManager`; the equation family identifies whether it is `I-Q` or `I-Q.T`. This is the continuation kernel, not the route-choice utility matrix. The run's JSON report covers executed prior-flow, segment, observation and capture systems; it does not claim coverage of route-model fitting or unexecuted branches.

The spectral check decomposes the nonnegative kernel into strongly connected components. Small blocks use `scipy.linalg.eigvals`; blocks larger than 48 states use `scipy.sparse.linalg.eigs(which='LM')` with an eigenpair residual check. Estimates near one receive dense verification. Conditioning uses LU and LAPACK `gecon(norm='I')`, with the infinity norm of the **actual** coefficient matrix, including its transpose when used by the solve. Dense condition checking is bounded to 4,096 states per actual system; a larger matrix is explicitly `unconfirmed` and stops rather than being silently skipped. This bound can be configured in the Python `NumericalDiagnostics` constructor after considering memory.

| Status | Behavior |
|---|---|
| `verified` | Spectral estimate is below one and reciprocal condition estimate is above the threshold; the ordinary residual-verified solve proceeds. This is a numerical check at the declared precision, not a formal proof. |
| `invalid` | The computed/verified spectral radius is at least one; stop and inspect connectivity, termination and the route-choice model. |
| `near_singular` | `rcond_inf <= 1e-10`; stop pending further precision/forward-error verification. A small residual alone does not establish forward accuracy. |
| `unconfirmed` | An estimate, kernel validation, or resource-bound check did not complete reliably; stop without declaring the model mathematically invalid. |
| `empty` | No nonempty system needs solving; not counted as a verified nonempty system. |

`numerical_diagnostics.json` records each actual coefficient's fingerprint, equation orientation, matrix/support context, dtype, methods, estimates, accepted-solve residuals and cache counts. It is also written on failure. Reuse requires matching matrix content, support/equation context, dtype and settings, not merely a layout name. No regularization, added exit probability, or parameter changes are performed. Existing structural support and positive-potential safeguards remain in the scientific kernels.

The checked small demo completed in the fresh requirements environment with the same final metrics as the ordinary demo. Tests cover a transient cycle, a closed cycle, near-singularity, estimator failure, transpose norms, cache invalidation, an empty support and the sparse-eigenvalue branch. Historical Shanghai diagnostic values in the response letter are archived evidence, not values produced anew by this small demo.

## Inspect the saved archive

| Directory | Included material | Status |
|---|---|---|
| `results/paper_sioux/` | Actual full-scale fixed-layout run, diagnostics, inputs and figures | Current release evaluator; one archived layout, not a new optimization or paper mean |
| `results/demo/` | Small installation/search check | Reduced test setting; not the paper example |
| `results/sioux/main/` | Compact saved metrics/layouts, saved protocol, selected final manuscript figures | Historical experiment archive; metrics were not recomputed during curation |
| `results/sioux/surface/` | Random/boundary surface tables and saved figure | Saved Sioux accuracy–coverage surface |
| `results/sioux/beta/` | Main-aligned run table, summary, config, figure | Behavioral-prior sensitivity with shared seeds |
| `results/sioux/od_prior/` | Main-aligned run table, summary, config, figure | OD-prior concentration experiment; uniform baseline shared with the main-aligned beta experiment |
| `results/sioux/scalability/` | Per-OD timing table and saved figure | Source table matches the final manuscript's reported timing scale |
| `results/shanghai/paper_archive/` | Compact comparison, 700-point surface table, selected figures and archived validation | Historical OD-weighted paper results |
| `results/shanghai/fixed_layout_replay/` | Three RLPRM layouts and their later absorbing-boundary metrics | Fixed-layout reevaluation; no new optimization |

`results/manifest.csv` records the source identity, source/output hashes, and curation role. Data copied unchanged retain their source SHA256. In `saved_runs.csv`, each row identifies its original JSON and SHA256. `saved_protocols.json` stores the run configurations; the key is the SHA256 of a canonical JSON serialization of the configuration.

The compact main table preserves all 1,104 saved JSON records found in the selected source collection. These include repeated conditions and exploratory settings, so the row count is not the number of independent final-paper comparisons. It is an archive index, not a newly aggregated scientific result. `execution_source_hash=not_recorded` reflects the limits of the original records. Per-iteration optimization histories are omitted from this curated package; original working files remain with the authors.

Redraw the selected beta/OD-prior charts from their saved summary tables:

```text
python main.py plot --input results --output outputs/paper_figures
```

This produces `beta_sensitivity.png/.pdf`, `od_prior_concentration.png/.pdf`, and `redraw_manifest.json`. The input must contain `sioux/beta/beta_reoptimization_summary.csv` and `sioux/od_prior/od_prior_concentration_summary.csv`. Means and standard deviations are read directly from these tables, without resampling, smoothing, or optimization. The figures are labeled as redraws of archived summaries.

## Data access and scope

The supplied Sioux Falls network, frozen transitions and simulation samples support the default fixed-layout evaluation of 102 OD pairs and 1,020,000 paths. The four-OD configuration is an optional search demo. See [data/README.md](../data/README.md) for schema and source terms.

Shanghai raw trajectories, maps requiring separate access, and fitted model checkpoints are not bundled. Saved Shanghai tables can be inspected without those inputs, but retraining or rerunning the complete Shanghai optimization requires a separately documented data/model release. The case uses a selected local subnetwork and 30 high-volume link-OD pairs with empirical weights, not all Shanghai OD pairs.

## What this release does not promise

- A new short demo does not replace full-run evidence or reproduce every paper figure.
- Later boundary/numerical changes are not retroactively attributed to old optimization runs.
- Having a saved result table is not the same as having every historical execution source.
- Frozen transition matrices permit fixed-model calculations, not re-estimation from raw trajectories.

The `plot` operation supports a completed current-format run and the two selected archived summary charts above. Other saved paper figures remain reference artifacts; this compact release does not advertise every legacy figure-generation script as independently runnable.
