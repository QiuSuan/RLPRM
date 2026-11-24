# Metrics and model scope

The implementation evaluates recoverability conditional on a route-choice model, an OD-demand prior, and a sensor configuration. It does not estimate every source of uncertainty in real deployment.

## Quantities

| Quantity | Interpretation |
|---|---|
| NPRE | Normalized posterior route/OD uncertainty used by the evaluator; the posterior total is normalized by its corresponding prior total. Check the component fields and segment-term interpretation below. |
| PFCR | Probability of capturing a generated route under the stated sensing model and OD weights. The default includes the possibility of a detection at the origin. |
| ADR | Number of deployed physical-link sensors divided by the number of physical links. |
| Objective | For the released Sioux presets, `NPRE - PFCR + lambda_adr * ADR`, minimized under the stated sensor budget. |

Entropies use natural logarithms (nats). NPRE, PFCR, and ADR are dimensionless. Uniform OD weights are used only when explicitly specified or when the evaluator's default is selected; empirical weights must pass through the full calculation and sum to one.

## Worked example: from probabilities to normalized entropy

The paper's Appendix A uses three routes, `1→2→5`, `1→3→5`, and `1→4→5`, with prior probabilities `0.5, 0.3, 0.2`. The origin and destination are known in this example. Run `python examples/paper_toy.py --output outputs/paper_toy` to calculate the perfect-detection case and a 75% detection extension of the same example.

For a possible outcome with probability `p`, its information content is `-ln(p)`. Entropy averages that information over the probability distribution:

`H = -sum(p × ln(p))`.

Thus the prior entropy is `-(0.5 ln 0.5 + 0.3 ln 0.3 + 0.2 ln 0.2) = 1.029653` nats. A distribution concentrated on one route has entropy zero. Entropy describes uncertainty in the distribution; it is not a fraction of incorrectly reconstructed trips.

Place a sensor on link 2 with detection probability 0.75. Among 400 hypothetical trips, the expected route counts are 200, 120, and 80. Of the 200 upper-route trips, 150 are recorded and 50 are missed. The other two routes have no sensor, so the expected no-record counts are `50, 120, 80`, totaling 250. These are theoretical expected counts, not a newly measured dataset.

| Observation | Probability of observation | Posterior route probabilities | Posterior entropy (nats) |
|---|---:|---|---:|
| Link 2 recorded | 150/400 = 0.375 | 1, 0, 0 | 0 |
| No record | 250/400 = 0.625 | 0.20, 0.48, 0.32 | 1.038812 |

The no-record outcome alone is slightly more uncertain than the prior. This is possible for an individual observation; it is why a system-level measure averages over **all** possible observations:

`H_after = 0.375 × 0 + 0.625 × 1.038812 = 0.649257` nats.

Normalization compares this average with the uncertainty before observation:

`NPRE = H_after / H_before = 0.649257 / 1.029653 = 0.630559`.

Here about 63.1% of the initial entropy remains on average; this does **not** mean that 63.1% of routes were guessed incorrectly. PFCR is a separate quantity: the probability of at least one detection, `0.375` in this example. With a perfect sensor on link 2, the paper's example instead gives posterior mean entropy `0.336506` and NPRE `0.326815`.

## Why an analytical calculation can cover repeated paths

A small teaching model illustrates the calculation principle. At one transient state, continue around a loop with probability 0.5 or stop with probability 0.5. Zero loops, one loop, two loops, and so on have probabilities `1/2, 1/4, 1/8, …`. There are infinitely many finite histories when repetition is unrestricted, but their probability mass decreases.

The expected number of visits, including the initial visit, obeys `v = 1 + 0.5v`, so `v = 2`. Each visit makes a continue/stop decision with local entropy `g = -0.5 ln 0.5 - 0.5 ln 0.5 = ln 2`. The complete stopping-history entropy is therefore `v × g = 2 ln 2 = 1.386294` nats. This exact teaching calculation uses an explicit Markov history and includes the stopping outcome.

For multiple states and a row-oriented continuation kernel `Q`, the visit vector obeys `v = b + Q.T v`, or `(I-Q.T)v = b`, where `b` specifies the starting state. Expected local information contributions can then be weighted by these expected visits. The transient condition `rho(Q) < 1` ensures finite expected visits on the retained support. A finite graph need not have infinitely many simple paths: the unbounded-history example specifically allows repeated cycles without a length cap.

In RLPRM, the posterior segment process must first be conditioned on completing the segment consistently with the sensor records. Local uncertainty includes stopping versus continuing after a possible missed detection; taking entropy of the substochastic continuation rows alone would omit that contribution. The matrix solve and local entropy weights explain the analytical segment calculation, not an unconditional shortcut to complete physical-route entropy. The interpretation conditions below still apply.

The general problem also has uncertain origins and destinations. The decomposition separates posterior OD uncertainty from route uncertainty conditional on OD. The released evaluator combines a sampled OD-posterior term with the analytical segment-history term; the full recoverability calculation is hybrid rather than wholly analytical.

## What the route-entropy field means

The current analytical evaluator calculates an entropy term over detection-aligned segment histories. Legacy API field names such as `H_path_post` are retained for compatibility. They do not by themselves establish an unconditional equality to the entropy of physical link sequences.

The analytical segment expression equals physical-route entropy under the identification conditions in the accompanying paper. When detection alignment is ambiguous, a physical-route interpretation requires the corresponding correction or a stated approximation. The release demo reports the implemented segment-based quantity; it does not silently apply a separately estimated physical-route correction.

The OD-posterior term is sample-based. A small demo's sampling error and search budget differ from those of a full experiment, so its numbers are functional outputs rather than paper-reproduction targets.

## Observation and stopping conventions

The default observation is the raw ordered sensor-link sequence. Keeping the first-origin detection flag F in that observable supplies additional information and changes the conditional-entropy target. Internal branching over an unobserved flag does not make it observed.

Generated routes stop at their first arrival at the physical destination. The dummy state represents termination. Structural zero-probability events and extremely small positive-probability events are handled separately; numerical tolerances are not an instruction to discard rare but reachable events.

## Reading comparisons

Finite observed-path sets and the unrestricted recursive-logit representation have different support. A baseline's own metric and its reevaluation under another model must be labeled separately. The archived Shanghai comparison preserves these columns instead of merging them into one ranking.

Search results are best-found layouts under a particular configuration and budget. A saved result does not prove global optimality, and a model-generated route population is not complete real-world trajectory truth.

## Versioned saved results

The selected archive distinguishes historical paper experiments from later fixed-layout evaluations. The latter reuse existing layouts; they are not a new optimization. Some historical run records lack an execution-source hash. Their saved values and layouts are retained with file hashes, while exact bitwise reproduction of every old curve is not claimed.
