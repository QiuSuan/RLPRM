# Data and sources

## Sioux Falls network

`sioux_falls/node.csv` and `link.csv` are the project's processed Sioux Falls inputs: 24 nodes and 76 directed physical links. They were copied unchanged into this candidate. Their hashes are recorded in `results/manifest.csv`.

The accompanying paper identifies [Transportation Networks for Research](https://github.com/bstabler/TransportationNetworks) as the benchmark source. Its current README states that datasets are provided for academic research and require acknowledgement of their source. These terms are separate from any license later chosen for the RLPRM code. The upstream project also credits the original data contributors. Source documentation checked on 2026-10-29; do not relabel the benchmark as author-owned unrestricted data.

| File | Fields used by the released loader |
|---|---|
| `node.csv` | Original `fid`, plotting coordinates `x`, `y`; original-coordinate columns are retained |
| `link.csv` | Original `fid`, endpoint nodes `O`, `D`, length and capacity; other original fields are retained |

The input CSV IDs are one-based. The loader converts node/link IDs to its zero-based model indices. Layout outputs use the internal physical-link indices. For the complete 76-link model, dummy index 76 denotes termination and is not a sensor location.

The model uses tabulated length, capacity divided by the network's maximum capacity, their interaction, and the documented U-turn penalty. The runtime configuration records the coefficients and OD/sample settings. The historical `od.csv` and `synthetic_data.csv` are not needed by the released loader and are not included merely because they were in the original directory.

## Frozen generated simulation

`sioux_falls/frozen/` contains a separate, previously validated full-size model-generated asset:

- `transition.npz`: destination-conditioned matrices, keys `d_<destination>`.
- `samples.npz`: generated route arrays, keys `<origin>_<destination>`.
- `metadata.json`: 102 OD pairs, coefficients, layout provenance, seed scheme, and schema notes.

The recorded construction uses uniform OD weights, coefficients `[-2, 2, 0]`, OD pairs whose shortest link-state hop distance is strictly greater than 6, and 10,000 sampled paths per OD. Seeds follow `19000 + OD_index`. The asset contains 1,020,000 generated paths and uses first-arrival destination absorption. Route arrays have time along rows and samples along columns; termination/padding uses dummy state 76. Trim at the first dummy rather than treating padding as a physical link.

These arrays are simulation outputs derived from the benchmark network. They are not observed vehicle trajectories. The default paper-scale fixed-layout example reads this complete frozen population and computes recoverability using the released evaluator. The optional small installation check generates its own reduced samples; neither workflow presents the frozen population as newly independent evidence.

## Shanghai case

No raw Shanghai trajectory CSV or trained checkpoint is included. The selected Shanghai results in `results/` are derived case-study outputs with separate historical/replay labels. Their source access and any broader redistribution must be documented independently; the code license cannot grant rights in unrelated real-trajectory inputs.

The selected case is a local Xuhui subnetwork with 30 high-volume link-OD pairs and an empirical OD prior. Those pairs are a study sample, not all Shanghai demand. The case does not provide complete ground truth for every unobserved real-world path.
