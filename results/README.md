# Selected experiment data

`demo/` is the actual requirements-only release-test run: 4 ODs and 8 layout evaluations, with saved samples, metrics and figures. It is separate from the historical paper archive. Redraw it with `python main.py plot --input results/demo --output outputs/demo_redraw`.

Start with [the reproduction guide](../docs/reproduction.md). This directory is a curated saved-result archive, not the output directory for new runs.

`manifest.csv` records every selected data/result file's size, SHA256, original source identity, and version role. It also covers the small network and generated simulation assets under `data/`.

`sioux/main/saved_runs.csv` compacts the original JSONs into one table of saved metrics, sensor layouts, seeds, conditions and source hashes. It does not rerun the evaluator. `saved_protocols.json` preserves their shared configuration. Original source JSONs and detailed histories remain in the authors' working archive.

The main-aligned beta and OD-prior folders contain the final protocol variants. Older variants with different seed counts or budgets were not substituted for them. `scalability/scalability_results.csv` is the source matching the final paper's per-OD timing scale; the incompatible alternative `results2` is excluded.

Shanghai `paper_archive` retains the original OD-weighted results. `fixed_layout_replay` retains later evaluations of fixed layouts under an absorbing boundary; these are not newly optimized layouts. Read the metric scope before combining columns from different representations or versions.
