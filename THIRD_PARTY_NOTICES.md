# Third-party notices and license status

## RLPRM code

The authors have not yet selected the code license for this release candidate. No MIT, Apache, GPL, or other open-source license is implied. Preserve this status until the authors make the choice and add the corresponding `LICENSE` file.

## Transportation network inputs

The accompanying paper cites **Transportation Networks for Research Core Team, Transportation Networks for Research**, https://github.com/bstabler/TransportationNetworks, for benchmark networks.

The upstream README currently describes donated datasets for academic research and requires acknowledgement of their source. Consult the upstream dataset documentation and contributor credits as well as the repository-level notice. This is a separate data-use condition; a future RLPRM code license does not override it. The included Sioux Falls CSVs are processed project inputs, not a claim of ownership of the original network data.

## Numerical libraries and optimizer attribution

The code depends on PyTorch, NumPy, SciPy, pandas, NetworkX, scikit-learn, and Matplotlib. Their packages retain their own licenses and notices; they are installed through `requirements.txt` rather than vendored here.

The custom `rlprm/core/LBFGS.py` retains documentation crediting minFunc as an inspiration. Its exact upstream adaptation history and any required PyTorch/minFunc attribution must be confirmed before public licensing. This candidate does not assign a new license to an unidentified upstream contribution. Existing source credits should remain intact.

## Real-data derivatives

The Shanghai result tables and figures are derived research outputs. Raw trajectories and trained checkpoints are excluded. Any release of additional real-data/model assets requires its own source and access statement.

These notices record the provenance currently established for the candidate; they are not a legal opinion or a substitute for the authors' final license selection.
