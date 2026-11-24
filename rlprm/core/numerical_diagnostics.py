"""Optional pre-solve checks of continuation kernels and actual coefficients.

These diagnostics never repair a kernel or alter a solution. A failed or
unconfirmed check stops evaluation; a small backward error alone does not
establish forward accuracy for an ill-conditioned system.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from copy import deepcopy

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigs


class NumericalCheckError(ValueError):
    """Evaluation cannot accept the current numerical diagnostic."""


def spectral_radius(kernel, *, dense_block_limit=48):
    """SCC decomposition, with residual-checked sparse eigenpairs for large SCCs."""
    q = sparse.csr_matrix(kernel)
    count, labels = connected_components(q > 0, directed=True, connection="strong")
    radius, maximum_residual = 0.0, 0.0
    methods = set()
    for label in range(count):
        indices = np.flatnonzero(labels == label)
        block = q[indices][:, indices]
        if len(indices) == 1:
            value = float(abs(block[0, 0]))
            methods.add("scalar SCC")
        elif len(indices) <= dense_block_limit:
            value = float(np.max(np.abs(linalg.eigvals(block.toarray(), check_finite=True))))
            methods.add("scipy.linalg.eigvals")
        else:
            values, vectors = eigs(block, k=1, which="LM", tol=1e-11,
                                   maxiter=5000, v0=np.ones(len(indices)))
            vector, eigenvalue = vectors[:, 0], values[0]
            norm = float(abs(block).sum(axis=1).max())
            residual = float(np.linalg.norm(block @ vector - eigenvalue * vector, np.inf)
                             / max((norm + abs(eigenvalue)) * np.linalg.norm(vector, np.inf),
                                   np.finfo(float).tiny))
            if not np.isfinite(residual) or residual > 1e-9:
                raise RuntimeError(f"Unreliable sparse eigenpair residual: {residual}")
            maximum_residual = max(maximum_residual, residual)
            value = float(abs(eigenvalue))
            methods.add("scipy.sparse.linalg.eigs(which=LM)")
            # Resolve the boundary with a dense calculation, within the caller's
            # explicit dense-size limit. Do not declare a failed estimate valid.
            if abs(value - 1.0) <= 1e-8:
                value = float(np.max(np.abs(linalg.eigvals(block.toarray(), check_finite=True))))
                methods.add("dense boundary verification")
        if not np.isfinite(value):
            raise RuntimeError("Nonfinite spectral-radius estimate")
        radius = max(radius, value)
    return radius, {"scc_count": int(count), "methods": sorted(methods),
                    "max_eigenpair_scaled_residual": maximum_residual}


class NumericalDiagnostics:
    """One run's content-addressed diagnostics; optional and off by default.

    The manager supplies the *actual* A. Its known equation family identifies
    whether I-A is Q or Q.T, avoiding the unrelated route-utility matrix M.
    Coefficient, dtype, support context and settings are all part of the key.
    """

    def __init__(self, *, rcond_threshold=1e-10, dense_limit=4096):
        self.rcond_threshold = float(rcond_threshold)
        self.dense_limit = int(dense_limit)
        if not 0 < self.rcond_threshold < 1 or self.dense_limit < 1:
            raise ValueError("Invalid numerical diagnostic settings")
        self.context = {}
        self.records = {}
        self.cache_hits = 0

    @staticmethod
    def _orientation(key):
        family = str(key[0]) if isinstance(key, tuple) else str(key)
        if family in ("prior", "q0", "seg", "skeleton"):
            return family, True
        if family in ("h_base", "pfcr") or family.startswith(("seg_Z_", "seg_Y_")):
            return ("seg_Z" if family.startswith("seg_Z_") else
                    "seg_Y" if family.startswith("seg_Y_") else family), False
        raise NumericalCheckError(f"No continuation-kernel equation registered for {key!r}")

    def check(self, matrix, key):
        a = sparse.csc_matrix(matrix).copy()
        a.sort_indices()
        family, transpose = self._orientation(key)
        metadata = {"equation_family": family, "solver_key": repr(key),
                    "context": deepcopy(self.context), "shape": list(a.shape), "dtype": str(a.dtype),
                    "coefficient": "I-Q.T" if transpose else "I-Q",
                    "support": "actual solver row/column order; no absorbing self-loop added",
                    "rcond_threshold": self.rcond_threshold, "dense_limit": self.dense_limit}
        digest = hashlib.sha256()
        digest.update(str((a.shape, str(a.dtype))).encode())
        for value in (a.data, a.indices, a.indptr):
            digest.update(value.tobytes())
        coefficient_hash = digest.hexdigest()
        digest.update(json.dumps(metadata, sort_keys=True).encode())
        identifier = digest.hexdigest()
        if identifier in self.records:
            self.cache_hits += 1
            record = self.records[identifier]
        else:
            record = dict(metadata, matrix_sha256=coefficient_hash, status="unconfirmed",
                          solve_count=0, max_scaled_residual=None)
            self.records[identifier] = record
            try:
                if a.shape[0] != a.shape[1] or not np.isfinite(a.data).all():
                    raise ValueError("Coefficient must be finite and square")
                n = a.shape[0]
                if n == 0:
                    record.update(status="empty", rho=None, rcond_inf=None)
                    return record
                if n > self.dense_limit:
                    raise ValueError(f"LAPACK condition check requires dense A; size {n} exceeds limit {self.dense_limit}")
                q = sparse.eye(n, format="csc") - a
                if transpose:
                    q = q.T.tocsc()
                # The released builders produce nonnegative kernels. Negative
                # entries are not silently clipped into a different model.
                if q.data.size and np.min(q.data) < 0:
                    raise ValueError("I-A is not a nonnegative continuation kernel")
                rho, details = spectral_radius(q)
                record.update(rho=rho, spectral=details,
                              zero_continuation_rows=int(np.count_nonzero(np.asarray(q.sum(axis=1)).ravel() == 0)))
                if rho >= 1.0:
                    record.update(status="invalid", reason="rho(Q) >= 1; check connectivity, termination and route-choice model")
                else:
                    dense = a.toarray().astype(np.float64)
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", linalg.LinAlgWarning)
                        lu, _ = linalg.lu_factor(dense, check_finite=True)
                    actual_norm = float(linalg.norm(dense, np.inf))
                    rcond, info = linalg.get_lapack_funcs("gecon", (dense,))(lu, actual_norm, norm="I")
                    if info != 0 or not np.isfinite(rcond) or rcond < 0:
                        raise RuntimeError(f"LAPACK gecon failed: info={info}, rcond={rcond}")
                    record.update(rcond_inf=float(rcond), coefficient_inf_norm=actual_norm,
                                  condition_method="LU + LAPACK gecon(norm=I), actual coefficient infinity norm",
                                  status="near_singular" if rcond <= self.rcond_threshold else "verified")
                    if record["status"] == "near_singular":
                        record["reason"] = "Further precision/forward-error verification required; result not accepted"
            except Exception as exc:
                record.update(status="unconfirmed", reason=f"{type(exc).__name__}: {exc}")
        if record["status"] not in ("verified", "empty"):
            raise NumericalCheckError(f"Numerical check {record['status']} for {key!r}: {record.get('reason', '')}")
        return record

    @staticmethod
    def solved(record, matrix, rhs, solution):
        if rhs.size == 0:
            return
        a_norm = float(np.max(np.asarray(abs(matrix).sum(axis=1))))
        x = np.asarray(solution).reshape(rhs.shape)
        numerator = np.max(np.abs(matrix @ x - rhs), axis=0)
        denominator = a_norm * np.max(np.abs(x), axis=0) + np.max(np.abs(rhs), axis=0)
        residual = float(np.max(np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)))
        record["solve_count"] += 1
        record["max_scaled_residual"] = max(record["max_scaled_residual"] or 0.0, residual)

    def report(self):
        records = list(self.records.values())
        return {"schema_version": 1, "enabled": True, "diagnostic_computation_dtype": "float64",
                "scope": "Actual continuation systems passed to LinearSolveManager during this run; excludes route-model training/utility solve and unexecuted branches.",
                "policy": "Stop invalid, near_singular or unconfirmed checks before solving; do not alter probabilities or regularize.",
                "cache_hits": self.cache_hits, "unique_checks": len(records),
                "statuses": {s: sum(r["status"] == s for r in records) for s in
                             ("verified", "invalid", "near_singular", "unconfirmed", "empty")},
                "systems": records}
