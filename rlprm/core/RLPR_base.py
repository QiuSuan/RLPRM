"""
RLPR_base.py

稀疏矩阵构造与常用线性系统封装（对齐论文符号）。
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np
from scipy import sparse


def _to_numpy(x: Any) -> np.ndarray:
    try:
        import torch

        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)


def build_I(n: int) -> sparse.csc_matrix:
    return sparse.identity(int(n), format="csc", dtype=np.float64)


def completion_support(K: Any, B: Any) -> np.ndarray:
    """Exact graph support of h=(I-K)^-1 B for a nonnegative transient K.

    A state has positive completion probability exactly when it can reach a
    state with positive immediate completion mass. Numerical LU values alone
    cannot identify structural zeros. No magnitude cutoff is used here.
    """
    graph = sparse.csc_matrix(K)
    rhs = _to_numpy(B).astype(np.float64, copy=False)
    vector = rhs.ndim == 1
    if vector:
        rhs = rhs[:, None]
    if graph.shape[0] != graph.shape[1] or rhs.ndim != 2 or rhs.shape[0] != graph.shape[0]:
        raise ValueError("Incompatible completion-kernel and RHS shapes")
    if not np.isfinite(graph.data).all() or not np.isfinite(rhs).all():
        raise ValueError("Completion kernel and RHS must be finite")
    if np.any(graph.data < 0) or np.any(rhs < 0):
        raise ValueError("Completion kernel and RHS must be nonnegative")
    graph.eliminate_zeros()
    support = np.zeros(rhs.shape, dtype=bool)
    for column in range(rhs.shape[1]):
        pending = list(np.flatnonzero(rhs[:, column] > 0))
        support[pending, column] = True
        while pending:
            target = pending.pop()
            predecessors = graph.indices[graph.indptr[target]:graph.indptr[target + 1]]
            for state in predecessors:
                if not support[state, column]:
                    support[state, column] = True
                    pending.append(int(state))
    return support[:, 0] if vector else support


def mask_unreachable_completion(K: Any, B: Any, H: Any, *, stats: Any = None) -> Tuple[np.ndarray, np.ndarray]:
    """Ground structural zeros and verify componentwise harmonic balance.

    Normwise residuals can miss a badly wrong but very small positive entry.
    Only defective columns are recomputed by a nonnegative Neumann series;
    normal LU columns retain their original solutions.
    """
    support = completion_support(K, B)
    solution = np.asarray(H, dtype=np.float64).reshape(support.shape).copy()
    if not np.isfinite(solution).all():
        raise np.linalg.LinAlgError("Completion solution contains nonfinite values")
    solution[~support] = 0.0
    matrix = sparse.csc_matrix(K)
    shape = support.shape
    hs = solution.reshape(matrix.shape[0], -1)
    active = support.reshape(hs.shape)
    rhs = _to_numpy(B).astype(np.float64, copy=False).reshape(hs.shape)

    def bad_columns(values):
        balance = matrix @ values + rhs
        relative = np.full_like(values, np.inf)
        np.divide(np.abs(balance - values), values, out=relative, where=values > 0)
        return np.any(active & ((values <= 0) | ~np.isfinite(relative) | (relative > 1e-10)), axis=0)

    bad = bad_columns(hs)
    if np.any(bad):
        if stats is not None:
            stats.nonnegative_recovery_calls += 1
            stats.nonnegative_recovery_columns += int(np.sum(bad))
        wanted = active[:, bad]
        partial = np.zeros_like(rhs[:, bad])
        term = rhs[:, bad].copy()
        for _ in range(10000):
            partial += term
            if not np.isfinite(partial).all():
                raise np.linalg.LinAlgError("Nonnegative harmonic recovery diverged")
            next_term = matrix @ term
            if not np.any(next_term) and np.any(wanted & (partial <= 0)):
                raise np.linalg.LinAlgError("Reachable completion probability underflowed in nonnegative recovery")
            if np.all(partial[wanted] > 0) and np.all(next_term[wanted] <= 1e-12 * partial[wanted]):
                hs[:, bad] = partial
                break
            term = next_term
        else:
            raise np.linalg.LinAlgError("Nonnegative harmonic recovery did not converge within 10000 terms")
    if np.any(bad_columns(hs)):
        raise np.linalg.LinAlgError("Completion probability failed componentwise harmonic balance after recovery")
    solution = hs.reshape(shape)
    return solution, support


def build_A_I_minus_DPi_T(P_sub: Any, one_minus_theta: Any) -> sparse.csc_matrix:
    """
    构造 A = I - (D P)^T，其中 D=diag(1-\\theta)（行缩放）。
    """
    P = _to_numpy(P_sub).astype(np.float64, copy=False)
    w = _to_numpy(one_minus_theta).astype(np.float64, copy=False)
    DP = P * w.reshape(-1, 1)
    A = build_I(P.shape[0]) - sparse.csc_matrix(DP.T)
    return A


def build_A_I_minus_PDj(P: Any, diag_A: Any) -> sparse.csc_matrix:
    """
    构造 A = I - P D，其中 D=diag(diag_A)（列缩放）。
    """
    Pn = _to_numpy(P).astype(np.float64, copy=False)
    d = _to_numpy(diag_A).astype(np.float64, copy=False)
    P_D = Pn * d.reshape(1, -1)
    A = build_I(Pn.shape[0]) - sparse.csc_matrix(P_D)
    return A


def build_A_I_minus_P_star_cols(P_sub: Any, one_minus_theta: Any) -> sparse.csc_matrix:
    """
    构造 A = I - P^*，其中 P^*_{ij}=P_{ij}(1-\\theta_j)（列缩放）。
    """
    P = _to_numpy(P_sub).astype(np.float64, copy=False)
    w = _to_numpy(one_minus_theta).astype(np.float64, copy=False)
    P_star = P * w.reshape(1, -1)
    A = build_I(P.shape[0]) - sparse.csc_matrix(P_star)
    return A


def solve_empty_observation_prob(
    P_sub: Any,
    one_minus_theta: Any,
    *,
    d: int,
    value_at_d: float,
) -> Tuple[sparse.csc_matrix, np.ndarray]:
    """
    解 u(i)=P(empty|start=i,d)：
    (I-P^*)u=0，并施加边界 u[d]=value_at_d。
    """
    P = _to_numpy(P_sub).astype(np.float64, copy=False)
    w = _to_numpy(one_minus_theta).astype(np.float64, copy=False)
    A = build_A_I_minus_P_star_cols(P, w).tolil()
    n = int(P.shape[0])
    rhs = np.zeros((n,), dtype=np.float64)
    dd = int(d)
    A[dd, :] = 0.0
    A[dd, dd] = 1.0
    rhs[dd] = float(value_at_d)
    return A.tocsc(), rhs

