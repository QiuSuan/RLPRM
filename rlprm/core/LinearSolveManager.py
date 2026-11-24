"""
LinearSolveManager.py

统一稀疏线性求解入口（带开关/缓存/计时）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np


@dataclass
class SolveConfig:
    # Optional run-owned observer; None preserves the original solve path.
    numerical_diagnostics: Any = field(default=None, repr=False)
    # 后端选择
    use_scipy: bool = True
    use_torch: bool = False

    # 优化开关
    use_factorization: bool = True
    use_batched_rhs: bool = True
    rhs_chunk_size: int = 32
    iterative_fallback: bool = True
    # Per-RHS normwise backward error: ||Ax-b||inf / (||A||inf ||x||inf + ||b||inf).
    residual_tolerance: float = 1e-10
    iterative_rtol: float = 1e-12
    iterative_atol: float = 1e-12
    iterative_maxiter: int = 500


@dataclass
class SolveStats:
    build_count: int = 0
    factor_count: int = 0
    solve_count: int = 0
    cache_hit: int = 0
    cache_miss: int = 0
    fallback_count: int = 0
    max_scaled_residual: float = 0.0
    nonnegative_recovery_calls: int = 0
    nonnegative_recovery_columns: int = 0

    def as_dict(self) -> Dict[str, float]:
        return {
            "build_count": float(self.build_count),
            "factor_count": float(self.factor_count),
            "solve_count": float(self.solve_count),
            "cache_hit": float(self.cache_hit),
            "cache_miss": float(self.cache_miss),
            "fallback_count": float(self.fallback_count),
            "max_scaled_residual": float(self.max_scaled_residual),
            "nonnegative_recovery_calls": float(self.nonnegative_recovery_calls),
            "nonnegative_recovery_columns": float(self.nonnegative_recovery_columns),
        }


class LinearSolveManager:
    """
    统一求解入口：
    - same A, many RHS：A_key 复用分解
    - 支持 RHS 批量解（可分块）
    - 可选迭代法作为回退
    """

    def __init__(self, cfg: Optional[SolveConfig] = None) -> None:
        self.cfg = cfg or SolveConfig()
        self.stats = SolveStats()
        self._fact_cache: Dict[Tuple[Any, str], Any] = {}
        if not np.isfinite(self.cfg.residual_tolerance) or self.cfg.residual_tolerance <= 0:
            raise ValueError("residual_tolerance must be finite and positive")

    # -------------------- 工具 -------------------- #
    @staticmethod
    def _to_numpy(x: Any) -> np.ndarray:
        try:
            import torch

            if torch.is_tensor(x):
                return x.detach().cpu().numpy()
        except Exception:
            pass
        return np.asarray(x)

    @staticmethod
    def _is_vector(x: np.ndarray) -> bool:
        return x.ndim == 1 or (x.ndim == 2 and x.shape[1] == 1)

    def _build_A(self, A_builder: Callable[[], Any]):
        from scipy import sparse

        A = A_builder()
        if sparse.issparse(A):
            A_sp = A.tocsc()
        else:
            A = self._to_numpy(A)
            A_sp = sparse.csc_matrix(A)
        self.stats.build_count += 1
        return A_sp

    def _factorize(self, A_sp, cache_key: Tuple[Any, str]):
        from scipy.sparse.linalg import splu

        lu = splu(A_sp)
        self.stats.factor_count += 1
        self._fact_cache[cache_key] = lu
        return lu

    def reset_cache(self) -> None:
        self._fact_cache.clear()

    def _validate_solution(self, A_sp, Bn: np.ndarray, X: Any) -> np.ndarray:
        """Reject nonfinite or inaccurate solutions, including cached LU results."""
        Xn = np.asarray(X, dtype=np.float64).reshape(Bn.shape)
        if not np.all(np.isfinite(Xn)):
            raise np.linalg.LinAlgError("Linear solution contains nonfinite values")
        residual = A_sp @ Xn - Bn
        a_norm = float(np.max(np.asarray(abs(A_sp).sum(axis=1)))) if A_sp.shape[0] else 0.0
        b_norm = np.max(np.abs(Bn), axis=0)
        x_norm = np.max(np.abs(Xn), axis=0)
        numerator = np.max(np.abs(residual), axis=0)
        denominator = a_norm * x_norm + b_norm
        if not np.all(np.isfinite(numerator)) or not np.all(np.isfinite(denominator)):
            raise np.linalg.LinAlgError("Residual verification overflowed or produced nonfinite values")
        scaled = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
        scaled[(denominator == 0) & (numerator != 0)] = np.inf
        if not np.all(np.isfinite(scaled)) or np.any(scaled > self.cfg.residual_tolerance):
            raise np.linalg.LinAlgError(
                f"Scaled infinity residual {float(np.max(scaled)):.6g} exceeds "
                f"{self.cfg.residual_tolerance:.6g}"
            )
        self.stats.max_scaled_residual = max(self.stats.max_scaled_residual, float(np.max(scaled)))
        return Xn

    def _solve_verified_gmres(self, A_sp, Bn: np.ndarray, gmres) -> np.ndarray:
        # SciPy >= 1.12 uses rtol; older versions expose tol. Inspect the public signature.
        import inspect

        relative_name = "rtol" if "rtol" in inspect.signature(gmres).parameters else "tol"
        kwargs = {relative_name: self.cfg.iterative_rtol,
                  "atol": self.cfg.iterative_atol, "maxiter": self.cfg.iterative_maxiter}
        columns = []
        for column in range(Bn.shape[1]):
            x, info = gmres(A_sp, Bn[:, column], **kwargs)
            if info != 0:
                raise np.linalg.LinAlgError(f"GMRES did not converge for RHS {column}; info={info}")
            columns.append(x)
        return self._validate_solution(A_sp, Bn, np.column_stack(columns))

    # -------------------- 求解接口 -------------------- #
    def solve(self, *, A_key: Any, A_builder: Callable[[], Any], b: Any) -> np.ndarray:
        B = self._to_numpy(b)
        if B.ndim == 1:
            return self.solve_batched(A_key=A_key, A_builder=A_builder, B=B)
        return self.solve_batched(A_key=A_key, A_builder=A_builder, B=B)

    def solve_batched(self, *, A_key: Any, A_builder: Callable[[], Any], B: Any) -> np.ndarray:
        if self.cfg.use_scipy:
            return self._solve_batched_scipy(A_key=A_key, A_builder=A_builder, B=B)
        return self._solve_batched_torch(A_key=A_key, A_builder=A_builder, B=B)

    # -------------------- SciPy 后端 -------------------- #
    def _solve_batched_scipy(self, *, A_key: Any, A_builder: Callable[[], Any], B: Any) -> np.ndarray:
        from scipy.sparse.linalg import spsolve, gmres

        Bn = self._to_numpy(B)
        if Bn.ndim == 1:
            Bn = Bn.reshape(-1, 1)

        A_sp = self._build_A(A_builder)
        if Bn.ndim != 2 or A_sp.shape[0] != A_sp.shape[1] or Bn.shape[0] != A_sp.shape[0]:
            raise ValueError(f"Incompatible linear-system shapes A={A_sp.shape}, B={Bn.shape}")
        if not np.all(np.isfinite(A_sp.data)) or not np.all(np.isfinite(Bn)):
            raise np.linalg.LinAlgError("Linear system contains nonfinite coefficients or RHS")
        diagnostic = (self.cfg.numerical_diagnostics.check(A_sp, A_key)
                      if self.cfg.numerical_diagnostics is not None else None)
        if Bn.size == 0:
            return np.asarray(Bn, dtype=np.float64).squeeze()
        cache_key = (A_key, "scipy")
        if diagnostic is not None:
            # The optional diagnostics must not reuse LU after A changes under
            # the same caller key, even when one RHS happens to mask the change.
            cache_key = (A_key, "scipy", diagnostic["matrix_sha256"])
        try:
            if self.cfg.use_factorization:
                if cache_key in self._fact_cache:
                    lu = self._fact_cache[cache_key]
                    self.stats.cache_hit += 1
                else:
                    self.stats.cache_miss += 1
                    lu = self._factorize(A_sp, cache_key)
                X = self._solve_with_lu(lu, Bn)
            else:
                X = self._solve_direct_or_iter(A_sp, Bn, spsolve, gmres)
            X = self._validate_solution(A_sp, Bn, X)
        except Exception as direct_error:
            self._fact_cache.pop(cache_key, None)
            if not self.cfg.iterative_fallback:
                raise np.linalg.LinAlgError(f"Direct solve failed for A_key={A_key!r}: {direct_error}") from direct_error
            self.stats.fallback_count += 1
            try:
                X = self._solve_verified_gmres(A_sp, Bn, gmres)
            except Exception as iterative_error:
                raise np.linalg.LinAlgError(
                    f"Direct and iterative solves failed for A_key={A_key!r}; "
                    f"direct: {direct_error}; iterative: {iterative_error}"
                ) from iterative_error
        self.stats.solve_count += 1
        if diagnostic is not None:
            self.cfg.numerical_diagnostics.solved(diagnostic, A_sp, Bn, X)
        return X.squeeze()

    def _solve_with_lu(self, lu, Bn: np.ndarray) -> np.ndarray:
        if self.cfg.use_batched_rhs and Bn.shape[1] > 1:
            return self._solve_batched_chunks(lambda b: lu.solve(b), Bn)
        return lu.solve(Bn)

    def _solve_direct_or_iter(self, A_sp, Bn: np.ndarray, spsolve, gmres) -> np.ndarray:
        if self.cfg.use_batched_rhs and Bn.shape[1] > 1:
            return self._solve_batched_chunks(lambda b: self._solve_single_rhs(A_sp, b, spsolve, gmres), Bn)
        return self._solve_single_rhs(A_sp, Bn, spsolve, gmres)

    def _solve_single_rhs(self, A_sp, Bn: np.ndarray, spsolve, gmres) -> np.ndarray:
        if Bn.ndim == 2 and Bn.shape[1] == 1:
            Bn = Bn[:, 0]
        return spsolve(A_sp, Bn)

    def _solve_batched_chunks(self, solver_fn: Callable[[np.ndarray], np.ndarray], Bn: np.ndarray) -> np.ndarray:
        chunk = max(1, int(self.cfg.rhs_chunk_size))
        cols = int(Bn.shape[1])
        out = []
        for start in range(0, cols, chunk):
            end = min(cols, start + chunk)
            out.append(solver_fn(Bn[:, start:end]))
        return np.column_stack(out)

    # -------------------- Torch 后端 -------------------- #
    def _solve_batched_torch(self, *, A_key: Any, A_builder: Callable[[], Any], B: Any) -> np.ndarray:
        import torch

        A = A_builder()
        if not torch.is_tensor(A):
            A = torch.tensor(self._to_numpy(A), dtype=torch.float64)
        Bn = B
        if not torch.is_tensor(Bn):
            Bn = torch.tensor(self._to_numpy(Bn), dtype=torch.float64)
        if Bn.ndim == 1:
            Bn = Bn.unsqueeze(1)
        from scipy import sparse
        A_sp = sparse.csc_matrix(self._to_numpy(A))
        diagnostic = (self.cfg.numerical_diagnostics.check(A_sp, A_key)
                      if self.cfg.numerical_diagnostics is not None else None)
        try:
            X = torch.linalg.solve(A, Bn)
            from scipy import sparse
            self._validate_solution(sparse.csc_matrix(self._to_numpy(A)), self._to_numpy(Bn), self._to_numpy(X))
        except Exception:
            if not self.cfg.iterative_fallback:
                raise
            # torch 迭代法不稳定时回退到 numpy
            X = torch.tensor(self._solve_batched_scipy(A_key=A_key, A_builder=A_builder, B=Bn), dtype=torch.float64)
        self.stats.solve_count += 1
        if diagnostic is not None:
            self.cfg.numerical_diagnostics.solved(diagnostic, A_sp, self._to_numpy(Bn), self._to_numpy(X))
        return X.detach().cpu().numpy().squeeze()

