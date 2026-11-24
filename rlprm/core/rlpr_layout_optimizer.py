"""
rlpr_layout_optimizer.py

混合-纯解析评估器 (Hybrid-Analytical Evaluator)
- H(OD | S): 保持基于采样的方法 (Hybrid)
- Segment T: analytical entropy of detection-aligned segment histories given OD
  and the initial-origin flag. The raw-label physical-route target requires
  T - Delta_tail + I(R; F | OD, S, xi); these corrections are not applied here.

此文件整合了原基类与混合评估器的功能，成为独立的自洽基类。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import sparse

from .LinearSolveManager import SolveConfig
from .RLPR_base import build_I, solve_empty_observation_prob, mask_unreachable_completion
from .RLPR import RLPR


@dataclass
class LayoutConfig:
    detectors: Sequence[int]
    detection_rates: Dict[int, float]


@dataclass
class EvalConfig:
    # 外层：先验路径样本（必须提供； 不再内部采样）
    # 约定：每个 OD 的路径列表长度建议一致（如 num_outer_samples）
    prior_seq_by_od: Optional[Dict[Tuple[int, int], np.ndarray]] = None
    prior_valid_by_od: Optional[Dict[Tuple[int, int], Dict[str, np.ndarray]]] = None
    prior_paths_by_od: Optional[Dict[Tuple[int, int], List[Tuple[int, ...]]]] = None
    num_outer_samples: int = 2000
    max_path_len: Optional[int] = None
    seed: Optional[int] = None

    # 观测集合截断：保留累计权重达到该阈值的观测子集（1.0=不截断）
    obs_truncation_mass: float = 1.0
    # OD 先验（若为空则默认均匀分布）
    od_probs: Optional[Dict[Tuple[int, int], float]] = None

    # 数值阈值
    denom_eps: float = 1e-30
    rowsum_eps: float = 1e-30

    # 求解器配置
    solver_cfg: SolveConfig = field(default_factory=SolveConfig)

    # PFCR 计算：是否在起点 O 也触发检测（默认 True，对齐 Tang/Castillo）
    pfcr_count_origin_detection: bool = True

    verbose: int = 1

    # raw preserves the original estimator. raw_with_first_flag changes only
    # its observation key; paired_common_support also removes OD-local support
    # differences and returns both entropies on one normalized joint table.
    # Retaining F conditions on ADDITIONAL observed information; it is not a
    # correction of the raw-label estimand used by NaiveRLLayoutOptimizer.
    # paired_common_support's ordinary fields select observed F; use its _raw
    # fields (or the default raw mode) for a raw-observation comparison.
    od_observation_mode: str = "raw"


def _vprint(cfg: EvalConfig, msg: str) -> None:
    if int(getattr(cfg, "verbose", 1) or 0) > 0:
        print(msg, flush=True)


def _row_entropy(p: np.ndarray, eps: float) -> float:
    p = np.clip(p, 0.0, None)
    return float(-(p * np.log(np.clip(p, eps, None))).sum())


def _validated_nonnegative(value: Any, *, context: str, atol: float = 1e-10) -> np.ndarray:
    """Clip only tiny roundoff below zero; invalid values must stop evaluation."""
    values = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise np.linalg.LinAlgError(f"{context}: nonfinite values")
    if np.any(values < -atol):
        raise np.linalg.LinAlgError(f"{context}: negative value {float(np.min(values)):.6g} below -{atol:g}")
    return np.maximum(values, 0.0)


def _xlogx(value: np.ndarray) -> np.ndarray:
    """x log(x), retaining every positive representable probability."""
    value = np.asarray(value, dtype=np.float64)
    out = np.zeros_like(value)
    positive = value > 0
    out[positive] = value[positive] * np.log(value[positive])
    return out


def normalize_od_probabilities(
    od_pairs: Sequence[Tuple[int, int]],
    od_probs: Optional[Dict[Tuple[int, int], float]],
    *,
    atol: float = 1e-12,
) -> Dict[Tuple[int, int], float]:
    """Return a validated OD prior, using a uniform prior only when omitted.

    Formal experiments pass an explicit empirical prior.  The strict key and
    sum checks prevent a silently missing OD or a second normalization stage
    from changing the population represented by the network-level metrics.
    """
    keys = [(int(o), int(d)) for o, d in od_pairs]
    if od_probs is None:
        mass = 1.0 / len(keys) if keys else 0.0
        return {od: mass for od in keys}

    parsed = {tuple(map(int, key)): float(value) for key, value in od_probs.items()}
    if set(parsed) != set(keys):
        missing = sorted(set(keys) - set(parsed))
        extra = sorted(set(parsed) - set(keys))
        raise ValueError(f"OD-prior keys do not match selected OD pairs; missing={missing}, extra={extra}")
    if any((not np.isfinite(value)) or value < 0.0 for value in parsed.values()):
        raise ValueError("OD-prior probabilities must be finite and non-negative")
    total = float(sum(parsed.values()))
    if abs(total - 1.0) >= float(atol):
        raise ValueError(f"OD-prior probabilities must sum to one within {atol:g}; got {total:.17g}")
    return {od: parsed[od] for od in keys}


def posterior_od_probabilities(
    prior: Dict[Tuple[int, int], float],
    likelihood: Dict[Tuple[int, int], float],
) -> Dict[Tuple[int, int], float]:
    """Compute P(OD | observation) from an explicit prior and likelihood."""
    joint = {
        od: float(prob) * max(0.0, float(likelihood.get(od, 0.0)))
        for od, prob in prior.items()
    }
    evidence = float(sum(joint.values()))
    if evidence <= 0.0:
        return {od: 0.0 for od in prior}
    return {od: value / evidence for od, value in joint.items()}


def od_entropy(od_probs: Dict[Tuple[int, int], float]) -> float:
    """Shannon entropy of an already validated OD prior, in nats."""
    return float(-sum(value * math.log(value) for value in od_probs.values() if value > 0.0))


def weighted_od_average(
    values: Dict[Tuple[int, int], float],
    od_probs: Dict[Tuple[int, int], float],
) -> float:
    """Aggregate one scalar per OD without introducing a uniform re-average."""
    if set(values) != set(od_probs):
        missing = sorted(set(od_probs) - set(values))
        extra = sorted(set(values) - set(od_probs))
        raise ValueError(f"OD-valued metric keys do not match the OD prior; missing={missing}, extra={extra}")
    return float(sum(float(od_probs[od]) * float(values[od]) for od in od_probs))


class RLPRLayoutOptimizer:
    """
    Optimizer:
    - Base Class functionality (PFCR, ADR, Utilities) integrated.
    - Uses Hybrid evaluation:
      - Returns the analytical segment-history term T; its physical-route
        interpretation requires the identification conditions in the paper.
      - Keeps H(OD | S) calculation based on sampling.
    """
    def __init__(self, model, od_pairs: Sequence[Tuple[int, int]]):
        self.model = model
        self.od_pairs: List[Tuple[int, int]] = [(int(o), int(d)) for o, d in od_pairs]
        self.L = int(len(model.graph.links))
        self._o_set_by_d: Dict[int, List[int]] = {}
        for o, d in self.od_pairs:
            self._o_set_by_d.setdefault(int(d), []).append(int(o))
        
        # Base Cache: d -> {"Pn": numpy_dense, "A_prior": csc_matrix}
        self._static_cache: Dict[int, Dict[str, Any]] = {}
        
        # Global Prior Entropy Cache: (o, d) -> float
        self._global_prior_entropy_cache: Optional[Dict[Tuple[int, int], float]] = None

        # Cache for Segment Entropy and Transition Probs (Hybrid specific)
        # key: (d, target_v) -> { "h": ndarray (L,), "z": ndarray (L,) }
        self._segment_cache: Optional[Dict[Tuple[int, int], Dict[str, np.ndarray]]] = None

    def reset_cache(self) -> None:
        self._segment_cache = None
        # Base class functionality might not need explicit reset if caches are managed per estimation
        # but _static_cache persists across estimations (as intended for optimization).

    def _ensure_transition(self) -> None:
        self.model._eval_p(ods=self.od_pairs, save_p=True)
        
        # 预计算并缓存静态矩阵 (P_d 结构和数值在 Layout 优化过程中通常不变)
        unique_destinations = set(int(d) for _, d in self.od_pairs)
        for d in unique_destinations:
            if d not in self._static_cache:
                P_d = self.model.p[int(d)]
                if isinstance(P_d, torch.Tensor):
                    # 1. 转为 Numpy 稠密矩阵 (用于 Segment Kernel 向量化计算)
                    Pn = P_d.to(dtype=torch.float64).detach().cpu().numpy()
                    
                    # 2. 预计算 Prior Entropy 所需的 A = (I - Q)^T
                    # Q 是前 L x L 部分
                    Q = Pn[:self.L, :self.L]
                    # 注意：build_I 返回的是 csc_matrix
                    I_mat = build_I(self.L)
                    Q_csc = sparse.csc_matrix(Q)
                    A_prior = (I_mat - Q_csc).transpose()
                    
                    self._static_cache[d] = {
                        "Pn": Pn,
                        "A_prior": A_prior
                    }

    @staticmethod
    def _sample_observation(
        full_path: Sequence[int],
        *,
        origin: int,
        det_set: set[int],
        det_rates: Dict[int, float],
        rng: np.random.Generator,
    ) -> Tuple[int, ...]:
        out: List[int] = []
        for idx, link in enumerate(full_path):
            link = int(link)
            if idx == 0 and link == int(origin):
                continue
            theta = float(det_rates.get(link, 0.0))
            if rng.random() < theta:
                out.append(link)
        return tuple(out)

    def _calc_prior_entropy(self, o: int, d: int, *, cfg: EvalConfig, rlpr: RLPR) -> float:
        """
        H_prior(o,d) = sum_i E[N_i] * H_row(P^d(i->.))
        其中 E[N] 由 (I-Q)^T v = e_o 得到（Q 为 real-links 子矩阵）
        """
        cache = self._static_cache.get(int(d))
        if cache is None:
            return 0.0
            
        A = cache["A_prior"]
        e = np.zeros((self.L,), dtype=np.float64)
        e[int(o)] = 1.0

        def A_builder():
            return A

        try:
            v = rlpr.manager.solve(A_key=("prior", int(d)), A_builder=A_builder, b=e)
        except Exception as exc:
            raise np.linalg.LinAlgError(f"Prior entropy solve failed for OD=({o}, {d})") from exc

        v = _validated_nonnegative(v, context=f"Prior flow OD=({o}, {d})")

        L_aug = self.L + 1
        Pn = cache["Pn"]
        P_row = np.clip(Pn[: self.L, : L_aug], 0.0, None)
        rowH = -(P_row * np.log(np.clip(P_row, float(cfg.denom_eps), None))).sum(axis=1)
        val = float(np.dot(v, rowH))
        return float(_validated_nonnegative(val, context=f"Prior entropy OD=({o}, {d})"))

    # ======================= 段核：对齐 RLPR 的 h-transform (基类方法) ======================= #
    @staticmethod
    def _kernel_key(d: int, target: int, is_obs: bool) -> Tuple[int, int, bool]:
        return (int(d), int(target), bool(is_obs))

    def _build_segment_kernel(
        self,
        *,
        rlpr: RLPR,
        d: int,
        target: int,
        target_is_observed: bool,
        cfg: EvalConfig,
    ) -> Dict[str, Any]:
        cache = self._static_cache.get(int(d))
        if cache is None:
            P_d = rlpr._get_P_d(int(d)).to(dtype=torch.float64)
            Pn = P_d.detach().cpu().numpy()
        else:
            Pn = cache["Pn"]

        L_aug = int(rlpr.L_aug)
        ABSORB = L_aug
        DEAD = L_aug + 1

        h, _b = rlpr._calculate_h_and_b(int(d), int(target), bool(target_is_observed))
        h = h.to(dtype=torch.float64).detach().cpu().numpy()
        D_vec = rlpr.one_minus_theta_vec.to(dtype=torch.float64).detach().cpu().numpy()

        incentive = rlpr.theta_vec[int(target)] if bool(target_is_observed) else (1.0 - rlpr.theta_vec[int(target)])
        incentive = float(incentive.item())

        h_j = h[:L_aug]
        D_j = D_vec[:L_aug]
        
        multiplier = D_j * h_j
        Pn_sub = Pn[:L_aug, :L_aug] 
        mass_matrix = Pn_sub * multiplier[None, :]
        
        t = int(target)
        abs_mass_vec = Pn_sub[:, t] * incentive
        
        mass_sum_vec = mass_matrix.sum(axis=1)
        total_vec = mass_sum_vec + abs_mass_vec
        
        probs_ext = np.zeros((L_aug, L_aug + 2), dtype=np.float64)
        rowH = np.zeros((L_aug,), dtype=np.float64)
        
        mask_h_ok = h_j > 0.0
        mask_total_ok = total_vec > 0.0
        valid_rows = mask_h_ok & mask_total_ok
        if np.any(mask_h_ok & ~mask_total_ok):
            raise np.linalg.LinAlgError(f"Reachable segment has zero completion mass: destination={d}, target={target}")
        if np.any(valid_rows):
            relative_error = np.abs(total_vec[valid_rows] - h_j[valid_rows]) / h_j[valid_rows]
            if not np.isfinite(relative_error).all() or np.any(relative_error > 1e-8):
                raise np.linalg.LinAlgError(f"Segment harmonic normalization failed: destination={d}, target={target}")
        
        if np.any(~valid_rows):
            probs_ext[~valid_rows, DEAD] = 1.0
            
        if np.any(valid_rows):
            inv_total = 1.0 / total_vec[valid_rows]
            probs_ext[valid_rows, :L_aug] = mass_matrix[valid_rows] * inv_total[:, None]
            probs_ext[valid_rows, ABSORB] = abs_mass_vec[valid_rows] * inv_total
            
            p_valid = probs_ext[valid_rows, :]
            p_clipped = np.clip(p_valid, float(cfg.denom_eps), None)
            ent_valid = -(p_valid * np.log(p_clipped)).sum(axis=1)
            rowH[valid_rows] = ent_valid

        Q = probs_ext[:, :L_aug]
        A = (build_I(L_aug) - sparse.csc_matrix(Q)).transpose()

        def A_builder():
            return A

        return {
            "L_aug": L_aug,
            "ABSORB": ABSORB,
            "DEAD": DEAD,
            "rowH": rowH,
            "A_key": ("seg", int(d), int(target), bool(target_is_observed)),
            "A_builder": A_builder,
        }

    def _segment_entropy(self, *, rlpr: RLPR, kernel: Dict[str, Any], start: int) -> float:
        L_aug = int(kernel["L_aug"])
        start = int(start)
        if start < 0 or start >= L_aug:
            return 0.0
        e = np.zeros((L_aug,), dtype=np.float64)
        e[start] = 1.0
        try:
            v = rlpr.manager.solve(A_key=kernel["A_key"], A_builder=kernel["A_builder"], b=e)
        except Exception as exc:
            raise np.linalg.LinAlgError(f"Segment entropy solve failed for key={kernel['A_key']!r}, start={start}") from exc
        v = _validated_nonnegative(v, context=f"Segment visits key={kernel['A_key']!r}, start={start}")
        val = float(np.dot(v, kernel["rowH"]))
        return float(_validated_nonnegative(val, context=f"Segment entropy key={kernel['A_key']!r}, start={start}"))

    def _posterior_entropy_for_obs(
        self,
        *,
        rlpr: RLPR,
        o: int,
        d: int,
        obs: Tuple[int, ...],
        cfg: EvalConfig,
        seg_entropy_cache: Optional[Dict[Tuple[Tuple[int, int, bool], int], float]] = None,
        kernel_cache: Optional[Dict[Tuple[int, int, bool], Dict[str, Any]]] = None,
    ) -> float:
        targets: List[int] = [int(x) for x in obs]
        target_is_obs: List[bool] = [True for _ in targets]
        if (len(targets) == 0) or (int(targets[-1]) != int(d)):
            targets.append(int(d))
            target_is_obs.append(False)

        if kernel_cache is None:
            if not hasattr(rlpr, "_seg_kernel_cache"):
                setattr(rlpr, "_seg_kernel_cache", {})
            kernel_cache = getattr(rlpr, "_seg_kernel_cache")

        total = 0.0
        start = int(o)
        for t, is_obs in zip(targets, target_is_obs):
            key = self._kernel_key(int(d), int(t), bool(is_obs))
            if seg_entropy_cache is not None:
                val = seg_entropy_cache.get((key, int(start)), None)
                if val is None:
                    val = 0.0
            else:
                kernel = kernel_cache.get(key)
                if kernel is None:
                    kernel = self._build_segment_kernel(
                        rlpr=rlpr,
                        d=int(d),
                        target=int(t),
                        target_is_observed=bool(is_obs),
                        cfg=cfg,
                    )
                    kernel_cache[key] = kernel
                val = float(self._segment_entropy(rlpr=rlpr, kernel=kernel, start=start))
            total += float(val)
            start = int(t)

        if not np.isfinite(total) or total < 0.0:
            return 0.0
        return float(total)

    def estimate_pfcr(self, *, layout: LayoutConfig, cfg: EvalConfig) -> Dict[str, Any]:
        self._ensure_transition()
        L = int(self.L)
        theta = np.zeros((L,), dtype=np.float64)
        for l, v in layout.detection_rates.items():
            ll = int(l)
            if 0 <= ll < L:
                theta[ll] = float(v)
        one_minus = 1.0 - theta

        rlpr = RLPR(self.model, detector_links=list(layout.detectors), detection_rate=layout.detection_rates, solver_cfg=cfg.solver_cfg)

        od_probs = normalize_od_probabilities(self.od_pairs, cfg.od_probs)
        per_od: List[Dict[str, Any]] = []
        vals: Dict[Tuple[int, int], float] = {}
        for o, d in self.od_pairs:
            P_d = self.model.p[int(d)].to(dtype=torch.float64)
            P_sub = P_d[:L, :L].detach().cpu().numpy()
            A, rhs = solve_empty_observation_prob(P_sub, one_minus, d=int(d), value_at_d=1.0)

            def A_builder():
                return A

            u = rlpr.manager.solve(A_key=("pfcr", int(d)), A_builder=A_builder, b=rhs)
            p_empty = float(u[int(o)])
            if bool(cfg.pfcr_count_origin_detection):
                theta_o = float(layout.detection_rates.get(int(o), 0.0))
                p_empty = p_empty * (1.0 - theta_o)
            pfcr = 1.0 - p_empty
            od = (int(o), int(d))
            vals[od] = float(pfcr)
            per_od.append(
                {
                    "od": od,
                    "od_probability": float(od_probs[od]),
                    "p_empty": float(p_empty),
                    "pfcr": float(pfcr),
                }
            )

        weighted_pfcr = weighted_od_average(vals, od_probs)
        out = {
            # Keep the legacy field name used by the SF pipeline; it now means
            # the network-level expectation under cfg.od_probs.
            "mean_pfcr": weighted_pfcr,
            "weighted_pfcr": weighted_pfcr,
            "per_od": per_od,
            "layout": asdict(layout),
        }
        rlpr.reset_cache()
        return out

    def estimate_adr(self, *, layout: LayoutConfig) -> Dict[str, Any]:
        adr = float(len(set(int(x) for x in layout.detectors)) / float(max(1, self.L)))
        return {"adr": float(adr), "layout": asdict(layout), "L": int(self.L)}

    # ======================= Hybrid-Analytical Specific Methods ======================= #

    def _precompute_segment_info(self, rlpr: RLPR, layout: LayoutConfig, cfg: EvalConfig):
        """
        Precompute Z (Transition Prob) and H (Segment Entropy) for all segments.
        Stores Z for Skeleton Matrix construction.
        """
        if self._segment_cache is not None:
            return

        segment_cache = {}

        unique_d = set(int(d) for _, d in self.od_pairs)
        S_set = set(int(x) for x in layout.detectors)
        
        theta_full = np.zeros(self.L, dtype=np.float64)
        for l, rate in layout.detection_rates.items():
            if 0 <= int(l) < self.L:
                theta_full[int(l)] = float(rate)

        for d in unique_d:
            targets = sorted(list(S_set.union({d})))
            
            cache = self._static_cache.get(d)
            if not cache: continue
            
            # Re-extract Q_csc if not present
            if "Q_csc" not in cache:
                Pn = cache["Pn"]
                Q = Pn[:self.L, :self.L]
                cache["Q_csc"] = sparse.csc_matrix(Q)
                
            P_full = cache["Q_csc"] # L x L
            
            # Local theta for this d: theta[d] = 1.0 (Absorption)
            theta_local = theta_full.copy()
            if 0 <= d < self.L:
                theta_local[d] = 1.0
            
            # M_vec = 1 - theta
            M_vec = 1.0 - theta_local
            Diag_M = sparse.diags(M_vec, format="csc")
            Q_safe = P_full.dot(Diag_M)
            
            # Build B_z (cols for each target v)
            num_targets = len(targets)
            B_z = np.zeros((self.L, num_targets), dtype=np.float64)
            
            for i, v in enumerate(targets):
                if 0 <= v < self.L:
                    incentive = theta_local[v]
                    if incentive > 0:
                        col = P_full[:, v].toarray().flatten()
                        B_z[:, i] = col * incentive
                        
            # Solve Z = (I - Q_safe)^-1 B_z
            I_mat = sparse.eye(self.L, format="csc")
            Sys_Mat = I_mat - Q_safe
            def Sys_Builder(): return Sys_Mat
            
            try:
                Z = rlpr.manager.solve_batched(
                    A_key=(f"seg_Z_{id(layout)}", d), 
                    A_builder=Sys_Builder, 
                    B=B_z
                )
            except Exception as exc:
                raise np.linalg.LinAlgError(f"Segment Z solve failed for destination={d}, detectors={list(layout.detectors)}") from exc
            
            Z = np.asarray(Z)
            if Z.ndim == 1:
                Z = Z.reshape(-1, 1)
                
            Z, support = mask_unreachable_completion(Q_safe, B_z, Z, stats=rlpr.manager.stats)
            Z = rlpr.manager._validate_solution(Sys_Mat, B_z, Z)
            
            # Compute RHS for Entropy (Y)
            B_y = np.zeros((self.L, num_targets), dtype=np.float64)
            Q_safe_dense = Q_safe.toarray()
            
            for i, v in enumerate(targets):
                z_vec = Z[:, i]
                b_vec = B_z[:, i]
                
                # W = Q_safe_ij * z_j
                W = Q_safe_dense * z_vec[None, :]
                # Equivalent z_i * H(continue/completion), avoiding cancellation
                # of nearly identical tiny z*log(z) terms.
                positive = z_vec > 0
                probabilities = np.zeros_like(W)
                stop = np.zeros_like(b_vec)
                probabilities[positive] = W[positive] / z_vec[positive, None]
                stop[positive] = b_vec[positive] / z_vec[positive]
                total = probabilities.sum(axis=1) + stop
                probabilities[positive] /= total[positive, None]
                stop[positive] /= total[positive]
                row_entropy = -_xlogx(probabilities).sum(axis=1) - _xlogx(stop)
                row_entropy = _validated_nonnegative(row_entropy, context=f"Segment event entropy destination={d}, target={v}")
                rhs_vec = z_vec * row_entropy
                B_y[:, i] = rhs_vec
                
            try:
                Y = rlpr.manager.solve_batched(
                    A_key=(f"seg_Y_{id(layout)}", d), 
                    A_builder=Sys_Builder, 
                    B=B_y
                )
            except Exception as exc:
                raise np.linalg.LinAlgError(f"Segment Y solve failed for destination={d}, detectors={list(layout.detectors)}") from exc
            
            Y = np.asarray(Y)
            if Y.ndim == 1:
                Y = Y.reshape(-1, 1)
            Y, _entropy_support = mask_unreachable_completion(Q_safe, B_y, Y, stats=rlpr.manager.stats)
            Y = rlpr.manager._validate_solution(Sys_Mat, B_y, Y)
            Y = _validated_nonnegative(Y, context=f"Segment Y destination={d}")
                
            # Store Z and h = Y / Z
            for i, v in enumerate(targets):
                z_vec = Z[:, i]
                y_vec = Y[:, i]
                
                h_vec = np.zeros_like(y_vec)
                valid = z_vec > 0
                h_vec[valid] = y_vec[valid] / z_vec[valid]
                h_vec = _validated_nonnegative(h_vec, context=f"Segment entropy destination={d}, target={v}")
                
                segment_cache[(d, int(v))] = {
                    "z": z_vec,
                    "h": h_vec
                }
        # A failed solve must not leave a partial cache that a retry treats as complete.
        self._segment_cache = segment_cache

    def _calc_analytical_path_entropy(self, rlpr: RLPR, layout: LayoutConfig, od_probs: Dict[Tuple[int, int], float]) -> float:
        """
        Calculate analytical segment-history term T using skeleton flow.

        For raw ordered labels and latent initial-origin flag F, physical-route
        entropy is T - H(A_tail | R, OD, S, F, xi) + I(R; F | OD, S, xi).
        This method preserves the existing estimator/API and does not apply
        these separately audited corrections or redefine the BO objective.
        """
        H_Path_post_given_OD_weighted = 0.0
        
        S_set = set(int(x) for x in layout.detectors)
        S_list = sorted(list(S_set))
        S_map = {idx: i for i, idx in enumerate(S_list)}
        num_sensors = len(S_list)
        
        theta_vec = np.zeros(self.L, dtype=np.float64)
        for l_idx, rate in layout.detection_rates.items():
            if 0 <= l_idx < self.L:
                theta_vec[l_idx] = rate

        unique_d = set(int(d) for _, d in self.od_pairs)
        
        for d in unique_d:
            targets = sorted(list(S_set.union({d})))
            
            # Iterate ODs for this d
            for o in self._o_set_by_d.get(d, []):
                od_pair = (o, d)
                if od_pair not in od_probs: continue
                prob_od = od_probs[od_pair]
                if prob_od <= 0: continue
                
                # Build Skeleton System
                theta_o = theta_vec[o] if o in S_set else 0.0
                
                # Init vector on S_list (num_sensors)
                init_flow = np.zeros(num_sensors, dtype=np.float64)
                
                # If O is detected (start of chain)
                if theta_o > 0:
                    o_idx = S_map[o]
                    init_flow[o_idx] = theta_o
                
                # Fill M_SS and Init_O
                M_SS = np.zeros((num_sensors, num_sensors), dtype=np.float64)
                Init_O = np.zeros(num_sensors, dtype=np.float64)
                
                # Fill Init_O (transition from O to S)
                for i, s in enumerate(S_list):
                    seg = self._segment_cache.get((d, s))
                    if seg is not None:
                        # Z[o] is P(next hit s | start o)
                        Init_O[i] = float(seg["z"][o])
                
                # If O is NOT detected, init flow comes from Init_O (distributed by 1-theta_o)
                if 1.0 - theta_o > 0:
                    init_flow += (1.0 - theta_o) * Init_O
                
                # Fill M_SS (transition between S)
                for i, u in enumerate(S_list):
                    for j, v in enumerate(S_list):
                        seg = self._segment_cache.get((d, v))
                        if seg is not None:
                            M_SS[i, j] = float(seg["z"][u])
                            
                # Solve (I - M_SS.T) N_S = init_flow
                I_sys = np.eye(num_sensors)
                A_sys = I_sys - M_SS.T
                
                try:
                    if num_sensors:
                        N_S = rlpr.manager.solve(
                            A_key=("skeleton", id(layout), d), A_builder=lambda: A_sys, b=init_flow
                        )
                        N_S = np.asarray(N_S).reshape(num_sensors)
                    else:
                        N_S = init_flow.copy()
                except Exception as exc:
                    raise np.linalg.LinAlgError(f"Skeleton flow solve failed for OD={od_pair}, detectors={S_list}") from exc
                N_S = _validated_nonnegative(N_S, context=f"Skeleton flow OD={od_pair}")
                
                # Calculate Entropy
                current_H_path = 0.0
                
                # 1. From O (Initial segment)
                # Contribution from O->v (if O not detected)
                if 1.0 - theta_o > 0:
                    weight_o = 1.0 - theta_o
                    for v in targets:
                        seg = self._segment_cache.get((d, v))
                        if seg is not None:
                            p = float(seg["z"][o])
                            h = float(seg["h"][o])
                            if p > 0:
                                current_H_path += weight_o * p * h
                                
                # 2. From S
                for i, u in enumerate(S_list):
                    n_val = N_S[i]
                    if n_val <= 1e-12: continue
                    
                    for v in targets:
                        seg = self._segment_cache.get((d, v))
                        if seg is not None:
                            p = float(seg["z"][u])
                            h = float(seg["h"][u])
                            if p > 0:
                                current_H_path += n_val * p * h
                                
                H_Path_post_given_OD_weighted += prob_od * current_H_path
                
        return H_Path_post_given_OD_weighted

    def estimate_expected_npre(self, *, layout: LayoutConfig, cfg: EvalConfig) -> Dict[str, Any]:
        """
        Modified estimate_expected_npre:
        - Keeps Sampling logic for H(OD|S)
        - Uses analytical segment-history T for the existing route-term keys.
          Those keys currently report T, not generally physical H(R|OD,S).
          The raw-label physical target additionally requires -Delta_tail+I;
          no automatic correction or objective change is made by this API.
        """
        mode = cfg.od_observation_mode
        if mode not in {"raw", "raw_with_first_flag", "paired_common_support"}:
            raise ValueError(f"Unknown od_observation_mode: {mode}")
        if mode == "paired_common_support" and float(cfg.obs_truncation_mass) != 1.0:
            raise ValueError("paired_common_support requires obs_truncation_mass=1; compare truncation separately")
        self._ensure_transition()

        rng = np.random.default_rng(cfg.seed)
        rlpr = RLPR(self.model, detector_links=list(layout.detectors), detection_rate=layout.detection_rates, solver_cfg=cfg.solver_cfg)
        
        # Precompute Analytical Segment Info
        self._precompute_segment_info(rlpr, layout, cfg)

        if mode != "raw":
            for od in self.od_pairs:
                seq = (cfg.prior_seq_by_od or {}).get(od)
                pack = (cfg.prior_valid_by_od or {}).get(od)
                if seq is not None:
                    if np.asarray(seq).ndim != 2 or np.asarray(seq).shape[1] == 0:
                        raise ValueError(f"Nonempty [time, sample] sequences required for OD={od}")
                elif pack is None or int(pack.get("num_samples", 0)) <= 0:
                    raise ValueError(f"Missing sampled observation support for OD={od}")
        if cfg.prior_seq_by_od is None and cfg.prior_paths_by_od is None and not (mode != "raw" and cfg.prior_valid_by_od is not None):
            raise ValueError("EvalConfig 必须提供 prior_seq_by_od 或 prior_paths_by_od（ 内部不再采样）。")

        det_rates = {int(k): float(v) for k, v in layout.detection_rates.items()}
        theta_vec = np.zeros((self.L + 1,), dtype=np.float64)
        for l, v in det_rates.items():
            if 0 <= int(l) < self.L:
                theta_vec[int(l)] = float(v)
        theta_vec[self.L] = 0.0

        # OD prior.  Formal Shanghai runs pass the empirical trajectory shares;
        # omission retains the legacy uniform behavior for regression tests.
        od_probs = normalize_od_probabilities(self.od_pairs, cfg.od_probs)

        H_od = od_entropy(od_probs)

        # Helper functions
        def _build_obs_groups_from_seq(seq: np.ndarray, origin: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            seq = np.asarray(seq, dtype=np.int64)
            if seq.size == 0: return np.zeros((0, 0), dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64)
            T, S = seq.shape
            if S <= 0: return np.zeros((0, 0), dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64)
            
            seq_T = np.ascontiguousarray(seq.T, dtype=np.int64)
            S, T = seq_T.shape
            dummy = int(self.L)
            
            is_dummy = (seq_T == dummy)
            has_dummy = is_dummy.any(axis=1)
            first_dummy = is_dummy.argmax(axis=1)
            cut = np.where(has_dummy, first_dummy, T)
            
            has_path = cut > 0
            origin_hit_flags = np.zeros(S, dtype=np.int64)
            
            if np.any(has_path):
                p_o = theta_vec[int(origin)]
                if p_o > 0.0:
                    hits = rng.random(np.sum(has_path)) < p_o
                    origin_hit_flags[has_path] = hits.astype(np.int64)

            col_indices = np.arange(T)
            valid = (col_indices > 0) & (col_indices < cut[:, None])

            if not valid.any():
                padded = np.full((S, 1), dummy, dtype=np.int64)
                padded[:, 0] = origin_hit_flags
                if not padded.flags['C_CONTIGUOUS']: padded = np.ascontiguousarray(padded)
                dtype_view = np.dtype((np.void, padded.dtype.itemsize * padded.shape[1]))
                padded_view = padded.view(dtype_view)
                _, idx, unique_counts = np.unique(padded_view, return_index=True, return_counts=True)
                unique_rows = padded[idx]
                valid_lens = np.zeros(len(unique_rows), dtype=np.int64)
                return unique_rows, unique_counts, valid_lens

            sample_idx, time_idx = np.nonzero(valid)
            links = seq_T[sample_idx, time_idx]
            cols = sample_idx

            p = theta_vec[links]
            active = p > 0.0
            
            if not np.any(active):
                padded = np.full((S, 1), dummy, dtype=np.int64)
                padded[:, 0] = origin_hit_flags
                if not padded.flags['C_CONTIGUOUS']: padded = np.ascontiguousarray(padded)
                dtype_view = np.dtype((np.void, padded.dtype.itemsize * padded.shape[1]))
                padded_view = padded.view(dtype_view)
                _, idx, unique_counts = np.unique(padded_view, return_index=True, return_counts=True)
                unique_rows = padded[idx]
                valid_lens = np.zeros(len(unique_rows), dtype=np.int64)
                return unique_rows, unique_counts, valid_lens

            links = links[active]
            cols = cols[active]
            p = p[active]

            hit = rng.random(links.size) < p
            hit_links = links[hit]
            hit_cols = cols[hit]

            counts = np.bincount(hit_cols, minlength=S)
            max_len = counts.max()
            
            padded = np.full((S, 1 + max_len), dummy, dtype=np.int64)
            padded[:, 0] = origin_hit_flags
            
            if max_len > 0:
                offsets = np.zeros(S + 1, dtype=np.int64)
                np.cumsum(counts, out=offsets[1:])
                row_starts = offsets[hit_cols]
                col_indices = np.arange(len(hit_links)) - row_starts
                padded[hit_cols, col_indices + 1] = hit_links

            if not padded.flags['C_CONTIGUOUS']: padded = np.ascontiguousarray(padded)
            dtype_view = np.dtype((np.void, padded.dtype.itemsize * padded.shape[1]))
            padded_view = padded.view(dtype_view)
            _, idx, unique_counts = np.unique(padded_view, return_index=True, return_counts=True)
            unique_rows = padded[idx]
            valid_lens = np.sum(unique_rows[:, 1:] != dummy, axis=1)
            
            return unique_rows, unique_counts, valid_lens

        def _build_obs_groups_from_valid(links, cols, *, num_samples):
             origin_hit_flags = np.zeros(num_samples, dtype=np.int64)
             p_o = theta_vec[int(o)] 
             if p_o > 0.0:
                hits = rng.random(num_samples) < p_o
                origin_hit_flags = hits.astype(np.int64)

             dummy_val = int(self.L)
             
             if links.size == 0 or not np.any(theta_vec[links] > 0):
                padded = np.full((num_samples, 1), dummy_val, dtype=np.int64)
                padded[:, 0] = origin_hit_flags
                if not padded.flags['C_CONTIGUOUS']: padded = np.ascontiguousarray(padded)
                dtype_view = np.dtype((np.void, padded.dtype.itemsize * padded.shape[1]))
                padded_view = padded.view(dtype_view)
                _, idx, unique_counts = np.unique(padded_view, return_index=True, return_counts=True)
                unique_rows = padded[idx]
                valid_lens = np.zeros(len(unique_rows), dtype=np.int64)
                return unique_rows, unique_counts, valid_lens

             p = theta_vec[links]
             active = p > 0.0
             links = links[active]
             cols = cols[active]
             p = p[active]
             
             hit = rng.random(links.size) < p
             hit_links = links[hit]
             hit_cols = cols[hit]
             
             counts = np.bincount(hit_cols, minlength=num_samples)
             max_len = counts.max()
             
             padded = np.full((num_samples, 1 + max_len), dummy_val, dtype=np.int64)
             padded[:, 0] = origin_hit_flags
             
             if max_len > 0:
                offsets = np.zeros(num_samples + 1, dtype=np.int64)
                np.cumsum(counts, out=offsets[1:])
                row_starts = offsets[hit_cols]
                col_indices = np.arange(len(hit_links)) - row_starts
                padded[hit_cols, col_indices + 1] = hit_links
                
             if not padded.flags['C_CONTIGUOUS']: padded = np.ascontiguousarray(padded)
             dtype_view = np.dtype((np.void, padded.dtype.itemsize * padded.shape[1]))
             padded_view = padded.view(dtype_view)
             _, idx, unique_counts = np.unique(padded_view, return_index=True, return_counts=True)
             unique_rows = padded[idx]
             valid_lens = np.sum(unique_rows[:, 1:] != dummy_val, axis=1)
             return unique_rows, unique_counts, valid_lens

        # Main Loop for Sampling S and H(OD|S)
        obs_joint: Dict[Any, Dict[Tuple[int, int], float]] = {}
        common_raw_support = set()
        support_diagnostics = []
        
        # Global Prior Entropy (Needed for Normalization denominator)
        if self._global_prior_entropy_cache is None:
            prior_entropy_cache = {}
            for d, o_list in self._o_set_by_d.items():
                if not o_list: continue
                d_int = int(d)
                cache = self._static_cache.get(d_int)
                if cache is None: continue
                
                A = cache["A_prior"]
                Pn = cache["Pn"]
                num_o = len(o_list)
                B = np.zeros((self.L, num_o), dtype=np.float64)
                for i, o_val in enumerate(o_list):
                    if 0 <= int(o_val) < self.L:
                        B[int(o_val), i] = 1.0
                
                def A_builder_prior(): return A
                try:
                    V = rlpr.manager.solve_batched(A_key=("prior", d_int), A_builder=A_builder_prior, B=B)
                except Exception as exc:
                    raise np.linalg.LinAlgError(f"Batched prior solve failed for destination={d_int}, origins={o_list}") from exc
                
                V = np.asarray(V)
                if V.ndim == 1: V = V.reshape(-1, 1)
                V = _validated_nonnegative(V, context=f"Batched prior flow destination={d_int}")
                
                L_aug = self.L + 1
                P_row = np.clip(Pn[: self.L, : L_aug], 0.0, None)
                rowH = -(P_row * np.log(np.clip(P_row, float(cfg.denom_eps), None))).sum(axis=1)
                entropies = rowH @ V
                
                for i, o_val in enumerate(o_list):
                    val = float(entropies[i])
                    val = float(_validated_nonnegative(val, context=f"Prior entropy OD=({o_val}, {d_int})"))
                    prior_entropy_cache[(int(o_val), d_int)] = val
            self._global_prior_entropy_cache = prior_entropy_cache
        
        prior_entropy_map = self._global_prior_entropy_cache
        H_path_prior = 0.0
        
        # Accumulate H_path_prior and Build obs_joint
        for od in self.od_pairs:
            o, d = int(od[0]), int(od[1])
            key = (int(o), int(d))
            
            # Sampling S
            if cfg.prior_seq_by_od is not None and key in cfg.prior_seq_by_od:
                seq = cfg.prior_seq_by_od.get(key)
                obs_rows, obs_counts, obs_lens = _build_obs_groups_from_seq(seq, origin=o)
            elif cfg.prior_valid_by_od is not None and key in cfg.prior_valid_by_od:
                valid_pack = cfg.prior_valid_by_od.get(key)
                links = np.asarray(valid_pack.get("links", np.array([], dtype=np.int64)), dtype=np.int64)
                cols = np.asarray(valid_pack.get("cols", np.array([], dtype=np.int64)), dtype=np.int64)
                num_samples = int(valid_pack.get("num_samples", 0) or 0)
                obs_rows, obs_counts, obs_lens = _build_obs_groups_from_valid(links, cols, num_samples=num_samples)
            else:
                continue

            # q0 cache update (needed for prob_obs)
            l_set: set[int] = set(self._o_set_by_d.get(int(d), []))
            if obs_rows.size > 0:
                valid_mask = obs_rows != self.L
                unique_links = np.unique(obs_rows[valid_mask])
                for l in unique_links: l_set.add(int(l))
            
            if l_set:
                need_ls = [l for l in l_set if (int(l), int(d)) not in rlpr._q0_cache]
                if need_ls: rlpr.calc_q0_batch(need_ls, int(d))

            num_uniq = int(len(obs_counts))
            s_raw_tuples = []
            s_star_tuples = []
            w_raw_list = []
            
            theta_o = float(det_rates.get(int(o), 0.0))
            
            if num_uniq > 0:
                for i in range(num_uniq):
                    is_origin_hit = (obs_rows[i, 0] == 1)
                    length = int(obs_lens[i])
                    row_slice = obs_rows[i, 1 : 1 + length]
                    s_star = tuple(int(x) for x in row_slice.tolist())
                    
                    if is_origin_hit:
                        s_raw = (int(o),) + s_star
                        prob_s_star = float(rlpr.prob_obs(int(o), int(d), list(s_star)))
                        w = theta_o * prob_s_star
                    else:
                        s_raw = s_star
                        prob_s_star = float(rlpr.prob_obs(int(o), int(d), list(s_star)))
                        w = (1.0 - theta_o) * prob_s_star
                    
                    common_raw_support.add(s_raw)
                    obs_key = s_raw if mode == "raw" else (s_raw, int(is_origin_hit))
                    s_raw_tuples.append(obs_key)
                    w_raw_list.append(max(0.0, w))

            w_raw_sum = float(sum(w_raw_list))
            discovered_mass = w_raw_sum
            if w_raw_sum <= 0.0:
                tot = float(np.sum(obs_counts)) if num_uniq > 0 else 1.0
                w_raw_list = [float(obs_counts[i]) / tot for i in range(num_uniq)]
                w_raw_sum = float(sum(w_raw_list))

            items_raw = []
            if w_raw_sum > 0.0:
                inv = 1.0 / float(w_raw_sum)
                for s_raw, w_val in zip(s_raw_tuples, w_raw_list):
                    if w_val > 0.0:
                        items_raw.append((s_raw, float(w_val) * inv))
            items_raw.sort(key=lambda x: x[1], reverse=True)

            trunc = float(cfg.obs_truncation_mass)
            trunc = 1.0 if trunc > 1.0 else (0.0 if trunc < 0.0 else trunc)
            kept_s_raw = []
            cum = 0.0
            for s_raw, w in items_raw:
                kept_s_raw.append((s_raw, float(w)))
                cum += float(w)
                if cum >= trunc: break
            
            kept_raw_sum = float(sum(w for _, w in kept_s_raw))
            support_diagnostics.append({"od": [o, d], "sampled_flag_support_size": num_uniq,
                "discovered_likelihood_mass": discovered_mass,
                "retained_fraction_of_discovered_mass": kept_raw_sum,
                "fallback_to_sample_counts": discovered_mass <= 0.0})
            if kept_raw_sum > 0.0:
                kept_s_raw = [(sr, w / kept_raw_sum) for sr, w in kept_s_raw]

            # Accumulate H_prior
            H_prior = prior_entropy_map.get((o, d), 0.0)
            od_prob = float(od_probs.get((o, d), 0.0))
            H_path_prior += od_prob * float(H_prior)
            
            # Update obs_joint for H(OD|S)
            for s_raw, w_raw in kept_s_raw:
                p_joint = od_prob * float(w_raw)
                if p_joint > 0.0:
                    obs_joint.setdefault(s_raw, {})[(o, d)] = obs_joint.get(s_raw, {}).get((o, d), 0.0) + p_joint
            
            # NOTE: We skip per-observation H_post calculation here!
            
        paired = {}
        if mode == "paired_common_support":
            obs_joint, paired = self._paired_od_observations(
                rlpr, common_raw_support, od_probs, det_rates)

        # H(OD | S, xi)
        H_od_post = 0.0
        for obs, od_map in obs_joint.items():
            p_s = float(sum(od_map.values()))
            if p_s <= 0.0: continue
            likelihood = {
                od: (float(od_map.get(od, 0.0)) / prob if prob > 0.0 else 0.0)
                for od, prob in od_probs.items()
            }
            posterior = posterior_od_probabilities(od_probs, likelihood)
            H_od_post += p_s * (
                -sum(value * math.log(value) for value in posterior.values() if value > 0.0)
            )

        # Existing route-term key contains analytical segment T. Physical raw-S
        # route entropy additionally needs the separately audited -Delta_tail+I.
        H_path_post_analytical = self._calc_analytical_path_entropy(rlpr, layout, od_probs)

        H_prior_total = float(H_od + H_path_prior)
        H_post_total = float(H_od_post + H_path_post_analytical)
        
        H_norm_total = float(H_post_total / H_prior_total) if H_prior_total > 0 else 0.0
        H_norm_od = float(H_od_post / H_od) if H_od > 0 else 0.0
        H_norm_path = float(H_path_post_analytical / H_path_prior) if H_path_prior > 0 else 0.0

        out = {
            "mean_H_norm": float(H_norm_total),
            "H_od": float(H_od),
            "H_od_post": float(H_od_post),
            "H_path_prior": float(H_path_prior),
            "H_path_post": float(H_path_post_analytical), # Analytical
            "H_prior_total": float(H_prior_total),
            "H_post_total": float(H_post_total),
            "H_norm_total": float(H_norm_total),
            "H_norm_od": float(H_norm_od),
            "H_norm_path": float(H_norm_path),
            "layout": asdict(layout)
        }
        if mode != "raw":
            out.update(od_observation_mode=mode, od_local_support=support_diagnostics)
            out.update(paired)
            if paired:
                out["H_post_total_raw"] = paired["H_od_post_raw"] + H_path_post_analytical
                out["H_post_total_first_flag"] = H_post_total
                out["H_norm_total_raw"] = out["H_post_total_raw"] / H_prior_total if H_prior_total > 0 else 0.0
                out["H_norm_total_first_flag"] = H_norm_total
        
        self.reset_cache()
        rlpr.reset_cache()
        return out

    def _paired_od_observations(self, rlpr, raw_support, od_probs, det_rates):
        """Evaluate all candidate ODs on an F-closed common raw-label support.

        Likelihood mass is measured BEFORE per-OD normalization. Thus this is
        exact only at full support; otherwise both entropies refer to the same
        support-conditioned likelihoods with the original OD prior retained.
        No true OD, path, or detection alignment is included in the key.
        """
        support = [(raw, flag) for raw in sorted(raw_support)
                   for flag in ((0, 1) if raw else (0,))]
        joint = {}
        coverage = []
        for (o, d), prior in od_probs.items():
            theta = float(det_rates.get(o, 0.0))
            # Batched prewarming avoids one linear solve per observation label.
            links = {o}
            links.update(x for raw in raw_support for x in raw)
            missing = sorted(l for l in links if (l, d) not in rlpr._q0_cache)
            if missing:
                rlpr.calc_q0_batch(missing, d)
            values = []
            for raw, flag in support:
                if flag:
                    value = theta * rlpr.prob_obs(o, d, list(raw[1:])) if raw[0] == o and theta > 0 else 0.0
                else:
                    value = (1.0 - theta) * rlpr.prob_obs(o, d, list(raw)) if theta < 1 else 0.0
                value = float(_validated_nonnegative(value, context=f"Observation likelihood OD={(o, d)}"))
                values.append(value)
            mass = float(sum(values))
            if mass > 1.0 + 1e-8 or (prior > 0 and mass <= 0):
                raise ValueError(f"Invalid common-support likelihood mass {mass} for OD={(o, d)}")
            coverage.append({"od": [o, d], "mass": mass, "omitted_mass": max(0.0, 1.0 - mass)})
            if mass > 0:
                for obs, value in zip(support, values):
                    if value > 0 and prior > 0:
                        joint.setdefault(obs, {})[(o, d)] = prior * value / mass
        collapsed = {}
        for (raw, flag), od_map in joint.items():
            row = collapsed.setdefault(raw, {})
            for od, value in od_map.items():
                row[od] = row.get(od, 0.0) + value
        def conditional_entropy(table):
            result = 0.0
            for row in table.values():
                mass = sum(row.values())
                result -= sum(v * math.log(v / mass) for v in row.values() if v > 0)
            return float(result)
        h_raw = conditional_entropy(collapsed)
        h_flag = conditional_entropy(joint)
        return joint, {"H_od_post_raw": h_raw, "H_od_post_first_flag": h_flag,
            "I_od_first_flag_given_raw": h_raw - h_flag,
            "common_support_raw_size": len(raw_support),
            "common_support_flag_size": len(support),
            "common_support_coverage": coverage,
            "common_support_weighted_omitted_mass": sum(od_probs[tuple(r["od"])] * r["omitted_mass"] for r in coverage),
            "common_support_min_mass": min((r["mass"] for r in coverage if od_probs[tuple(r["od"])] > 0), default=0.0)}
