"""
RLPR.py

基于稀疏求解器的 RLPR 实现（对齐 RLPR_new 语义）。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .LinearSolveManager import LinearSolveManager, SolveConfig
from .RLPR_base import build_A_I_minus_DPi_T, build_A_I_minus_PDj, mask_unreachable_completion


class RLPR:
    """
    - 使用 LinearSolveManager 统一求解
    - 默认 SciPy 稀疏后端
    """

    def __init__(
        self,
        model,
        detector_links: Sequence[int],
        detection_rate=0.8,
        *,
        solver_cfg: Optional[SolveConfig] = None,
        debugger=None,
    ) -> None:
        self.model = model
        self.graph = model.graph
        self.device = model.model.layers[-1].weight.device
        self.debugger = debugger

        self.L = len(self.graph.links)
        self.L_aug = self.L + 1

        self.detector_links = set(int(x) for x in detector_links)
        if isinstance(detection_rate, (float, int)):
            self.theta_map = {link: float(detection_rate) for link in detector_links}
        else:
            self.theta_map = {int(k): float(v) for k, v in detection_rate.items()}
        for link in self.detector_links:
            if link not in self.theta_map:
                self.theta_map[link] = 0.8

        self.theta_vec = torch.zeros(self.L_aug, device=self.device, dtype=torch.float64)
        for link, rate in self.theta_map.items():
            if int(link) < self.L:
                self.theta_vec[int(link)] = float(rate)
        self.one_minus_theta_vec = 1.0 - self.theta_vec

        self.manager = LinearSolveManager(cfg=solver_cfg)

        self._q0_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        self._h_cache: Dict[Tuple[int, int, bool], Tuple[torch.Tensor, torch.Tensor]] = {}

    def reset_cache(self) -> None:
        self._q0_cache.clear()
        self._h_cache.clear()
        self.manager.reset_cache()

    def _get_P_d(self, d: int) -> torch.Tensor:
        if d not in self.model.p:
            self.model._eval_prob_ds([int(d)])
        return self.model.p[int(d)]

    # -------------------- Algorithm 1 / CalcQ0 -------------------- #
    def calc_q0(self, l: int, d: int) -> torch.Tensor:
        key = (int(l), int(d))
        if key in self._q0_cache:
            return self._q0_cache[key]

        q_map = self.calc_q0_batch([int(l)], int(d))
        out = q_map[int(l)]
        self._q0_cache[key] = out
        return out

    def calc_q0_batch(self, ls: Sequence[int], d: int) -> Dict[int, torch.Tensor]:
        ls = [int(x) for x in ls]
        out: Dict[int, torch.Tensor] = {}
        if len(ls) == 0:
            return out

        P_d = self._get_P_d(d).to(dtype=torch.float64)
        P_sub = P_d[: self.L, : self.L].detach().cpu().numpy()
        survival_sub = self.one_minus_theta_vec[: self.L].detach().cpu().numpy()

        def A_builder():
            # A = I - (D P)^T
            return build_A_I_minus_DPi_T(P_sub, survival_sub)

        B = np.stack([P_sub[int(l), :] for l in ls], axis=0).T  # (L, K)
        X = self.manager.solve_batched(A_key=("q0", int(d)), A_builder=A_builder, B=B)
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        for idx, l in enumerate(ls):
            q0_sub = X[:, idx].reshape(-1)
            q0_full = torch.zeros(self.L_aug, device=self.device, dtype=torch.float64)
            q0_full[: self.L] = torch.from_numpy(q0_sub)
            q0_full[self.L] = 0.0
            out[int(l)] = q0_full
            self._q0_cache[(int(l), int(d))] = q0_full
        return out

    # -------------------- Algorithm 2 / ProbObs -------------------- #
    def prob_obs(self, l: int, d: int, s_suffix: List[int]) -> float:
        q0_l = self.calc_q0(l, d)
        if len(s_suffix) == 0:
            if int(l) == int(d):
                return 1.0
            return float((1.0 - self.theta_vec[d]) * q0_l[d])

        s1 = int(s_suffix[0])
        rest = [int(x) for x in s_suffix[1:]]
        return float(q0_l[s1] * self.theta_vec[s1] * self.prob_obs(s1, d, rest))

    # -------------------- Algorithm 3 / HatFlow -------------------- #
    def hat_flow(self, l: int, d: int, s_suffix: List[int]) -> torch.Tensor:
        """
        \\hat{f} = K_1 + K_2，其中
        K_1 = (b_l + q0_l \\odot (1-\\theta)) \\odot p_{nxt},
        K_2 = q0_l[s_1] \\theta_{s_1} \\hat{f}(s_1, d, s_{2:}).
        """
        q0_l = self.calc_q0(l, d)

        p_nxt = torch.zeros(self.L_aug, device=self.device, dtype=torch.float64)
        for i in range(self.L):
            p_nxt[i] = self.prob_obs(i, d, s_suffix)

        b_l = torch.zeros(self.L_aug, device=self.device, dtype=torch.float64)
        b_l[int(l)] = 1.0

        term_survive = q0_l * self.one_minus_theta_vec
        K1 = (b_l + term_survive) * p_nxt

        if len(s_suffix) == 0:
            return K1

        s1 = int(s_suffix[0])
        rest = [int(x) for x in s_suffix[1:]]
        K2 = q0_l[s1] * self.theta_vec[s1] * self.hat_flow(s1, d, rest)
        return K1 + K2

    def calc_posterior_link_flow(self, o: int, d: int, s_star: List[int]) -> torch.Tensor:
        likelihood = self.prob_obs(o, d, s_star)
        if likelihood <= 0:
            return torch.zeros(self.L, device=self.device, dtype=torch.float64)
        joint = self.hat_flow(o, d, s_star)
        return (joint / likelihood)[: self.L]

    # -------------------- Algorithm 4 / Doob h-transform -------------------- #
    def _calculate_h_and_b(self, d: int, tau: int, tau_is_observed: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (int(d), int(tau), bool(tau_is_observed))
        if key in self._h_cache:
            return self._h_cache[key]

        self.calc_h_batch(d=int(d), tau_items=[(int(tau), bool(tau_is_observed))])
        return self._h_cache[key]

    def calc_h_batch(self, d: int, tau_items: Sequence[Tuple[int, bool]]) -> None:
        """
        按 main.tex 的 harmonic function 公式批量解：
        (I - P^d D) H = [b_{tau1}, b_{tau2}, ...]
        其中 D = diag(1-\\theta)（到达 survive）。
        """
        d = int(d)
        req: List[Tuple[int, bool]] = []
        for tau, is_obs in tau_items:
            key = (int(d), int(tau), bool(is_obs))
            if key not in self._h_cache:
                req.append((int(tau), bool(is_obs)))
        if len(req) == 0:
            return

        P_d = self._get_P_d(d).to(dtype=torch.float64)
        # main.tex 公式在 real-links 子系统上定义，去掉 dummy 维度
        P_np = P_d[: self.L, : self.L].detach().cpu().numpy()
        diag_A = self.one_minus_theta_vec[: self.L].detach().cpu().numpy()

        def A_builder():
            # A = I - P^d D
            return build_A_I_minus_PDj(P_np, diag_A)

        B_cols: List[np.ndarray] = []
        valid_req: List[Tuple[int, bool]] = []
        for tau, is_obs in req:
            if tau < 0 or tau >= self.L:
                continue
            incentive_val = self.theta_vec[tau] if is_obs else (1.0 - self.theta_vec[tau])
            b = P_np[:, int(tau)] * float(incentive_val.item())
            B_cols.append(b.reshape(-1, 1))
            valid_req.append((int(tau), bool(is_obs)))

        if len(B_cols) == 0:
            return

        B = np.concatenate(B_cols, axis=1)
        H = self.manager.solve_batched(A_key=("h_base", int(d)), A_builder=A_builder, B=B)
        H = np.asarray(H)
        if H.ndim == 1:
            H = H.reshape(-1, 1)
        K = P_np * diag_A[None, :]
        H, _support = mask_unreachable_completion(K, B, H, stats=self.manager.stats)
        # Verify that exact structural grounding still solves the original system.
        H = self.manager._validate_solution(A_builder(), B, H)

        for col_idx, (tau, is_obs) in enumerate(valid_req):
            h_vec = H[:, col_idx]
            incentive_val = self.theta_vec[tau] if is_obs else (1.0 - self.theta_vec[tau])
            b = P_np[:, int(tau)] * float(incentive_val.item())
            # real-links 系统的解，补回 dummy=0
            h_full = torch.zeros(self.L_aug, device=self.device, dtype=torch.float64)
            h_full[: self.L] = torch.from_numpy(np.asarray(h_vec))
            b_full = torch.zeros(self.L_aug, device=self.device, dtype=torch.float64)
            b_full[: self.L] = torch.from_numpy(np.asarray(b))
            self._h_cache[(int(d), int(tau), bool(is_obs))] = (h_full, b_full)

    def sample_segment_parallel(
        self,
        start_nodes: torch.Tensor,
        target: int,
        d: int,
        tau_is_observed: bool,
        max_steps: int = 100,
    ) -> List[List[int]]:
        """
        段采样：使用 Doob h-transform 的转移核。
        """
        num_samples = start_nodes.shape[0]
        h, _b = self._calculate_h_and_b(d, target, tau_is_observed)

        P_d = self._get_P_d(d)
        D_vec = self.one_minus_theta_vec
        N = P_d * D_vec.unsqueeze(0) * h.unsqueeze(0)
        incentive_val = self.theta_vec[target] if tau_is_observed else (1.0 - self.theta_vec[target])
        col_tau = P_d[:, target] * (D_vec[target] * h[target] + incentive_val)
        N[:, target] = col_tau

        if torch.any(h[start_nodes] <= 0):
            raise ValueError(f"Cannot condition an unreachable segment: target={target}, destination={d}")

        curr = start_nodes.clone()
        finished = torch.zeros(num_samples, dtype=torch.bool, device=self.device)
        paths = [[] for _ in range(num_samples)]

        step = 0
        with torch.no_grad():
            while not finished.all() and step < int(max_steps):
                step += 1
                active = (~finished).nonzero(as_tuple=True)[0]
                if active.numel() == 0:
                    break

                numer = N[curr[active]]
                denom = h[curr[active]].unsqueeze(1)
                probs = numer / denom
                probs_sum = probs.sum(dim=1, keepdim=True)
                if not torch.isfinite(probs).all() or torch.any(probs < 0) or torch.any(torch.abs(probs_sum - 1) > 1e-8):
                    raise np.linalg.LinAlgError(f"Invalid conditioned segment probabilities: target={target}, destination={d}")
                probs = probs / probs_sum

                nxt = torch.multinomial(probs, 1).squeeze(1)
                for i, idx in enumerate(active.cpu().tolist()):
                    paths[idx].append(int(nxt[i].item()))
                    if nxt[i] == target:
                        term_survive = D_vec[target] * h[target]
                        term_incent = incentive_val
                        p_stop = term_incent / (term_survive + term_incent)
                        if torch.rand(1, device=self.device).item() < p_stop:
                            finished[idx] = True
                        else:
                            curr[idx] = nxt[i]
                    else:
                        curr[idx] = nxt[i]
        return paths

    def sample_full_paths_parallel(self, o: int, d: int, s_star: List[int], num_samples: int = 100) -> List[List[int]]:
        targets: List[int] = []
        target_types: List[bool] = []
        for s in s_star:
            targets.append(int(s))
            target_types.append(True)
        if not s_star or s_star[-1] != d:
            targets.append(int(d))
            target_types.append(False)

        all_paths = [[] for _ in range(int(num_samples))]
        curr_nodes = torch.full((int(num_samples),), int(o), dtype=torch.long, device=self.device)
        for i in range(int(num_samples)):
            all_paths[i].append(int(o))

        for tau, is_obs in zip(targets, target_types):
            seg_paths = self.sample_segment_parallel(curr_nodes, tau, d, is_obs)
            for i in range(int(num_samples)):
                all_paths[i].extend(seg_paths[i])
            curr_nodes[:] = int(tau)
        return all_paths

