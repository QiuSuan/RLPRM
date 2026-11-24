"""
naive_rl_layout_optimizer.py

Naive sampling-based estimator for entropy metrics using RL path sampling.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class LayoutConfig:
    detectors: Sequence[int]
    detection_rates: Dict[int, float]


@dataclass
class EvalConfig:
    num_samples: int = 1000
    max_path_len: Optional[int] = None
    seed: Optional[int] = None
    exclude_origin: bool = False
    # Optional OD prior; if None, use uniform over provided od_pairs
    od_probs: Optional[Dict[Tuple[int, int], float]] = None
    # Optional pre-sampled paths as NumPy array (S, T) or (T, S)
    # Map: (o, d) -> np.ndarray
    prior_seq_by_od: Optional[Dict[Tuple[int, int], np.ndarray]] = None
    verbose: int = 1


def _vprint(cfg: EvalConfig, msg: str) -> None:
    if int(getattr(cfg, "verbose", 1) or 0) > 0:
        print(msg, flush=True)


def _safe_log(x: float, eps: float = 1e-30) -> float:
    if x <= 0:
        return math.log(eps)
    return math.log(x)


class NaiveRLLayoutOptimizer:
    """
    Naive sampling-based estimator following main.tex Section 3.2.
    Enhanced with vectorized observation sampling for efficiency.
    """

    def __init__(self, model, od_pairs: Sequence[Tuple[int, int]]) -> None:
        self.model = model
        self.od_pairs: List[Tuple[int, int]] = [(int(o), int(d)) for o, d in od_pairs]
        self.L = int(len(model.graph.links))

    # -------------------- Sampling helpers -------------------- #
    def _vectorized_sample_obs(
        self,
        seq: np.ndarray, # (T, S)
        theta_vec: np.ndarray,
        rng: np.random.Generator,
        exclude_origin: bool,
        origin: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform vectorized observation sampling.
        Returns:
            obs_rows: (S, MaxObsLen) padded with self.L
            obs_lens: (S,) actual length of observations
        """
        if seq.size == 0:
            return np.zeros((0, 0), dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        
        T, S = seq.shape
        if S == 0:
             return np.zeros((0, 0), dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        dummy = int(self.L)
        
        # Determine valid mask for paths (before dummy)
        # Note: seq is (T, S), so column-major conceptually for paths
        is_dummy = seq == dummy
        has_dummy = is_dummy.any(axis=0)
        first_dummy = is_dummy.argmax(axis=0)
        cut = np.where(has_dummy, first_dummy, T)
        
        rows = np.arange(T)[:, None]
        valid = (rows < cut) # (T, S)
        
        if exclude_origin:
             # Exclude origin at step 0 if present
             # We assume the first row corresponds to the origin step
             is_origin = (rows == 0)
             valid = valid & (~is_origin)

        seq_f = seq.reshape(-1, order="F")
        valid_f = valid.reshape(-1, order="F")
        
        if not np.any(valid_f):
             # All empty observations
             return np.full((S, 0), dummy, dtype=np.int64), np.arange(S), np.zeros(S, dtype=np.int64)

        col_id = np.repeat(np.arange(S), T)
        links = seq_f[valid_f]
        cols = col_id[valid_f]

        # Filter by detection probability
        p = theta_vec[links]
        
        # Bernoulli sampling
        hit = rng.random(links.size) < p
        hit_links = links[hit]
        hit_cols = cols[hit]

        # Construct padded matrix
        counts = np.bincount(hit_cols, minlength=S)
        max_len = counts.max()
        
        if max_len == 0:
            return np.full((S, 0), dummy, dtype=np.int64), np.arange(S), np.zeros(S, dtype=np.int64)

        obs_padded = np.full((S, max_len), dummy, dtype=np.int64)
        
        offsets = np.zeros(S + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        
        row_starts = offsets[hit_cols]
        col_indices = np.arange(len(hit_links)) - row_starts
        obs_padded[hit_cols, col_indices] = hit_links
        
        return obs_padded, np.arange(S), counts

    @staticmethod
    def _hash_rows(arr: np.ndarray, dummy: int) -> np.ndarray:
        """
        Convert rows to unique hash/view for fast counting.
        Using void view trick.
        """
        if arr.shape[0] == 0:
             return np.zeros(0, dtype=np.int64)
        if arr.shape[1] == 0:
             # All rows are empty, so they are all identical.
             # Return a dummy array of zeros of length S.
             return np.zeros(arr.shape[0], dtype=np.int64)
             
        if not arr.flags['C_CONTIGUOUS']:
            arr = np.ascontiguousarray(arr)
        dtype_view = np.dtype((np.void, arr.dtype.itemsize * arr.shape[1]))
        view = arr.view(dtype_view).ravel()
        return view

    # -------------------- Main API -------------------- #
    def estimate(self, *, layout: LayoutConfig, cfg: EvalConfig) -> Dict[str, Any]:
        num_samples = int(cfg.num_samples)
        det_set = set(int(x) for x in layout.detectors)
        
        # Prepare theta_vec for vectorization
        theta_vec = np.zeros(self.L + 1, dtype=np.float64)
        for l, v in layout.detection_rates.items():
            if 0 <= int(l) < self.L:
                theta_vec[int(l)] = float(v)
        
        # OD prior
        if cfg.od_probs:
            od_probs = {tuple(map(int, k)): float(v) for k, v in cfg.od_probs.items()}
            prob_sum = sum(od_probs.values())
            if prob_sum > 0:
                od_probs = {k: v / prob_sum for k, v in od_probs.items()}
        else:
            m = len(self.od_pairs)
            od_probs = {od: (1.0 / m if m > 0 else 0.0) for od in self.od_pairs}

        H_od = -sum(p * _safe_log(p) for p in od_probs.values() if p > 0.0)

        per_od: List[Dict[str, Any]] = []
        H_path_prior = 0.0
        H_path_post = 0.0
        pfcr_sum = 0.0

        # Collect P(s | od) for H(OD | S, xi)
        # We need a global ID for observations to match across ODs.
        # Strategy: Store counts keyed by (void_view_bytes) or tuple.
        # Since void views are memory buffers, we can convert to bytes for dict keys.
        p_s_given_od: Dict[Tuple[int, int], Dict[bytes, float]] = {}

        _vprint(cfg, f"[naive] start | num_od={len(self.od_pairs)} | samples_per_od={num_samples}")
        
        dummy = int(self.L)

        for idx, od in enumerate(self.od_pairs):
            o, d = int(od[0]), int(od[1])
            od_prob = float(od_probs.get((o, d), 0.0))
            seed_base = int(cfg.seed or 0) + 10007 * (idx + 1)
            rng = np.random.default_rng(seed_base + 77)

            # 1. Sample paths (or use prior)
            if cfg.prior_seq_by_od is None or (o, d) not in cfg.prior_seq_by_od:
                raise ValueError(f"EvalConfig 必须提供 prior_seq_by_od 且包含 OD={(o, d)}")

            seq = cfg.prior_seq_by_od[(o, d)]
            
            # Ensure seq is (T, S)
            if seq.ndim != 2:
                 # Try transpose if shape matches
                 if seq.shape[0] == num_samples:
                      seq = seq.T
            
            # Slice to num_samples if needed
            if seq.shape[1] > num_samples:
                seq = seq[:, :num_samples]
            
            T, S = seq.shape
            
            if S == 0:
                per_od.append({
                    "od": (o, d), "H_path_prior": 0.0, "H_path_post": 0.0, "pfcr": 0.0,
                    "num_samples": 0, "num_unique_paths": 0, "num_unique_obs": 0,
                })
                continue

            # 2. Sample observations (Vectorized)
            obs_rows, _, obs_lens = self._vectorized_sample_obs(
                seq, theta_vec, rng, exclude_origin=bool(cfg.exclude_origin), origin=o
            )

            # 3. Count pairs (Vectorized)
            
            # Prepare Path Matrix (Transposed from seq (T, S) -> (S, T))
            # And we need to ensure paths are padded properly for void view unique
            path_rows = seq.T.copy()
            # Note: seq might contain dummy values already, assume it's well-formed
            
            # Unique Views
            path_view = self._hash_rows(path_rows, dummy)
            obs_view = self._hash_rows(obs_rows, dummy)
            
            # We need to count:
            # P(r) -> unique(path_view) counts
            # P(s) -> unique(obs_view) counts
            # P(r, s) -> unique((path_view, obs_view)) counts
            
            # Since void views are opaque, we can map them to integer IDs using np.unique(return_inverse=True)
            _, path_ids = np.unique(path_view, return_inverse=True)
            _, obs_ids = np.unique(obs_view, return_inverse=True)
            
            # Combine IDs for Joint P(r, s)
            # Standard trick: joint_id = path_id * (max_obs_id + 1) + obs_id
            # But path_ids and obs_ids are 0..N, so we can stack them
            joint_stack = np.stack([path_ids, obs_ids], axis=1) # (S, 2)
            # Use void view again on the integer pairs
            dtype_joint = np.dtype((np.void, joint_stack.dtype.itemsize * 2))
            joint_view = joint_stack.view(dtype_joint).ravel()
            
            # Get counts
            _, u_path_counts = np.unique(path_ids, return_counts=True)
            _, u_obs_counts = np.unique(obs_ids, return_counts=True)
            _, u_joint_idx, u_joint_counts = np.unique(joint_view, return_index=True, return_counts=True)
            
            # Recover r_id and s_id for joint entries
            u_joint_r_ids = path_ids[u_joint_idx]
            u_joint_s_ids = obs_ids[u_joint_idx]

            # 4. Entropy calculation
            
            # H(R | od) = - sum (nr/N) log (nr/N)
            p_r = u_path_counts.astype(np.float64) / S
            h_r_od = -np.sum(p_r * np.log(p_r + 1e-30))
            
            # H(R | od, s)
            # H(R|S) = sum_s P(s) * H(R|s)
            #        = sum_s (ns/N) * [ - sum_r P(r|s) log P(r|s) ]
            #        = sum_s (ns/N) * [ - sum_r (nrs/ns) log (nrs/ns) ]
            #        = - (1/N) * sum_{r,s} nrs * log(nrs/ns)
            
            # We iterate over joint entries to compute this sum
            # u_joint_counts is nrs
            # u_joint_s_ids gives index into u_obs_counts (ns)
            
            nrs = u_joint_counts.astype(np.float64)
            ns = u_obs_counts[u_joint_s_ids].astype(np.float64)
            
            term = nrs * np.log((nrs / ns) + 1e-30)
            h_r_od_s = -np.sum(term) / S
            
            # PFCR: P(s != empty)
            # We need to identify which obs_id corresponds to empty observation
            # Empty observation is row of all dummies
            # Let's check the first sample that has obs_id k to see if it's empty
            # Or simpler: count empty length obs
            # obs_lens is (S,), calculate directly
            n_empty = np.sum(obs_lens == 0)
            pfcr = 1.0 - (n_empty / S)

            H_path_prior += od_prob * h_r_od
            H_path_post += od_prob * h_r_od_s
            pfcr_sum += od_prob * pfcr
            
            # Store P(s) for global H(OD|S)
            # IMPORTANT: use a canonical key that is independent of per-OD padding width.
            # Otherwise identical observation sequences across ODs won't match.
            u_obs_views, u_obs_idx, u_obs_counts_check = np.unique(
                obs_view, return_index=True, return_counts=True
            )
            
            p_s_map: Dict[bytes, float] = {}
            for idx_row, count in zip(u_obs_idx, u_obs_counts_check):
                obs_len = int(obs_lens[idx_row]) if obs_lens.size > 0 else 0
                if obs_len <= 0:
                    s_key = b""
                else:
                    s_key = obs_rows[idx_row, :obs_len].tobytes()
                p_s_map[s_key] = p_s_map.get(s_key, 0.0) + float(count) / S
                
            p_s_given_od[(o, d)] = p_s_map

            per_od.append(
                {
                    "od": (o, d),
                    "H_path_prior": float(h_r_od),
                    "H_path_post": float(h_r_od_s),
                    "pfcr": float(pfcr),
                    "num_samples": int(S),
                    "num_unique_paths": int(len(u_path_counts)),
                    "num_unique_obs": int(len(u_obs_counts)),
                }
            )

        # H(OD | S, xi)
        H_od_post = 0.0
        
        # Collect all unique obs across all ODs
        all_obs_keys = set()
        for s_map in p_s_given_od.values():
            all_obs_keys.update(s_map.keys())

        # Vectorize? Maybe not needed as number of unique obs is not huge usually, 
        # but let's stick to Python loop for aggregation as dict lookup is fast.
        
        # Pre-fetch od probs
        od_prob_map = {k: float(v) for k, v in od_probs.items()}
        
        for s_key in all_obs_keys:
            p_s_global = 0.0
            # Compute P(s) = sum_od P(od) P(s|od)
            joint_probs = [] # list of (od_idx, p_joint)
            
            for od, s_map in p_s_given_od.items():
                if s_key in s_map:
                    p_od = od_prob_map.get(od, 0.0)
                    p_s_od = s_map[s_key]
                    p_joint = p_od * p_s_od
                    if p_joint > 0:
                        p_s_global += p_joint
                        joint_probs.append(p_joint)
            
            if p_s_global > 0:
                # H(OD|s) contribution: P(s) * [ - sum_od P(od|s) log P(od|s) ]
                # P(od|s) = P(od,s) / P(s)
                # Term = P(s) * [ - sum (P(od,s)/P(s)) * log(P(od,s)/P(s)) ]
                #      = - sum P(od,s) * log(P(od,s)/P(s))
                for p_joint in joint_probs:
                     H_od_post += -p_joint * math.log(p_joint / p_s_global + 1e-30)

        H_prior_total = H_od + H_path_prior
        H_post_total = H_od_post + H_path_post

        H_norm_total = float(H_post_total / H_prior_total) if H_prior_total > 0 else 0.0
        H_norm_od = float(H_od_post / H_od) if H_od > 0 else 0.0
        H_norm_path = float(H_path_post / H_path_prior) if H_path_prior > 0 else 0.0
        
        out = {
            "H_od": float(H_od),
            "H_od_post": float(H_od_post),
            "H_path_prior": float(H_path_prior),
            "H_path_post": float(H_path_post),
            "H_prior_total": float(H_prior_total),
            "H_post_total": float(H_post_total),
            "H_norm_total": float(H_norm_total),
            "H_norm_od": float(H_norm_od),
            "H_norm_path": float(H_norm_path),
            "pfcr": float(pfcr_sum),
            "adr": float(len(set(int(x) for x in layout.detectors)) / float(max(1, self.L))),
            "per_od": per_od,
            "layout": asdict(layout),
            "config": asdict(cfg),
        }
        _vprint(cfg, f"[naive] done | H_norm_total={out['H_norm_total']:.6f} | pfcr={out['pfcr']:.6f}")
        return out
