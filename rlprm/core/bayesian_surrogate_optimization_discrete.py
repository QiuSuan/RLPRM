from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _normal_pdf(x: np.ndarray) -> np.ndarray:
    return (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * np.square(x))


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    # Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


@dataclass
class BOConfig:
    # ====== 预算 ======
    n_init: int = 10
    n_iter: int = 60

    # ====== 约束（传感器数量） ======
    max_sensors: int = 10
    min_sensors: int = 0

    # ====== 候选池（用于“离散空间”上最大化 acquisition） ======
    candidate_pool: int = 2000
    candidate_random_frac: float = 0.65  # 剩余部分从 best/随机历史点做变异
    mutate_base: str = "best"  # "best" | "random"
    mutate_steps: int = 3
    mutate_per_base: int = 80

    # 邻域操作概率（用于候选变异）
    p_add: float = 0.35
    p_remove: float = 0.35
    p_swap: float = 0.30

    # ====== 代理模型 ======
    surrogate: str = "gp"  # "gp" | "rf" | "et"
    standardize_y: bool = True

    # GP
    gp_kernel: str = "matern"  # "matern" | "rbf"
    gp_alpha: float = 1e-6
    gp_n_restarts: int = 2

    # RF/ET
    n_estimators: int = 200
    n_jobs: int = 1
    max_depth: Optional[int] = None
    min_samples_leaf: int = 1

    # ====== 采集函数（最小化 objective） ======
    acquisition: str = "ei"  # "ei" | "pi" | "ucb"
    xi: float = 0.01  # EI/PI 的探索参数（越大越探索）
    kappa: float = 2.0  # UCB 的探索参数（越大越探索）

    # ====== 初始化策略 ======
    init_size_mode: str = "uniform"  # "uniform" | "max"

    # ====== 其他 ======
    seed: Optional[int] = 42
    verbose_every: int = 1


@dataclass
class BOEvalResult:
    objective: float
    metrics: Dict[str, float]
    eval_time_s: float


class _Surrogate:
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError

    def predict_mean_std(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class _GPSurrogate(_Surrogate):
    def __init__(self, cfg: BOConfig):
        try:
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import Matern, RBF, WhiteKernel
        except Exception as e:
            raise ImportError("需要安装 scikit-learn：pip install scikit-learn") from e

        if str(cfg.gp_kernel).lower().strip() == "rbf":
            kernel = RBF(length_scale=1.0) + WhiteKernel(noise_level=cfg.gp_alpha)
        else:
            kernel = Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=cfg.gp_alpha)

        self.model = GaussianProcessRegressor(
            kernel=kernel,
            alpha=float(cfg.gp_alpha),
            normalize_y=False,  # y 标准化由外部做
            n_restarts_optimizer=int(cfg.gp_n_restarts),
            random_state=int(cfg.seed) if cfg.seed is not None else None,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def predict_mean_std(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu, std = self.model.predict(X, return_std=True)
        return np.asarray(mu, dtype=float), np.asarray(std, dtype=float)


class _TreeEnsembleSurrogate(_Surrogate):
    def __init__(self, cfg: BOConfig, kind: str):
        try:
            from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
        except Exception as e:
            raise ImportError("需要安装 scikit-learn：pip install scikit-learn") from e

        kind = str(kind).lower().strip()
        params = dict(
            n_estimators=int(cfg.n_estimators),
            max_depth=cfg.max_depth,
            min_samples_leaf=int(cfg.min_samples_leaf),
            random_state=int(cfg.seed) if cfg.seed is not None else None,
            n_jobs=int(cfg.n_jobs),
        )
        if kind == "et":
            self.model = ExtraTreesRegressor(**params)
        else:
            self.model = RandomForestRegressor(**params)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def predict_mean_std(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # 用各棵树的预测分布近似不确定性
        preds = []
        for est in getattr(self.model, "estimators_", []) or []:
            preds.append(est.predict(X))
        if not preds:
            mu = self.model.predict(X)
            std = np.zeros_like(mu, dtype=float)
            return np.asarray(mu, dtype=float), std
        P = np.stack(preds, axis=0)  # (n_estimators, n_samples)
        mu = P.mean(axis=0)
        std = P.std(axis=0, ddof=0)
        return np.asarray(mu, dtype=float), np.asarray(std, dtype=float)


def _encode_detectors(dets: Sequence[int], L: int) -> np.ndarray:
    x = np.zeros((L,), dtype=float)
    for d in dets:
        if 0 <= int(d) < L:
            x[int(d)] = 1.0
    return x


def _clamp_detectors(dets: Sequence[int], L: int, min_sensors: int, max_sensors: int, rng: np.random.Generator) -> List[int]:
    uniq = list(dict.fromkeys(int(x) for x in dets if 0 <= int(x) < L))
    if len(uniq) > int(max_sensors):
        uniq = rng.choice(np.array(uniq, dtype=int), size=int(max_sensors), replace=False).tolist()
    while len(uniq) < int(min_sensors):
        cand = int(rng.integers(low=0, high=L))
        if cand not in uniq:
            uniq.append(cand)
    return uniq


def _random_detectors(L: int, cfg: BOConfig, rng: np.random.Generator) -> List[int]:
    if str(cfg.init_size_mode).lower().strip() == "max":
        size = int(cfg.max_sensors)
    else:
        lo = int(max(0, cfg.min_sensors))
        hi = int(min(cfg.max_sensors, L))
        size = int(rng.integers(low=lo, high=hi + 1)) if hi >= lo else int(min(cfg.max_sensors, L))
    size = max(int(cfg.min_sensors), min(int(size), int(cfg.max_sensors), int(L)))
    if size <= 0:
        return []
    return rng.choice(np.arange(L), size=size, replace=False).astype(int).tolist()


def _mutate_detectors(
    dets: Sequence[int],
    L: int,
    cfg: BOConfig,
    rng: np.random.Generator,
) -> List[int]:
    cur = list(dict.fromkeys(int(x) for x in dets if 0 <= int(x) < L))
    for _ in range(int(cfg.mutate_steps)):
        cur_set = set(cur)
        ps = np.array([cfg.p_add, cfg.p_remove, cfg.p_swap], dtype=float)
        ps = ps / ps.sum() if ps.sum() > 0 else np.array([1.0, 0.0, 0.0])
        move = int(rng.choice([0, 1, 2], p=ps))

        if move == 0:
            # add
            if len(cur) >= int(cfg.max_sensors):
                move = 2
            else:
                for _ in range(50):
                    cand = int(rng.integers(low=0, high=L))
                    if cand not in cur_set:
                        cur.append(cand)
                        break
        if move == 1:
            # remove
            if len(cur) <= int(cfg.min_sensors):
                move = 2
            else:
                idx = int(rng.integers(low=0, high=len(cur)))
                cur.pop(idx)
        if move == 2:
            # swap
            if len(cur) == 0:
                cur = _random_detectors(L, cfg, rng)
            else:
                idx = int(rng.integers(low=0, high=len(cur)))
                removed = cur.pop(idx)
                cur_set2 = set(cur)
                for _ in range(50):
                    cand = int(rng.integers(low=0, high=L))
                    if cand != removed and cand not in cur_set2:
                        cur.append(cand)
                        break

        cur = _clamp_detectors(cur, L=L, min_sensors=cfg.min_sensors, max_sensors=cfg.max_sensors, rng=rng)
    return cur


def _acquisition_values(cfg: BOConfig, mu: np.ndarray, std: np.ndarray, y_best: float) -> np.ndarray:
    std = np.maximum(std, 1e-12)
    acq = str(cfg.acquisition).lower().strip()
    if acq == "ucb":
        # maximize: -mu + kappa * std
        return (-mu) + float(cfg.kappa) * std
    if acq == "pi":
        # maximize: P(y <= y_best - xi)
        z = (float(y_best) - mu - float(cfg.xi)) / std
        return _normal_cdf(z)
    # default: EI for minimization
    imp = (float(y_best) - mu - float(cfg.xi))
    z = imp / std
    return imp * _normal_cdf(z) + std * _normal_pdf(z)


class BayesianSurrogateOptimizerDiscrete:
    """
    离散集合（传感器布局）上的贝叶斯代理优化：
    - 用 0/1 向量表示集合，训练代理模型预测 objective
    - 用随机+变异生成候选池，选择 acquisition 最大的候选做真实 evaluate
    """

    def __init__(self, num_links: int, cfg: BOConfig):
        self.num_links = int(num_links)
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

    def _make_surrogate(self) -> _Surrogate:
        kind = str(self.cfg.surrogate).lower().strip()
        if kind == "rf":
            return _TreeEnsembleSurrogate(self.cfg, kind="rf")
        if kind == "et":
            return _TreeEnsembleSurrogate(self.cfg, kind="et")
        return _GPSurrogate(self.cfg)

    def optimize(
        self,
        evaluate: Callable[[Sequence[int]], Tuple[float, Dict[str, float]]],
        initial: Optional[Sequence[int]] = None,
        cache_key_fn: Optional[Callable[[Sequence[int]], object]] = None,
    ) -> Dict[str, object]:
        """
        Args:
            evaluate: 输入 detectors，返回 (objective, metrics_dict)，objective 越小越好
            initial: 初始 detectors（可选）
        Returns:
            {
              "best_detectors": [...],
              "best": BOEvalResult(dict形式),
              "history": [...],
              "cache": {...},
              "config": asdict(cfg),
            }
        """
        cfg = self.cfg
        L = self.num_links

        cache: Dict[object, BOEvalResult] = {}
        cache_hits = 0
        cache_misses = 0

        def timed_eval(dets: Sequence[int]) -> BOEvalResult:
            nonlocal cache_hits, cache_misses
            dets2 = _clamp_detectors(dets, L=L, min_sensors=cfg.min_sensors, max_sensors=cfg.max_sensors, rng=self.rng)
            if cache_key_fn is not None:
                key = cache_key_fn(dets2)
                if key in cache:
                    cache_hits += 1
                    return cache[key]
            cache_misses += 1
            t0 = time.perf_counter()
            obj, metrics = evaluate(dets2)
            t1 = time.perf_counter()
            res = BOEvalResult(objective=float(obj), metrics=dict(metrics), eval_time_s=float(t1 - t0))
            if cache_key_fn is not None:
                cache[key] = res
            return res

        # ---- 初始点 ----
        X: List[np.ndarray] = []
        y: List[float] = []
        dets_hist: List[List[int]] = []

        x0 = (
            _clamp_detectors(initial, L=L, min_sensors=cfg.min_sensors, max_sensors=cfg.max_sensors, rng=self.rng)
            if initial is not None
            else _random_detectors(L, cfg, self.rng)
        )

        history: List[Dict[str, object]] = []
        best_det = list(x0)
        best_res = timed_eval(best_det)
        best_y = float(best_res.objective)

        X.append(_encode_detectors(best_det, L))
        y.append(best_y)
        dets_hist.append(list(best_det))

        history.append(
            {
                "step": 0,
                "phase": "init",
                "objective": float(best_res.objective),
                "metrics": dict(best_res.metrics),
                "eval_time_s": float(best_res.eval_time_s),
                "num_sensors": int(len(best_det)),
            }
        )

        # 补齐剩余 init
        for i in range(1, int(cfg.n_init)):
            dets_i = _random_detectors(L, cfg, self.rng)
            res_i = timed_eval(dets_i)
            yi = float(res_i.objective)
            X.append(_encode_detectors(dets_i, L))
            y.append(yi)
            dets_hist.append(list(dets_i))
            if yi < best_y:
                best_y = yi
                best_det = list(dets_i)
                best_res = res_i
            history.append(
                {
                    "step": i,
                    "phase": "init",
                    "objective": float(res_i.objective),
                    "metrics": dict(res_i.metrics),
                    "eval_time_s": float(res_i.eval_time_s),
                    "num_sensors": int(len(dets_i)),
                }
            )
            if cfg.verbose_every > 0 and (i % int(cfg.verbose_every) == 0):
                print(f"[BO] init {i}/{cfg.n_init-1} | y={yi:.6f} best={best_y:.6f} | n={len(dets_i)} | eval={res_i.eval_time_s:.3f}s", flush=True)

        print(
            f"[BO] start | surrogate={cfg.surrogate} acq={cfg.acquisition} | n_init={cfg.n_init} n_iter={cfg.n_iter} "
            f"| pool={cfg.candidate_pool} | t(max_sensors)={cfg.max_sensors}",
            flush=True,
        )

        # ---- 主循环 ----
        surrogate = self._make_surrogate()
        for it in range(int(cfg.n_iter)):
            t_fit0 = time.perf_counter()
            X_np = np.stack(X, axis=0).astype(float)
            y_np = np.asarray(y, dtype=float)

            y_mu = float(y_np.mean()) if y_np.size else 0.0
            y_std = float(y_np.std(ddof=0)) if y_np.size else 1.0
            if not np.isfinite(y_std) or y_std <= 1e-12:
                y_std = 1.0

            if bool(cfg.standardize_y):
                y_train = (y_np - y_mu) / y_std
                y_best_train = (float(best_y) - y_mu) / y_std
            else:
                y_train = y_np
                y_best_train = float(best_y)

            try:
                surrogate.fit(X_np, y_train)
            except Exception as e:
                # 代理模型训练失败时兜底：改为纯随机下一点
                cand = _random_detectors(L, cfg, self.rng)
                res = timed_eval(cand)
                yi = float(res.objective)
                X.append(_encode_detectors(cand, L))
                y.append(yi)
                dets_hist.append(list(cand))
                if yi < best_y:
                    best_y = yi
                    best_det = list(cand)
                    best_res = res
                history.append(
                    {
                        "step": int(cfg.n_init) + it,
                        "phase": "fallback_random",
                        "objective": float(res.objective),
                        "metrics": dict(res.metrics),
                        "eval_time_s": float(res.eval_time_s),
                        "num_sensors": int(len(cand)),
                        "fit_error": str(e),
                    }
                )
                continue

            t_fit1 = time.perf_counter()

            # 生成候选池（只算 acquisition，不做真实 evaluate）
            pool = int(cfg.candidate_pool)
            pool = max(1, pool)
            n_rand = int(round(float(pool) * float(cfg.candidate_random_frac)))
            n_rand = max(0, min(pool, n_rand))
            n_mut = pool - n_rand

            candidates: List[List[int]] = []
            seen: set = set()

            def _push(d: List[int]):
                key = tuple(sorted(int(x) for x in d))
                if key in seen:
                    return
                if cache_key_fn is not None:
                    if cache_key_fn(d) in cache:
                        # 已真实评估过的点可以仍参与候选池（因为可能是 best），但避免重复评估
                        pass
                seen.add(key)
                candidates.append(d)

            for _ in range(n_rand):
                _push(_random_detectors(L, cfg, self.rng))

            # 变异：从 best 或随机历史点出发
            bases = []
            if str(cfg.mutate_base).lower().strip() == "random":
                for _ in range(max(1, int(cfg.mutate_per_base))):
                    idx = int(self.rng.integers(low=0, high=len(dets_hist)))
                    bases.append(dets_hist[idx])
            else:
                bases = [best_det]

            # 按 mutate_per_base 生成变异点，直到填满 n_mut
            # Prevent infinite loop if search space is small
            attempts = 0
            max_attempts = pool * 5
            while len(candidates) < pool and bases:
                attempts += 1
                if attempts > max_attempts:
                    break

                base = bases[int(self.rng.integers(low=0, high=len(bases)))]
                d2 = _mutate_detectors(base, L=L, cfg=cfg, rng=self.rng)
                _push(d2)
                if len(candidates) >= pool:
                    break

            Xc = np.stack([_encode_detectors(d, L) for d in candidates], axis=0).astype(float)
            mu_c, std_c = surrogate.predict_mean_std(Xc)
            if bool(cfg.standardize_y):
                # 反标准化到真实 y 空间
                mu_real = mu_c * y_std + y_mu
                std_real = std_c * y_std
                mu_for_acq = mu_c
                std_for_acq = std_c
                ybest_for_acq = y_best_train
            else:
                mu_real = mu_c
                std_real = std_c
                mu_for_acq = mu_c
                std_for_acq = std_c
                ybest_for_acq = float(best_y)

            acq_vals = _acquisition_values(cfg, mu=mu_for_acq, std=std_for_acq, y_best=float(ybest_for_acq))
            order = np.argsort(-acq_vals)  # desc

            chosen: Optional[List[int]] = None
            chosen_pred = None
            chosen_std = None
            chosen_acq = None

            for j in order.tolist():
                cand = candidates[int(j)]
                key2 = cache_key_fn(cand) if cache_key_fn is not None else tuple(sorted(int(x) for x in cand))
                if cache_key_fn is not None and key2 in cache:
                    continue
                chosen = cand
                chosen_pred = float(mu_real[int(j)])
                chosen_std = float(std_real[int(j)])
                chosen_acq = float(acq_vals[int(j)])
                break

            if chosen is None:
                # 候选池都评估过了：随机补一个
                chosen = _random_detectors(L, cfg, self.rng)
                chosen_pred = float("nan")
                chosen_std = float("nan")
                chosen_acq = float("nan")

            res = timed_eval(chosen)
            yi = float(res.objective)
            X.append(_encode_detectors(chosen, L))
            y.append(yi)
            dets_hist.append(list(chosen))

            if yi < best_y:
                best_y = yi
                best_det = list(chosen)
                best_res = res

            step = int(cfg.n_init) + it
            history.append(
                {
                    "step": step,
                    "phase": "bo",
                    "objective": float(res.objective),
                    "metrics": dict(res.metrics),
                    "eval_time_s": float(res.eval_time_s),
                    "num_sensors": int(len(chosen)),
                    "fit_time_s": float(t_fit1 - t_fit0),
                    "surrogate": str(cfg.surrogate),
                    "acquisition": str(cfg.acquisition),
                    "acq_value": float(chosen_acq) if chosen_acq is not None else float("nan"),
                    "pred_mu": float(chosen_pred) if chosen_pred is not None else float("nan"),
                    "pred_std": float(chosen_std) if chosen_std is not None else float("nan"),
                    "best_so_far": float(best_y),
                }
            )

            if cfg.verbose_every > 0 and (it % int(cfg.verbose_every) == 0):
                print(
                    f"[BO] it={it:04d} step={step} y={yi:.6f} best={best_y:.6f} | n={len(chosen)} "
                    f"| acq={chosen_acq:.6f} mu={chosen_pred:.6f} std={chosen_std:.6f} fit={t_fit1 - t_fit0:.3f}s eval={res.eval_time_s:.3f}s",
                    flush=True,
                )

        print(f"[BO] done | best_obj={best_y:.6f} | best_metrics={best_res.metrics}", flush=True)
        if cache_key_fn is not None:
            print(f"[BO] cache | hits={cache_hits} | misses={cache_misses} | size={len(cache)}", flush=True)

        return {
            "best_detectors": best_det,
            "best": asdict(best_res),
            "history": history,
            "cache": {"hits": cache_hits, "misses": cache_misses, "size": len(cache)},
            "config": asdict(cfg),
        }


