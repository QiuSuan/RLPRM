from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class LayoutConfig:
    """Castillo/Tang benchmark 里只需要 0/1 选址。"""

    detectors: Sequence[int]


@dataclass
class PathRecord:
    """有限路径集中的一条路径（可带先验流量）。"""

    origin: int
    destination: int
    path: Sequence[int]
    flow: float = 1.0


class CastilloLayoutOptimizer:
    """
    根据 Tang 论文 5.2 节给出的 benchmark 定义，评估 Castillo(2008/2010) 的目标函数（只做评估，不做求解）。

    - Comparison model 1（Castillo 2008, full）：式(57)-(60)
      * 目标：min sum_a x_a
      * 约束：全覆盖 (59) + 两两可区分 (58)

    - Comparison model 2（Castillo 2010, partial）：式(61)-(66)
      * 目标：max sum_k f_k y_k - sum_a x_a
      * 约束：预算/数量上限 sum_a x_a <= t
      * y_k 表示可“唯一观测”的路径（在给定布局 x 下，可以用观测签名唯一性来直接判定）

    这里的“观测签名”采用 Castillo 约束的含义：路径在被选传感器 link 上的 0/1 经过向量。
    在实现中用签名集合（被命中的 detector link 集合的排序元组）表示。
    """

    def __init__(self, paths: Sequence[PathRecord], total_links: Optional[int] = None):
        self.paths: List[PathRecord] = list(paths)
        self.total_links = total_links

    def _split_by_od(self) -> Dict[Tuple[int, int], List[PathRecord]]:
        per: Dict[Tuple[int, int], List[PathRecord]] = {}
        for p in self.paths:
            per.setdefault((int(p.origin), int(p.destination)), []).append(p)
        return per

    @staticmethod
    def _path_signature(path: Sequence[int], detector_set: set) -> Tuple[int, ...]:
        """Castillo 的 0/1 观测签名：路径与 detector_set 的交集（按 link id 排序）。"""
        sig = sorted({int(l) for l in path if int(l) in detector_set})
        return tuple(sig)

    # ---------------------- 覆盖率（PFCR/ADR） ---------------------- #
    def estimate_pfcr(self, layout: LayoutConfig) -> Dict[str, object]:
        """
        PFCR 定义按 Tang 论文式(54)：
            PFCR = sum_k f_k z_k / sum_k f_k
        无先验流量时可用计数覆盖率（把 f_k=1）。
        这里 z_k=1 当且仅当路径与 detector_set 有交集（至少一个被观测 link）。
        """
        detector_set = set(layout.detectors)
        total_flow = sum(float(p.flow) for p in self.paths)
        covered_flow = 0.0
        covered_count = 0
        for p in self.paths:
            sig = self._path_signature(p.path, detector_set)
            if len(sig) > 0:
                covered_count += 1
                covered_flow += float(p.flow)

        pfcr_flow = covered_flow / total_flow if total_flow > 0 else 0.0
        pfcr_count = covered_count / len(self.paths) if self.paths else 0.0
        adr = (len(layout.detectors) / self.total_links) if (self.total_links and self.total_links > 0) else None

        # per-OD
        per_od: List[Dict[str, object]] = []
        for od, plist in self._split_by_od().items():
            f_sum = sum(float(p.flow) for p in plist)
            c_flow = 0.0
            c_cnt = 0
            for p in plist:
                if len(self._path_signature(p.path, detector_set)) > 0:
                    c_cnt += 1
                    c_flow += float(p.flow)
            per_od.append(
                {
                    "od": od,
                    "pfcr_flow": c_flow / f_sum if f_sum > 0 else 0.0,
                    "pfcr_count": c_cnt / len(plist) if plist else 0.0,
                    "n_paths": len(plist),
                    "flow_sum": f_sum,
                }
            )

        return {
            "pfcr_flow": float(pfcr_flow),
            "pfcr_count": float(pfcr_count),
            "adr": float(adr) if adr is not None else None,
            "layout": asdict(layout),
            "per_od": per_od,
        }

    # ---------------------- Comparison model 1: full ---------------------- #
    def evaluate_full_model(self, layout: LayoutConfig) -> Dict[str, object]:
        """
        在给定布局 x 下评估 Castillo 2008 full model 的可行性（对应式(58)(59)）：
        - 覆盖约束(59)：每条路径至少经过一个传感器。
        - 区分约束(58)：任意两条路径在传感器集合上的 0/1 incidence 向量不同。
        返回 violation 统计与布设数。
        """
        detector_set = set(layout.detectors)
        sigs = [self._path_signature(p.path, detector_set) for p in self.paths]

        uncovered = sum(1 for s in sigs if len(s) == 0)

        # 两两可区分：签名不能相同（这里把空签名也视为冲突）
        dup_pairs = 0
        seen: Dict[Tuple[int, ...], int] = {}
        for s in sigs:
            seen[s] = seen.get(s, 0) + 1
        for cnt in seen.values():
            if cnt > 1:
                dup_pairs += cnt * (cnt - 1) // 2

        feasible = (uncovered == 0) and (dup_pairs == 0)
        return {
            "model": "castillo2008_full",
            "sensor_count": int(len(layout.detectors)),
            "uncovered_paths": int(uncovered),
            "duplicate_signature_pairs": int(dup_pairs),
            "feasible": bool(feasible),
            "layout": asdict(layout),
        }

    # ---------------------- Comparison model 2: partial ---------------------- #
    def evaluate_partial_model(self, layout: LayoutConfig, t: Optional[int] = None) -> Dict[str, object]:
        """
        在给定布局 x 下评估 Castillo 2010 partial model 的目标（式(61)）：
            obj = sum_k f_k y_k - sum_a x_a
        其中 y_k=1 当且仅当：
        - 覆盖：路径至少经过一个传感器（对应(63)）
        - 唯一：其签名在所有路径中唯一（对应(62) 在给定 x 下的最优 y）

        Args:
            t: 预算上限（式(64)）。若提供且超限，则记录 violation。
        """
        detector_set = set(layout.detectors)
        sigs = [self._path_signature(p.path, detector_set) for p in self.paths]

        # 统计签名出现次数（用于唯一性）
        counts: Dict[Tuple[int, ...], int] = {}
        for s in sigs:
            counts[s] = counts.get(s, 0) + 1

        y = []
        for s in sigs:
            y.append(int(len(s) > 0 and counts.get(s, 0) == 1))

        total = sum(float(p.flow) * y_i for p, y_i in zip(self.paths, y))
        sensor_cost = float(len(layout.detectors))
        obj = total - sensor_cost

        budget_violation = 0
        if t is not None and len(layout.detectors) > int(t):
            budget_violation = int(len(layout.detectors) - int(t))

        return {
            "model": "castillo2010_partial",
            "objective": float(obj),
            "sum_flow_distinguishable": float(total),
            "sensor_count": int(len(layout.detectors)),
            "budget_t": int(t) if t is not None else None,
            "budget_violation": int(budget_violation),
            "layout": asdict(layout),
        }


