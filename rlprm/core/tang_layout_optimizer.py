import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class LayoutConfig:
    """Tang 布局配置：仅需给出检测器所在的 link 集合。"""

    detectors: Sequence[int]


@dataclass
class TangPathRecord:
    """有限路径集中的一条路径。"""

    origin: int
    destination: int
    path: Sequence[int]
    flow: float = 1.0  # Case2 时使用；Case1 可忽略


class TangLayoutOptimizer:
    """
    Tang PRE-NSLP 风格的目标评估器（仅熵与覆盖，不含求解器）。

    假设：
    - 完美检测：θ=1，不考虑漏检。
    - 观测子路径固定为“有序间断观测子序列”（ordered discontinuous observation subsequence）。
      注：虽然 Tang (2025) 文献中提及“最长连续观测子路径”以简化计算，但在完美检测假设下，
      “有序间断观测子序列”也是唯一确定的且不会导致维度爆炸，因此直接采用更完整的信息定义。
    - 路径集有限且预先给定，可选提供路径流量 f_k（Case2）。

    主要接口：
    - estimate_pre(...): 计算 Case1 或 Case2 的 PRE/NPRE。
    - estimate_pre_cases(...): 同时返回 Case1 与 Case2。
    - estimate_pfcr(...): 计算覆盖率（路径数/流量）与 ADR。
    """

    def __init__(
        self,
        paths: Sequence[TangPathRecord],
        total_links: Optional[int] = None,
    ):
        self.paths: List[TangPathRecord] = list(paths)
        self.total_links = total_links if total_links is not None else self._infer_total_links()

    # -------------------------- 内部工具 -------------------------- #
    def _infer_total_links(self) -> Optional[int]:
        """若未给出总 link 数，则用路径中的最大 link id 推断（用于 ADR）。"""
        candidates = [max(p.path) for p in self.paths if p.path]
        if not candidates:
            return None
        max_link = max(candidates)
        return max_link + 1  # 假设 link id 从 0 开始连续编号

    @staticmethod
    def _detector_subsequence(path: Sequence[int], detector_set: set) -> Tuple[int, ...]:
        """返回路径中按顺序出现的 detector 子序列（允许不连续，若无则为空）。"""
        out: List[int] = []
        for link in path:
            if link in detector_set:
                out.append(int(link))
        return tuple(out)

    def _group_by_observation(
        self, layout: LayoutConfig
    ) -> Tuple[Dict[Tuple[int, ...], List[TangPathRecord]], Dict[Tuple[int, ...], float]]:
        """按观测定义分组，返回路径列表与流量汇总。"""
        detector_set = set(layout.detectors)
        groups: Dict[Tuple[int, ...], List[TangPathRecord]] = {}
        flow_sum: Dict[Tuple[int, ...], float] = {}

        for p in self.paths:
            obs = self._detector_subsequence(p.path, detector_set)
            if obs not in groups:
                groups[obs] = []
                flow_sum[obs] = 0.0
            groups[obs].append(p)
            flow_sum[obs] += float(p.flow)

        return groups, flow_sum

    def _split_by_od(self) -> Dict[Tuple[int, int], List[TangPathRecord]]:
        """将路径记录按 OD 分组。"""
        per: Dict[Tuple[int, int], List[TangPathRecord]] = {}
        for p in self.paths:
            key = (int(p.origin), int(p.destination))
            per.setdefault(key, []).append(p)
        return per

    # -------------------------- PRE 计算 -------------------------- #
    def _pre_case1(self, groups: Dict[Tuple[int, ...], List[TangPathRecord]]) -> Tuple[float, float, float]:
        """
        Case1（路径同质）：
            H(K|O) = (1 / sum n_o) * sum n_o * log n_o
            H(K)   = log n
        返回: (H_KO, H_K, NPRE)
        """
        n = len(self.paths)
        if n == 0:
            return 0.0, 0.0, 0.0

        n_o_list = [len(v) for v in groups.values()]
        sum_n_o = sum(n_o_list)
        if sum_n_o == 0:
            return 0.0, math.log(n), 0.0

        h_ko = sum(n_o * math.log(n_o) for n_o in n_o_list if n_o > 0) / sum_n_o
        h_k = math.log(n)
        npre = h_ko / h_k if h_k > 0 else 0.0
        return float(h_ko), float(h_k), float(npre)

    def _pre_case2(
        self, groups: Dict[Tuple[int, ...], List[TangPathRecord]], flow_sum: Dict[Tuple[int, ...], float]
    ) -> Tuple[float, float, float]:
        """
        Case2（有先验流量）：
            H(K|O) = -1/Q_o * sum_o[(sum_k f_k log f_k) - f_o log f_o]
            H(K)   = log Q - (1/Q) * sum_k f_k log f_k
        返回: (H_KO, H_K, NPRE)
        """
        # 全局流量与 f_k log f_k
        all_flows = [float(p.flow) for p in self.paths]
        Q = sum(all_flows)
        if Q <= 0:
            return 0.0, 0.0, 0.0

        sum_fk_log_fk = sum(f * math.log(f) for f in all_flows if f > 0)
        h_k = math.log(Q) - (sum_fk_log_fk / Q)

        # 观测分组
        Q_o = sum(flow_sum.values())
        if Q_o <= 0:
            return 0.0, float(h_k), 0.0

        term = 0.0
        for obs, paths in groups.items():
            if not paths:
                continue
            f_o = flow_sum.get(obs, 0.0)
            if f_o <= 0:
                continue
            sum_fk_log_fk_obs = sum(float(p.flow) * math.log(float(p.flow)) for p in paths if p.flow > 0)
            term += (sum_fk_log_fk_obs - f_o * math.log(f_o))

        h_ko = -term / Q_o
        npre = h_ko / h_k if h_k > 0 else 0.0
        return float(h_ko), float(h_k), float(npre)

    def estimate_pre(
        self,
        layout: LayoutConfig,
        use_flow: bool = False,
        normalized: bool = True,
        per_od: bool = True,
    ) -> Dict[str, object]:
        """
        计算 PRE/NPRE。

        Args:
            layout: 布局配置。
            use_flow: False -> Case1（均匀）；True -> Case2（使用 flow）。
            normalized: 返回结果是否包含 NPRE（H(K|O)/H(K)）。
        """
        # 全局（把所有 OD 的路径混在一起）——与论文网络级指标一致
        groups, flow_sum = self._group_by_observation(layout)
        if use_flow:
            h_ko, h_k, npre = self._pre_case2(groups, flow_sum)
            case = "case2_flow"
        else:
            h_ko, h_k, npre = self._pre_case1(groups)
            case = "case1_uniform"

        obs_stats = [
            {"observation": list(obs), "count": len(plist), "flow": float(flow_sum.get(obs, 0.0))}
            for obs, plist in groups.items()
        ]

        result: Dict[str, object] = {
            "case": case,
            "H_KO": float(h_ko),
            "H_K": float(h_k),
            "NPRE": float(npre) if normalized else None,
            "num_paths": len(self.paths),
            "num_observations": len(groups),
            "layout": asdict(layout),
            "obs_groups": obs_stats,
        }

        if not per_od:
            return result

        # 按 OD 分别计算（便于 debug / 与 RLPR 多 OD 对齐）
        per_od_rows: List[Dict[str, object]] = []
        for od, plist in self._split_by_od().items():
            local = TangLayoutOptimizer(plist, total_links=self.total_links)
            g2, f2 = local._group_by_observation(layout)
            if use_flow:
                h_ko2, h_k2, npre2 = local._pre_case2(g2, f2)
            else:
                h_ko2, h_k2, npre2 = local._pre_case1(g2)
            per_od_rows.append(
                {
                    "od": od,
                    "H_KO": float(h_ko2),
                    "H_K": float(h_k2),
                    "NPRE": float(npre2) if normalized else None,
                    "num_paths": len(plist),
                    "num_observations": len(g2),
                }
            )
        result["per_od"] = per_od_rows
        return result

    def estimate_pre_cases(
        self, layout: LayoutConfig, normalized: bool = True, per_od: bool = True
    ) -> Dict[str, Dict[str, object]]:
        """同时返回 Case1 与 Case2 的 PRE/NPRE。"""
        return {
            "case1": self.estimate_pre(layout, use_flow=False, normalized=normalized, per_od=per_od),
            "case2": self.estimate_pre(layout, use_flow=True, normalized=normalized, per_od=per_od),
        }

    # -------------------------- 覆盖率指标 -------------------------- #
    def estimate_pfcr(self, layout: LayoutConfig) -> Dict[str, object]:
        """
        计算覆盖率与 ADR：
        - PFCR_count: 被至少一次观测的路径比例。
        - PFCR_flow : 被至少一次观测的流量比例（若 flow 可用）。
        - ADR       : 布设比例（若 total_links 已知）。
        """
        groups, flow_sum = self._group_by_observation(layout)
        total_paths = len(self.paths)
        total_flow = sum(float(p.flow) for p in self.paths)

        covered_count = total_paths - len(groups.get((), [])) if total_paths > 0 else 0
        covered_flow = total_flow - flow_sum.get((), 0.0) if total_flow > 0 else 0.0

        pfcr_count = covered_count / total_paths if total_paths > 0 else 0.0
        pfcr_flow = covered_flow / total_flow if total_flow > 0 else 0.0
        adr = (len(layout.detectors) / self.total_links) if (self.total_links and self.total_links > 0) else None

        # 可选：按 OD 维度给出覆盖率
        per_od = []
        if self.paths:
            from collections import defaultdict

            od_groups: Dict[Tuple[int, int], List[TangPathRecord]] = defaultdict(list)
            for p in self.paths:
                od_groups[(p.origin, p.destination)].append(p)

            for od, plist in od_groups.items():
                n = len(plist)
                f_sum = sum(float(p.flow) for p in plist)
                # 再次分组以判定空观测
                detector_set = set(layout.detectors)
                empty_count = 0
                empty_flow = 0.0
                for p in plist:
                    obs = self._detector_subsequence(p.path, detector_set)
                    if len(obs) == 0:
                        empty_count += 1
                        empty_flow += float(p.flow)
                c_count = n - empty_count
                c_flow = f_sum - empty_flow
                per_od.append(
                    {
                        "od": od,
                        "pfcr_count": c_count / n if n > 0 else 0.0,
                        "pfcr_flow": c_flow / f_sum if f_sum > 0 else 0.0,
                        "n_paths": n,
                        "flow_sum": f_sum,
                    }
                )

        return {
            "pfcr_count": float(pfcr_count),
            "pfcr_flow": float(pfcr_flow),
            "adr": float(adr) if adr is not None else None,
            "layout": asdict(layout),
            "per_od": per_od,
        }
