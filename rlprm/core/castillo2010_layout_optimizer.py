
from typing import List, Tuple, Sequence, Dict, Set, Any
import numpy as np
from dataclasses import dataclass

@dataclass
class Castillo2010Result:
    objective: float
    differentiable_flow: float
    sensor_cost: int
    num_differentiable_paths: int
    normalized_flow: float
    adr: float

class Castillo2010LayoutOptimizer:
    """
    Implements Castillo 2010 layout optimization based on Tang's description:
    Max sum_{k} f_k y_k - sum_{a} x_a
    where y_k = 1 if path k is uniquely observable (has a unique observed subsequence).
    
    Uses ordered discontinuous observation subsequences (consistent with Tang's framework).
    
    Updated: Uses normalized objective for minimization:
    Minimize -1 * (DiffFlow / TotalFlow) + lambda * (Sensors / TotalLinks)
    """
    
    def __init__(self, k_shortest_paths: List[List[int]], od_flows: List[float], total_links: int, lam: float = 0.05):
        """
        Args:
            k_shortest_paths: List of paths, each path is a list of link IDs.
            od_flows: List of flow for each path.
            total_links: Total number of links in the network (for normalization).
            lam: Weight for the ADR term (default 0.05).
        """
        self.paths = k_shortest_paths
        self.flows = od_flows
        self.num_paths = len(k_shortest_paths)
        self.total_links = float(total_links)
        self.lam = float(lam)
        self.total_flow = sum(od_flows)

    @staticmethod
    def _detector_subsequence(path: Sequence[int], detector_set: Set[int]) -> Tuple[int, ...]:
        """
        Returns the ordered subsequence of detectors encountered on the path.
        Same logic as TangLayoutOptimizer to ensure comparability.
        """
        out: List[int] = []
        for link in path:
            if link in detector_set:
                out.append(int(link))
        return tuple(out)

    def evaluate_partial_model(self, detectors: Sequence[int], budget: int) -> float:
        """
        Evaluates the Castillo 2010 objective for a given detector layout.
        
        Objective = -1 * (DiffFlow / TotalFlow) + lambda * (Sensors / TotalLinks)
        
        Args:
            detectors: Sequence of link IDs with sensors.
            budget: Maximum number of sensors (budget constraint).
                    If len(detectors) > budget, returns a large positive penalty.
        
        Returns:
            Objective value (float).
        """
        n_sensors = len(detectors)
        if n_sensors > budget:
            return 1e9  # Penalty for violating budget constraint

        detector_set = set(detectors)
        
        # 1. Generate observed subsequences for all paths
        # Map: subsequence -> list of (path_index, flow)
        subseq_map: Dict[Tuple[int, ...], List[Tuple[int, float]]] = {}
        
        for i in range(self.num_paths):
            path = self.paths[i]
            flow = self.flows[i]
            subseq = self._detector_subsequence(path, detector_set)
            
            if subseq not in subseq_map:
                subseq_map[subseq] = []
            subseq_map[subseq].append((i, flow))
            
        # 2. Identify uniquely observable paths (y_k = 1)
        # y_k = 1 if the path's subsequence is unique (appears exactly once)
        
        differentiable_flow = 0.0
        num_differentiable = 0
        
        for subseq, paths_info in subseq_map.items():
            # If subsequence is shared by multiple paths, they are not uniquely distinguishable.
            if len(paths_info) == 1:
                # Unique!
                differentiable_flow += paths_info[0][1]
                num_differentiable += 1

        # 3. Compute Objective
        # Minimize: -1 * (DiffFlow / TotalFlow) + lambda * (Sensors / TotalLinks)
        normalized_flow = differentiable_flow / max(1e-9, self.total_flow)
        adr = n_sensors / max(1.0, self.total_links)
        
        obj = -1.0 * normalized_flow + self.lam * adr
        
        return obj

    def get_detailed_result(self, detectors: Sequence[int]) -> Castillo2010Result:
        """Helper to get detailed stats."""
        detector_set = set(detectors)
        subseq_map: Dict[Tuple[int, ...], List[Tuple[int, float]]] = {}
        for i in range(self.num_paths):
            subseq = self._detector_subsequence(self.paths[i], detector_set)
            if subseq not in subseq_map:
                subseq_map[subseq] = []
            subseq_map[subseq].append((i, self.flows[i]))
            
        differentiable_flow = 0.0
        num_differentiable = 0
        for subseq, paths_info in subseq_map.items():
            if len(paths_info) == 1:
                differentiable_flow += paths_info[0][1]
                num_differentiable += 1
                
        normalized_flow = differentiable_flow / max(1e-9, self.total_flow)
        adr = len(detectors) / max(1.0, self.total_links)
        
        obj = -1.0 * normalized_flow + self.lam * adr
        
        return Castillo2010Result(
            objective=obj,
            differentiable_flow=differentiable_flow,
            sensor_cost=len(detectors),
            num_differentiable_paths=num_differentiable,
            normalized_flow=normalized_flow,
            adr=adr
        )
