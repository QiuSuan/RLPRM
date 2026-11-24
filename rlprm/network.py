"""Sioux Falls construction and simulation helpers shared by all release presets."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import numpy as np
import pandas as pd
import networkx as nx

from .core.dataset import reset_index
from .core.graph import Graph
from .core.model_UERL_DeC import UERL


def build_model(data_dir: Path, coefficients: Sequence[float]):
    """Construct the fixed-coefficient CPU model used by the Sioux experiments.

    CSV IDs are one-based; internal link/node IDs are zero-based. Capacity is
    divided by the network maximum before multiplying by link length. No model
    training or external checkpoint is required. Parameters and arrays are float64.
    """
    links = pd.read_csv(data_dir / "link.csv")
    nodes = pd.read_csv(data_dir / "node.csv")
    for column in ("fid", "O", "D"):
        links[column] -= 1
    nodes["fid"] -= 1
    links["capacity"] /= links["capacity"].max()
    links["caplen"] = links["capacity"] * links["length"]
    reset_index(links, nodes, None)
    graph = Graph(nodes, links)
    reverse = (graph.senders[:, None] == graph.receivers[None, :]) & (
        graph.receivers[:, None] == graph.senders[None, :])
    uturn = np.zeros_like(graph.senders)
    uturn[np.where(reverse)[0]] = 1.0
    features = {
        "length": (links["length"].to_numpy()[graph.senders], "edge"),
        "caplen": (links["caplen"].to_numpy()[graph.senders], "edge"),
        "uturn": (uturn, "edge"),
    }
    model = UERL(graph, features,
                 [("length", 0, 0), ("caplen", 0, 0), ("uturn", -10, 1)],
                 init_param=list(coefficients), device=torch.device("cpu"), is_print=0)
    return model, nodes, links


def select_od_pairs(links, min_hops: int, max_pairs: int | None, seed: int):
    """Select ordered link-state ODs with shortest-hop distance strictly > min_hops."""
    graph = nx.DiGraph()
    graph.add_nodes_from(int(x) for x in links["link_id"])
    outgoing = {}
    for row in links.itertuples():
        outgoing.setdefault(int(row.from_), []).append(int(row.link_id))
    for row in links.itertuples():
        for nxt in outgoing.get(int(row.to_), []):
            graph.add_edge(int(row.link_id), nxt)
    pairs = [(int(o), int(d)) for o in graph for d, hops in nx.single_source_shortest_path_length(graph, o).items()
             if d != o and hops > min_hops]
    if max_pairs is not None and 0 < max_pairs < len(pairs):
        indices = np.random.default_rng(seed).choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[int(index)] for index in indices]
    return pairs


def sample_paths(model, od_pairs, samples_per_od: int, seed: int):
    """Sample augmented paths with shape (time, sample); dummy ID = number of links.

    Paths terminate on first destination arrival. Each OD uses seed + its index;
    no length truncation is used, and every saved path is checked for completion.
    """
    result = {}
    dummy = len(model.graph.links)
    for index, od in enumerate(od_pairs):
        np.random.seed(seed + index)
        array = np.asarray(model.sample_path((od,), sample_size=samples_per_od, max_len=None)[0], dtype=np.int64)
        for column in array.T:
            hits = np.flatnonzero(column == od[1])
            if not hits.size or np.any(column[hits[0] + 1:] != dummy):
                raise ValueError(f"Incomplete or non-first-arrival simulated path for OD {od}")
        result[od] = array
    return result
