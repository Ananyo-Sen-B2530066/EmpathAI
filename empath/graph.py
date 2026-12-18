import re

import networkx as nx
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GraphConv

from .recognition import LABELS, MODES

TOPICS = {
    "billing": r"charg(?:e|ed|es)|bill(?:ing)?|refund|invoice|payment",
    "delivery": r"deliver\w*|package|shipment|tracking",
    "access": r"password|log\s?in|locked|account",
    "service": r"supervisor|manager|transfer\w*|waiting|ticket",
}


def topics(text):
    return [topic for topic, pattern in TOPICS.items() if re.search(r"\b(?:"+pattern+r")\b", text, re.I)]


def peak(vector):
    return LABELS[max(range(len(vector)), key=vector.__getitem__)]


def conversation(rows):
    """Directed messages only from available context; no gold emotion in graph."""
    graph = nx.DiGraph()
    last_seen = {}
    features = []
    for i, row in enumerate(rows):
        node = f"turn:{i+1}"
        values = row["features"]
        vector = []
        for mode in MODES:
            scores = values[mode]
            vector.extend([*(scores or [0.]*len(LABELS)), float(scores is not None)])
        features.append(vector)
        graph.add_node(node, kind="turn")
        if i:
            graph.add_edge(f"turn:{i}", node, relation="next")
        entities = [("speaker", row["speaker"])] if row["speaker"] not in ("", "Unknown") else []
        entities += [("topic", t) for t in topics(row["text"])]
        available = [v for v in values.values() if v is not None]
        if available:
            entities.append(("emotion", peak([sum(v) for v in zip(*available)])))
        for kind, name in entities:
            entity = f"{kind}:{name}"
            graph.add_node(entity, kind=kind)
            graph.add_edge(entity, node, relation=kind)
            if entity in last_seen:
                prev = last_seen[entity]
                relation = graph.get_edge_data(prev, node, {}).get("relation", "")
                graph.add_edge(prev, node, relation=f"{relation}, shared {kind}".strip(", "))
            last_seen[entity] = node

    turns = [f"turn:{i+1}" for i in range(len(rows))]
    others = [n for n in graph if graph.nodes[n]["kind"] != "turn"]
    order = {n: i for i, n in enumerate(turns + others)}
    width = len(MODES)*(1+len(LABELS))
    kinds = ("turn", "speaker", "topic", "emotion")
    for n in others:
        vec = [0.] * width
        kind, value = n.split(":", 1)
        if kind == "emotion":
            vec[LABELS.index(value)] = 1.
        elif kind == "topic":
            vec[list(TOPICS).index(value)] = 1.
        features.append(vec)
    x = [v + [float(graph.nodes[n]["kind"] == k) for k in kinds]
         for n, v in zip(order, features, strict=True)]
    edges = [[order[a], order[b]] for a, b in graph.edges]
    data = Data(x=torch.tensor(x), edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
                turn_mask=torch.arange(len(order)) < len(rows))
    return graph, data


class EmotionNet(nn.Module):
    def __init__(self, graph=False, dropout=.2, hidden=32):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(28, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.context = GraphConv(hidden, hidden, aggr="mean") if graph else None
        self.output = nn.Linear(hidden, len(LABELS))

    def forward(self, data):
        h = self.encoder(data.x)
        if self.context is not None:
            h = h + self.context(h, data.edge_index).relu()
        return self.output(h[data.turn_mask])
