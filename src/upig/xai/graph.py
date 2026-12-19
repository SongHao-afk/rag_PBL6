"""Graph-level attribution for the 4-node / 4-relation U-PIG graph, computed exactly.

Re-implements the notebook's ``graph_explanation`` on top of its ``exact_coalitions`` (same games,
same numbers) and adds what was missing:

* Shapley Interaction Index (Grabisch & Roubens, 1999) for ALL six modality pairs -- including the
  non-adjacent PATH-HTML / PATH-IMAGE pairs whose interaction can only flow through HOST
  (multi-hop) -- with a mediation breakdown showing which third node carries the interaction;
* relation-pair interactions on the edge game: for two relations sharing a node, the synergy is
  the contribution of the 2-hop path (e.g. HOST_PATH x HOST_HTML = PATH -> HOST -> HTML);
* graph fidelity (Fid+ remove-top / Fid- keep-only-top) for nodes and relations;
* no hard ``assert`` in serving: completeness errors are reported as diagnostics.

Games (never add them together):
* node game  v(S): logit with only nodes in S present (missing-node baseline = empty graph);
* edge game  w(R): all available nodes present, only relations in R active (messages AND readout);
* contextual readout terms: exact additive decomposition of the logit, but each node term is
  computed from a *contextual* embedding that already contains neighbour information.
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import torch

from ..model import upig_v5_xai as M
from .schema import direction_of


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x > -700 else 0.0


def _weights(n: int) -> dict[int, float]:
    return {k: math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)}


def shapley_from_values(n: int, vals: np.ndarray) -> np.ndarray:
    """Exact Shapley values for a game given on all 2^n coalitions (bitmask index)."""
    w = _weights(n)
    phi = np.zeros(n)
    for i in range(n):
        for c in range(1 << n):
            if c & (1 << i):
                continue
            phi[i] += w[bin(c).count("1")] * (vals[c | (1 << i)] - vals[c])
    return phi


def interaction_index(n: int, vals: np.ndarray, a: int, b: int) -> tuple[float, dict[int, float]]:
    """Shapley Interaction Index I(a,b) and the share of |weighted second differences| per coalition member.

    I(a,b) = sum_{S subset of N minus {a,b}} |S|!(n-|S|-2)!/(n-1)! * [v(S+a+b) - v(S+a) - v(S+b) + v(S)]
    """
    if n < 2:
        return 0.0, {}
    total, mass, by_member = 0.0, 0.0, {k: 0.0 for k in range(n) if k not in (a, b)}
    for c in range(1 << n):
        if c & (1 << a) or c & (1 << b):
            continue
        k = bin(c).count("1")
        w = math.factorial(k) * math.factorial(n - k - 2) / math.factorial(n - 1)
        delta = vals[c | (1 << a) | (1 << b)] - vals[c | (1 << a)] - vals[c | (1 << b)] + vals[c]
        total += w * delta
        mass += abs(w * delta)
        for m in by_member:
            if c & (1 << m):
                by_member[m] += abs(w * delta)
    share = {m: (v / mass if mass > 1e-12 else 0.0) for m, v in by_member.items()}
    return float(total), share


@torch.no_grad()
def graph_attribution(model: M.UPIGXAI, terms, mask: torch.Tensor, details: dict) -> dict:
    logit = float(details["logit"][0])
    bias = float(details["bias"])
    ni, nv, nphi, ngame = M.exact_coalitions(model, terms, mask, "node")
    ei, ev, ephi, egame = M.exact_coalitions(model, terms, mask, "edge")
    n_n, n_e = len(ni), len(ei)
    nf, ef = (1 << n_n) - 1, (1 << n_e) - 1
    node_names = [M.NODE_NAMES[j] for j in ni]
    edge_names = [M.EDGE_NAMES[j] for j in ei]

    nodes = []
    for bit, j in enumerate(ni):
        removed = float(nv[nf ^ (1 << bit)])
        only = float(nv[1 << bit])
        nodes.append({
            "node": M.NODE_NAMES[j], "shapley": float(nphi[j]), "direction": direction_of(nphi[j]),
            "contextual_readout_score": float(details["node_terms"][0, j]),
            "without_node_logit": removed, "without_node_probability": _sig(removed),
            "removal_logit_delta": logit - removed,
            "only_node_logit": only, "only_node_probability": _sig(only),
        })
    edges = []
    for bit, j in enumerate(ei):
        removed = float(ev[ef ^ (1 << bit)])
        a, c = M.EDGE_ENDPOINTS[j]
        aa, cc = ni.index(a), ni.index(c)
        conditional = nv[nf] - nv[nf ^ (1 << aa)] - nv[nf ^ (1 << cc)] + nv[nf ^ (1 << aa) ^ (1 << cc)]
        hops = []
        for layer in range(len(model.graph)):
            lg = torch.ones((1, len(model.graph), 4), device=mask.device, dtype=mask.dtype)
            lg[:, layer, j] = 0
            hops.append({"hop": layer + 1,
                         "message_suppression_logit_delta": logit - float(model.readout(terms, mask, layer_gates=lg)[0])})
        edges.append({
            "relation": M.EDGE_NAMES[j], "endpoints": [M.NODE_NAMES[a], M.NODE_NAMES[c]],
            "shapley": float(ephi[j]), "direction": direction_of(ephi[j]),
            "contextual_readout_score": float(details["edge_terms"][0, j]),
            "without_edge_logit": removed, "without_edge_probability": _sig(removed),
            "removal_logit_delta": logit - removed,
            "conditional_endpoint_interaction_logit": float(conditional),
            "per_hop_message_ablation": hops,
        })

    # Shapley interaction index for every node pair (incl. non-adjacent, multi-hop pairs).
    adjacency = {frozenset((M.NODE_NAMES[a], M.NODE_NAMES[b])) for a, b in M.EDGE_ENDPOINTS}
    node_pairs = []
    for a, b in combinations(range(n_n), 2):
        value, share = interaction_index(n_n, nv, a, b)
        pair = (node_names[a], node_names[b])
        cond = nv[nf] - nv[nf ^ (1 << a)] - nv[nf ^ (1 << b)] + nv[nf ^ (1 << a) ^ (1 << b)]
        node_pairs.append({
            "pair": list(pair), "adjacent": frozenset(pair) in adjacency,
            "shapley_interaction": value, "direction": direction_of(value),
            "conditional_interaction_logit": float(cond),
            "mediation_share": {node_names[m]: round(s, 6) for m, s in share.items()},
        })
    # Relation-pair interactions on the edge game: 2-hop path synergies.
    edge_pairs = []
    for a, b in combinations(range(n_e), 2):
        value, _ = interaction_index(n_e, ev, a, b)
        ea, eb = M.EDGE_ENDPOINTS[ei[a]], M.EDGE_ENDPOINTS[ei[b]]
        shared = set(ea) & set(eb)
        path = None
        if len(shared) == 1:
            s = shared.pop()
            ends = [x for x in ea + eb if x != s]
            path = f"{M.NODE_NAMES[ends[0]]} -> {M.NODE_NAMES[s]} -> {M.NODE_NAMES[ends[1]]}"
        edge_pairs.append({"relations": [edge_names[a], edge_names[b]], "two_hop_path": path,
                           "shapley_interaction": value, "direction": direction_of(value)})

    readout_sum = bias + sum(x["contextual_readout_score"] for x in nodes + edges)
    fidelity = {}
    if nodes:
        top = max(range(n_n), key=lambda k: abs(nodes[k]["shapley"]))
        fidelity["node"] = {"top": nodes[top]["node"],
                            "fid_plus_logit": float(nv[nf] - nv[nf ^ (1 << top)]),
                            "fid_minus_logit": float(nv[nf] - nv[1 << top])}
    if edges:
        top = max(range(n_e), key=lambda k: abs(edges[k]["shapley"]))
        fidelity["edge"] = {"top": edges[top]["relation"],
                            "fid_plus_logit": float(ev[ef] - ev[ef ^ (1 << top)]),
                            "fid_minus_logit": float(ev[ef] - ev[1 << top]),
                            "mean_abs_single_edge_removal_delta":
                                float(np.mean([abs(ev[ef] - ev[ef ^ (1 << k)]) for k in range(n_e)]))}
    return {
        "bias": bias,
        "logit": logit,
        "nodes": nodes,
        "edges": edges,
        "node_pairs": node_pairs,
        "edge_pairs": edge_pairs,
        "games": {
            "node": {**ngame, "players": node_names, "values": [float(x) for x in nv]},
            "edge": {**egame, "players": edge_names, "values": [float(x) for x in ev]},
        },
        "fidelity": fidelity,
        "decomposition_abs_error": abs(logit - readout_sum),
        "completeness_ok": bool(abs(logit - readout_sum) < 1e-3 and ngame["completeness_abs_error"] < 1e-3
                                and egame["completeness_abs_error"] < 1e-3),
        "notes": [
            "Node Shapley (missing-node baseline) and relation Shapley (all nodes present, relations "
            "suppressed) are separate games with different baselines; never add them.",
            "Contextual readout scores sum exactly to the logit but each contains neighbour information; "
            "they are not isolated causal contributions of the input modality.",
            "Interactions between non-adjacent nodes (PATH-HTML, PATH-IMAGE) can only arise through HOST "
            "message passing; mediation_share shows which third node carries them.",
            "Masked graphs can be out of the training distribution; the notebook's random node/edge-drop "
            "objective reduces but does not remove this. Treat values as model sensitivity, not causality.",
            "Message gates are routing weights and are not reported as importance.",
        ],
    }
