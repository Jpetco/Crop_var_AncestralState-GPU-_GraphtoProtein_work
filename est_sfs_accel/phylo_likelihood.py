"""Fixed-tree nucleotide likelihoods and marginal ancestral-state probabilities.

Rows are site patterns. Columns follow the explicit leaf order. A/C/G/T are
bits 1/2/4/8; both zero (absent) and 15 (unknown) give unit leaf likelihoods.
Branch lengths measure expected substitutions per site under stationary pi.
"""

from dataclasses import dataclass
from graphlib import TopologicalSorter
from operator import index

import numpy as np

from .phylo_native import NativeTree


@dataclass
class LikelihoodResult:
    log_likelihood: np.ndarray
    marginals: dict
    edge_change: dict
    edge_joint: dict


# JC69 [jukes_cantor_1969], HKY85 [hasegawa_kishino_yano_1985] and reversible Q [tavare_1986], eq. 2.13.
def _model_parameters(model, frequencies, kappa, rates):
    model = model.upper()
    model = {"JC": "JC69", "HKY": "HKY85"}.get(model, model)
    if model not in ("JC69", "HKY85", "GTR"):
        raise ValueError("Model must be JC69, HKY85 or GTR")
    pi = np.array([.25] * 4 if frequencies is None else frequencies, dtype=np.float64)
    if pi.shape != (4,) or not np.isfinite(pi).all() or np.any(pi <= 0):
        raise ValueError("Four finite positive A,C,G,T frequencies are required")
    total = pi.sum()
    if not np.isclose(total, 1, rtol=0, atol=1e-8):
        raise ValueError("A,C,G,T frequencies must sum to one")
    pi /= total
    if model == "JC69" and np.any(pi != 0.25):
        raise ValueError("JC69 requires equal stationary frequencies")
    if rates is not None and model != "GTR":
        raise ValueError("Six exchangeabilities apply only to GTR")
    exchange = np.ones(6) if rates is None else np.asarray(rates, dtype=np.float64)
    if model == "HKY85":
        exchange[[1, 4]] = kappa  # A↔G and C↔T
    if exchange.shape != (6,) or not np.isfinite(exchange).all() or np.any(exchange <= 0):
        raise ValueError("Exchangeabilities, including HKY85 kappa, must be finite and positive")
    # A common multiplier cancels in the expected-rate normalization.
    # Retry intermediates in extended precision if only the normalized rates fit.
    for dtype in (np.float64, np.longdouble):
        symmetric = np.zeros((4, 4), dtype=dtype)
        symmetric[np.triu_indices(4, 1)] = np.asarray(exchange, dtype=dtype) / exchange.max()
        q = (symmetric + symmetric.T) * pi
        np.fill_diagonal(q, -q.sum(axis=1))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            q = np.asarray(q / -np.dot(pi, q.diagonal()), dtype=np.float64)
        if np.isfinite(q).all() and np.all(q[~np.eye(4, dtype=bool)] > 0):
            break
    else:
        raise ValueError("Rate parameters exceed the representable float64 range")
    return model, pi, q, exchange


class LikelihoodEngine:
    """Reusable Felsenstein pruning and outside messages, batched over patterns."""

    def __init__(self, children, branch_lengths, root, leaf_nodes, *, model="JC69",
                 frequencies=None, kappa=2., rates=None, backend="native-cpu", threads=1):
        self.children = tuple(tuple(map(index, kids)) for kids in children)
        self.root, self.leaf_nodes = index(root), tuple(map(index, leaf_nodes))
        graph = dict(enumerate(self.children))
        child_ids = sorted(c for kids in self.children for c in kids)
        if self.root not in graph or child_ids != sorted(graph.keys() - {self.root}):
            raise ValueError("Invalid or repeated child in rooted tree")
        if sorted(self.leaf_nodes) != [n for n, kids in graph.items() if not kids]:
            raise ValueError("Leaf order must list each leaf exactly once")
        self.postorder = tuple(TopologicalSorter(graph).static_order())
        self.length = np.asarray(branch_lengths, dtype=np.float64)
        if (self.length.shape != (len(self.children),) or not np.isfinite(self.length).all()
                or np.any(self.length < 0)):
            raise ValueError("Every node requires a finite nonnegative branch length")
        self.model, self.frequencies, self.rate_matrix, exchange = _model_parameters(
            model, frequencies, kappa, rates)
        if backend not in ("native-cpu", "native-cuda"):
            raise ValueError("Backend must be native-cpu or native-cuda")
        if not 1 <= index(threads) <= 2**31 - 1:
            raise ValueError("Native thread count must be a positive 32-bit integer")
        self.backend = backend
        self.metadata = dict(model=self.model, frequencies=self.frequencies.tolist(),
                             exchangeabilities_ac_ag_at_cg_ct_gt=exchange.tolist(),
                             length_unit="expected_substitutions_per_site", backend=self.backend,
                             precision="float64")
        self.native = NativeTree(self, threads)

    def working_bytes_per_pattern(self, nodes=(), edges=(), joint_edges=()):
        """Working arrays per pattern, excluding fixed model and allocator overhead."""
        fields = 1 + 4 * len(nodes) + len(edges) + 16 * len(joint_edges)
        return 96 * len(self.children) + 16 * fields + 4 * len(self.leaf_nodes) + 2048

    # Prune with [felsenstein_1981], eqs. 4–5. Outside messages recover node and edge marginals
    # [kschischang_frey_loeliger_2001], including ancestral-state posteriors [yang_kumar_nei_1995].
    def evaluate(self, masks, *, nodes=(), edges=(), joint_edges=()):
        """Evaluate one ordered batch. Impossible rows return -inf and NaN marginals."""
        nodes, edges, joint_edges = (set(map(index, ids)) for ids in (nodes, edges, joint_edges))
        edge_nodes = edges | joint_edges
        if self.root in edge_nodes or any(not 0 <= n < len(self.children) for n in nodes | edge_nodes):
            raise ValueError("Node or edge endpoint outside the rooted tree")
        masks = np.asarray(masks)
        if (masks.ndim != 2 or masks.shape[1] != len(self.leaf_nodes)
                or masks.dtype.kind not in "ui" or np.any(masks < 0) or np.any(masks > 15)):
            raise ValueError("Masks must be an integer matrix with one 0..15 column per tip")
        return self.native.evaluate(masks, nodes, edges, joint_edges)
