"""Independent large-tree ASR checks by rerooting at each queried node.

Reversible fixed GTR permits rerooting at any internal vertex. This verifier
uses long-double Poisson uniformization and probability products rescaled after
each multiplication. It reconstructs a fresh orientation per query; it never
uses the production edge matrices, outside pass, sibling sums, or log pruning.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from est_sfs_accel.phylo_likelihood import LikelihoodEngine

PI = np.array([.12, .27, .23, .38], dtype=np.longdouble)
RATES = [.7, 2.1, .6, 1.3, 3., 1.2]
LENGTHS = [.002, .0125, .031, .207, .48, 1.1]


def uniformized(length):
    """Poisson series for exp(Qt) with a separate row-by-row Q construction."""
    q = np.zeros((4, 4), dtype=np.longdouble)
    pair = iter(RATES)
    for i in range(4):
        for j in range(i + 1, 4):
            rate = next(pair)
            q[i, j], q[j, i] = PI[j] * rate, PI[i] * rate
    q -= np.diag(q.sum(axis=1))
    q /= -sum(PI[i] * q[i, i] for i in range(4))
    bound = max(-q.diagonal())
    jump = np.eye(4, dtype=np.longdouble) + q / bound
    poisson = np.exp(-bound * length)
    power = np.eye(4, dtype=np.longdouble)
    answer = poisson * power
    for k in range(1, 81):
        power = power @ jump
        poisson *= bound * length / k
        answer += poisson * power
    return answer


def fixture(tips):
    rng = np.random.default_rng(9427 + tips)
    children = [[] for _ in range(tips)]
    pool = list(rng.permutation(tips))
    while len(pool) > 1:
        width = min(len(pool), int(rng.integers(2, 5)))
        kids = [pool.pop(int(rng.integers(len(pool)))) for _ in range(width)]
        pool.append(len(children))
        children.append(kids)
    length = list(map(float, rng.choice(LENGTHS, len(children))))
    length[-1] = 0.
    masks = rng.choice([0, 1, 2, 4, 8, 5, 10, 15], (20, tips))
    masks[0] = 0
    masks[1] = 1
    masks[2] = np.resize([1, 2], tips)
    masks[3] = np.resize([1, 2, 4], tips)
    masks[4] = np.resize([1, 2, 4, 8], tips)
    masks[5] = 0
    masks[5, :3] = [1, 5, 4]
    return children, length, masks.astype(np.uint8)


def at_reroot(neighbors, query, leaf_masks):
    parent = {query: None}
    level = [query]
    order = []
    while level:
        v = level.pop()
        order.append(v)
        for w, _ in neighbors[v]:
            if w != parent[v]:
                parent[w] = v
                level.append(w)
    likelihood = {}
    count = next(iter(leaf_masks.values())).shape[0]
    log_scale = np.zeros(count, dtype=np.longdouble)
    root_contributions = {}
    for v in reversed(order):
        value = np.ones((count, 4), dtype=np.longdouble)
        if v in leaf_masks:
            value *= leaf_masks[v]
        for w, edge in neighbors[v]:
            if w == parent[v]:
                continue
            evidence = likelihood[w] @ edge.T
            if v == query:
                root_contributions[w] = evidence
            value *= evidence
            scale = np.max(value, axis=1)
            value /= scale[:, None]
            log_scale += np.log(scale)
        likelihood[v] = value
    root_weight = likelihood[query] * PI
    mass = root_weight.sum(axis=1)
    posterior = root_weight / mass[:, None]
    changes = {}
    for w, edge in neighbors[query]:
        outside = np.broadcast_to(PI, (count, 4)).copy()
        for other, evidence in root_contributions.items():
            if other != w:
                outside *= evidence
        joint = outside[:, :, None] * edge * likelihood[w][:, None, :]
        joint /= joint.sum(axis=(1, 2))[:, None, None]
        changes[w] = joint
    return posterior, log_scale + np.log(mass), changes


def run_case(tips):
    children, length, masks = fixture(tips)
    root = len(children) - 1
    queries = np.unique(np.linspace(tips, root, 11, dtype=int)).tolist()
    selected_edges = [c for parent in queries for c in children[parent]]
    eng = LikelihoodEngine(children, length, root, range(tips), model="GTR",
                           frequencies=PI.astype(float), rates=RATES)
    estimated = eng.evaluate(masks, nodes=queries, edges=selected_edges, joint_edges=selected_edges)
    transitions = {t: uniformized(t) for t in set(length)}
    neighbors = [[] for _ in children]
    for i, kids in enumerate(children):
        for j in kids:
            edge = transitions[length[j]]
            neighbors[i].append((j, edge))
            neighbors[j].append((i, edge))
    masks = np.where(masks == 0, 15, masks)
    observations = {i: ((masks[:, i, None] & (1 << np.arange(4))) != 0) for i in range(tips)}
    errors = dict(log_likelihood=0., marginal=0., joint=0., different=0.)
    def record(field, actual, expected):
        if actual.shape != expected.shape:
            raise ValueError(f"Unexpected {field} dimensions")
        delta = abs(actual - expected)
        if not np.isfinite(delta).all():
            raise ValueError(f"Nonfinite {field} in a positive-likelihood control")
        errors[field] = max(errors[field], float(delta.max()))

    for query in queries:
        marginal, log_likelihood, joints = at_reroot(neighbors, query, observations)
        record("marginal", estimated.marginals[query], marginal)
        record("log_likelihood", estimated.log_likelihood, log_likelihood)
        for child in children[query]:
            joint = joints[child]
            edge = joint[:, ~np.eye(4, dtype=bool)].sum(axis=1)
            record("joint", estimated.edge_joint[child], joint)
            record("different", estimated.edge_change[child], edge)
    return dict(tips=tips, sites=masks.shape[0], queried_internal_nodes=queries,
                queried_edge_count=len(selected_edges), max_absolute_errors=errors)


def accurate(case):
    return all(error <= (2e-10 if what == "log_likelihood" else 2e-12)
               for what, error in case["max_absolute_errors"].items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = [run_case(tips) for tips in [50, 100, 200, 500]]
    result = {"algorithm": "Independent rerooted probability-domain pruning at every selected internal node, Poisson-series GTR transition probabilities, long-double arithmetic",
              "oracle_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "longdouble_mantissa_bits": np.finfo(np.longdouble).nmant,
              "candidate_sha256": hashlib.sha256((ROOT / "est_sfs_accel/phylo_likelihood.py").read_bytes()).hexdigest(),
              "absolute_tolerances": {"log_likelihood": 2e-10, "posterior": 2e-12},
              "cases": cases}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if all(map(accurate, cases)) else 1)
