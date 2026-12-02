#!/usr/bin/env python3
"""Verify marginal ASR using exhaustive joint endpoint assignments and SciPy expm."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = np.arange(4)


def model_parameters(name):
    if name == "JC69":
        return np.full(4, 0.25), np.ones(6)
    rates = [1, 2.5, 1, 1, 2.5, 1] if name == "HKY85" else [0.5, 2.0, 0.8, 1.3, 1.7, 1.0]
    return np.array([0.1, 0.2, 0.3, 0.4]), np.asarray(rates)


def reference(children, lengths, root, tips, masks, model):
    """Sum the full joint distribution over all 4**nodes labeled endpoint assignments."""
    pi, rates = model_parameters(model)
    r = np.zeros((4, 4))
    r[np.triu_indices(4, k=1)] = rates
    q = (r + r.T) * pi
    q -= np.diag(q.sum(axis=1))
    q /= -pi @ np.diag(q)
    n = len(children)
    states = np.asarray(list(itertools.product(range(4), repeat=n)), dtype=np.int8)
    weight = pi[states[:, root]].copy()
    edges = [(parent, child) for parent, kids in enumerate(children) for child in kids]
    for parent, child in edges:
        matrix = expm(lengths[child] * q)
        weight *= matrix[states[:, parent], states[:, child]]
    ll, nodes, changes, joints = [], [], [], []
    for pattern in masks:
        mask = np.where(pattern == 0, 15, pattern)
        accepted = ((1 << states[:, tips]) & mask).all(axis=1)
        w = weight[accepted]
        visible = states[accepted]
        ll.append(np.log(w.sum()))
        w = w / w.sum()
        nodes.append([np.bincount(visible[:, k], weights=w, minlength=4) for k in range(n)])
        changes.append([w[visible[:, parent] != visible[:, child]].sum() for parent, child in edges])
        joints.append([np.bincount(4*visible[:, parent] + visible[:, child], weights=w,
                                   minlength=16).reshape(4, 4) for parent, child in edges])
    return np.asarray(ll), np.asarray(nodes), np.asarray(changes), np.asarray(joints), edges


def study(engine_type, backend):
    cases = []
    patterns = np.array([
        [1, 1, 1, 1], [1, 2, 1, 2], [1, 2, 4, 1], [1, 2, 4, 8],
        [15, 0, 15, 0], [5, 3, 12, 8], [0, 2, 0, 1], [15, 8, 4, 1],
    ], dtype=np.uint8)
    rng = np.random.default_rng(121381)
    patterns = np.vstack([patterns, rng.integers(1, 16, (20, 4), dtype=np.uint8)])
    for name, children in (
        ("star", [[], [], [], [], [0, 1, 2, 3]]),
        ("balanced", [[], [], [], [], [0, 1], [2, 3], [4, 5]]),
        ("comb", [[], [], [], [], [0, 1], [4, 2], [5, 3]]),
    ):
        root = len(children) - 1
        tips = list(range(4))
        for branch_name, lengths in (
            ("uneven", [.043, .23, .09, .004, .17, .19, 0]),
            ("long-short-zero", [0, .00001, 1.7, 8.5, .619, .41, 0]),
        ):
            lengths = lengths[:len(children)]
            lengths[root] = 0.0
            for model in ["JC69", "HKY85", "GTR"]:
                pi, rates = model_parameters(model)
                options = {"model": model, "backend": backend}
                if model != "JC69":
                    options["frequencies"] = pi
                if model == "HKY85":
                    options["kappa"] = 2.5
                if model == "GTR":
                    options["rates"] = rates
                engine = engine_type(children, lengths, root, tips, **options)
                logs, marginals, change, joints, edges = reference(children, lengths, root, tips, patterns, model)
                internal = [i for i, kids in enumerate(children) if kids]
                selection = [c for _, c in edges]
                out = engine.evaluate(patterns, nodes=internal, edges=selection, joint_edges=selection)
                got_joints = np.stack([out.edge_joint[c] for c in selection], axis=1)
                got = np.stack([out.marginals[i] for i in internal], axis=1)
                got_change = np.stack([out.edge_change[c] for _, c in edges], axis=1)
                err = np.abs(got - marginals[:, internal])
                metrics = {
                    "max_abs_log_likelihood": float(np.abs(out.log_likelihood - logs).max()),
                    "max_abs_node_probability": float(err.max()),
                    "max_abs_branch_joint_cell": float(np.abs(got_joints - joints).max()),
                    "max_abs_endpoint_change": float(np.abs(got_change - change).max()),
                }
                if not all(np.isfinite(list(metrics.values()))) or max(metrics.values()) > 2e-9:
                    raise AssertionError((name, branch_name, model, metrics))
                missing_minima = []
                for index, mask in enumerate(patterns[:3]):
                    unobserved = [i for i in BASE if not any(mask & (1 << i))]
                    # Long-short-zero cases can impose zero mass at a node incident to a fixed endpoint.
                    missing_minima.append(float(got[index, :, unobserved].min()))
                cases.append(dict(tree=name, branches=branch_name, model=model, sites=len(patterns),
                                  internal_nodes=len(internal), edges=len(edges), **metrics,
                                  allele_count_1_to_4_max_abs=[float(x) for x in err[:4].max(axis=(1, 2))],
                                  unobserved_base_min_p=missing_minima))
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--backend", choices=("native-cpu", "native-cuda"), default="native-cpu")
    args = p.parse_args()
    from est_sfs_accel.phylo_likelihood import LikelihoodEngine
    result = study(LikelihoodEngine, args.backend)
    args.report.write_text(json.dumps({"backend": args.backend, "tolerance": 2e-9, "cases": result},
                                      indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
