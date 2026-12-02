#!/usr/bin/env python3
"""Compare native CPU/CUDA with independent enumeration and frozen IQ-TREE."""
import argparse
from functools import partial
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from est_sfs_accel.phylo_input import read_tree
from est_sfs_accel.phylo_likelihood import LikelihoodEngine
from est_sfs_accel.phylo_native import library_path
from phylo_oracle import study
from phylo_reroot import fixture


def measured(ref, actual):
    assert ref.shape == actual.shape
    for predicate in (np.isnan, np.isneginf, np.isposinf):
        np.testing.assert_array_equal(predicate(ref), predicate(actual))
    finite = np.isfinite(ref)
    return float(np.max(np.abs(ref[finite]-actual[finite]), initial=0))


def randomized(backend, threads=1):
    """Replay varying taxon IDs/column orders, all-state masks and site selections."""
    rng = np.random.default_rng(5124089)
    rows = []
    for tips in (4, 10, 25, 100, 200, 500):
        children, _, _ = fixture(tips)
        order = rng.permutation(len(children))
        graph = [[] for _ in children]
        for old, kids in enumerate(children):
            graph[order[old]] = list(rng.permutation([order[c] for c in kids])) if kids else []
        root, leaves = order[-1], rng.permutation(order[:tips])
        lengths = 10.**rng.uniform(-5, 2.1, size=len(graph))
        lengths[order[0]] = 0
        lengths[order[1]] = 1e-307
        masks = rng.integers(0,16,(26,tips),dtype=np.uint8)
        masks[0] = 0
        masks[1] = 15
        for model in ("JC69", "HKY85", "GTR"):
            kwargs = {} if model == "JC69" else {"frequencies": rng.dirichlet([1.]*4)}
            if model == "HKY85":
                kwargs["kappa"] = 2.3
            if model == "GTR":
                kwargs["rates"] = 10.**rng.uniform(-2, 2, size=6)
            tree = graph, lengths, root, leaves
            ref = LikelihoodEngine(*tree, model=model, backend="native-cpu", **kwargs)
            new = LikelihoodEngine(*tree, model=model, backend=backend, threads=threads, **kwargs)
            nodes = sorted(set([root, *rng.choice(len(graph), min(13,len(graph)), replace=False)]))
            edges = [v for v in nodes if v != root]
            outputs = {"nodes": nodes, "edges": edges, "joint_edges": edges}
            baseline, result = ref.evaluate(masks, **outputs), new.evaluate(masks, **outputs)
            errors = {"transition": measured(ref.transition_matrices, new.transition_matrices),
                      "log_likelihood": measured(baseline.log_likelihood, result.log_likelihood)}
            for attr in ("marginals", "edge_change", "edge_joint"):
                expected = getattr(baseline, attr)
                actual = getattr(result, attr)
                assert expected.keys() == actual.keys()
                errors[attr] = max(measured(expected[n], actual[n]) for n in actual)
            if not all(err <= (2e-9 if k == "log_likelihood" else 2e-11) for k, err in errors.items()):
                raise ValueError((tips, model, errors))
            rows.append(dict(tips=tips, model=model, errors=errors))
    return rows


def iqtree(backend):
    fixture = ROOT/"tests/data/phylo-iqtree-500.json.gz"
    with gzip.open(fixture) as src:
        data = json.load(src)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/"tree.nwk"
        path.write_text(data["tree"])
        tree = read_tree(path)
    code = dict(A=1, C=2, G=4, T=8, N=15)
    masks = np.array([[code[b] for b in data["sequences"][tree.ids[n]]] for n in tree.tips], np.uint8).T
    nodes = [tree.index[k] for k in data["marginals"]]
    result = LikelihoodEngine(tree.children, tree.length, tree.root, tree.tips, backend=backend).evaluate(masks, nodes=nodes)
    error = max(measured(np.asarray(values),result.marginals[tree.index[k]]) for k, values in data["marginals"].items())
    assert error <= 5.01e-6
    return dict(tips=len(tree.tips), nodes=len(nodes), patterns=len(masks), max_abs_probability=error,
                tolerance=5.01e-6, fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["native-cpu","native-cuda"], default="native-cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    a=p.parse_args()
    components = ["cpu", "cuda"] if a.backend == "native-cuda" else ["cpu"]
    result = dict(platform=platform.platform(), backend=a.backend, threads=a.threads,
                  randomized_reference="native-cpu with one thread", exact_reference="SciPy expm and exhaustive enumeration",
                  sha256={c: hashlib.sha256(library_path(c).read_bytes()).hexdigest() for c in components},
                  enumeration=study(partial(LikelihoodEngine, threads=a.threads),a.backend),
                  randomized=randomized(a.backend, a.threads), iqtree=iqtree(a.backend))
    a.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
