"""Replay permanent external IQ-TREE fixed-tree posterior values in CPU-only CI."""
import json
from pathlib import Path

import numpy as np
import pytest

from est_sfs_accel.phylo_input import read_tree
from est_sfs_accel.phylo_likelihood import LikelihoodEngine

pytestmark = pytest.mark.usefixtures("cpu_library")


@pytest.mark.parametrize("model", ["JC69", "HKY85", "GTR"])
def test_iqtree_internal_node_probability_vectors(model, tmp_path):
    data = json.loads((Path(__file__).parent/"data/phylo-iqtree.json").read_text())
    path = tmp_path/"known.nwk"
    path.write_text(data["tree"])
    tree = read_tree(path)
    params = {}
    if model != "JC69":
        params["frequencies"] = [.1, .2, .3, .4]
    if model == "HKY85":
        params["kappa"] = 2.5
    if model == "GTR":
        params["rates"] = [.5, 2., .8, 1.3, 1.7, 1.]
    bit = {"A": 1, "C": 2, "G": 4, "T": 8, "N": 15}
    masks = np.array([[bit[b] for b in data["sequences"][tree.ids[n]]] for n in tree.tips],
                     dtype=np.uint8).T
    assert {len(set(row) - {15}) for row in masks} == {1, 2, 3, 4}
    refs = data["marginals"][model]
    nodes = [tree.index[label] for label in refs]
    got = LikelihoodEngine(tree.children, tree.length, tree.root, tree.tips, model=model,
                           **params).evaluate(masks, nodes=nodes)
    for label, expected in refs.items():
        # IQ-TREE .state writes five digits after the decimal point.
        np.testing.assert_allclose(got.marginals[tree.index[label]], expected, atol=5.01e-6, rtol=0)


def test_500_species_external_posteriors(tmp_path):
    """Replay eight archived columns at all 498 internal nodes shared with IQ-TREE."""
    import gzip
    with gzip.open(Path(__file__).parent / "data/phylo-iqtree-500.json.gz", "rt") as stream:
        fixture = json.load(stream)
    path = tmp_path / "tree.nwk"
    path.write_text(fixture["tree"])
    tree = read_tree(path)
    bits = {"A": 1, "C": 2, "G": 4, "T": 8, "N": 15}
    masks = np.array([[bits[b] for b in fixture["sequences"][tree.ids[i]]] for i in tree.tips], np.uint8).T
    nodes = {tree.index[n]: expected for n, expected in fixture["marginals"].items()}
    assert len(nodes) == 498
    result = LikelihoodEngine(tree.children, tree.length, tree.root, tree.tips).evaluate(masks, nodes=nodes)
    for i, expected in nodes.items():
        np.testing.assert_allclose(result.marginals[i], expected, atol=5.01e-6, rtol=0)
