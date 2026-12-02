"""End-to-end prepared alignment and lossless posterior reconstruction."""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pysam
import pytest

from est_sfs_accel.cli import main
from est_sfs_accel.phylo_input import read_tree
from est_sfs_accel.phylo_likelihood import LikelihoodEngine

pytestmark = pytest.mark.usefixtures("cpu_library")


def alignment(path, rows):
    columns = "".join(f">{tip}\n{''.join(states)}\n"
                      for tip, states in zip("ABCD", zip(*rows), strict=False))
    path.write_text(columns)
    pysam.faidx(str(path))
    return path


def read(path):
    data = pq.read_table(path)
    meta = json.loads(data.schema.metadata[b"fastestsfs"])
    posterior = data["posterior"].combine_chunks()
    assert posterior.type.value_type == pa.float64()
    values = posterior.values.to_numpy().reshape(len(data), len(meta["node_ids"]), 4)
    return data, meta, values


def test_focal_lineage_and_lossless_all_node_roundtrip(tmp_path):
    states = ("AAAA", "AACC", "ACGG", "ACGT", "RyNW", "--?N", "?NN?", "AACC")
    fasta = alignment(tmp_path/"dna.fa", states)
    tree_path = tmp_path/"tree.nwk"
    tree_path.write_text("((A:.08,B:.02)AB:.09,(C:.03,D:.04)CD:.11)Root;")
    ages = tmp_path/"ages.tsv"
    ages.write_text("node\tage\tunit\nA\t0\tMa\nAB\t6\tMa\nRoot\t12\tMa\n")
    cmd = ["phylo", "--tree", str(tree_path), "--alignment", str(fasta),
           "--ages", str(ages), "--reference-tip", "A", "--batch-size", "3",
           "--model", "GTR", "--frequencies", ".1,.2,.3,.4", "--rates", "1,2,3,4,5,6"]
    full, focal = tmp_path/"all.parquet", tmp_path/"focal.parquet"
    assert main([*cmd, "--output", str(full), "--nodes", "all"]) == 0
    assert main([*cmd, "--output", str(focal), "--focal", "A"]) == 0
    assert pq.ParquetFile(full).num_row_groups == 3
    all_rows, metadata, matrix = read(full)
    _, focal_metadata, focal_matrix = read(focal)
    assert set(metadata["node_ids"]) == {"AB", "CD", "Root"}
    assert set(focal_metadata["node_ids"]) == {"AB", "Root"}
    assert metadata["tip_ids"] == list("ABCD")
    assert {n["node_id"]: n["age"] for n in metadata["tree"]}["AB"] == 6
    assert metadata["age_units"] == "Ma"
    assert all_rows["column"].to_pylist() == list(range(1, 9))
    assert all_rows["pos"].to_pylist() == [1, 2, 3, 4, 5, None, 6, 7]
    assert all_rows["observed"].to_pylist() == [state.encode() for state in states]
    assert all_rows["status"].to_pylist() == ["ok"]*5 + ["prior_only"]*2 + ["ok"]
    for i, name in enumerate(focal_metadata["node_ids"]):
        original = matrix[:, metadata["node_ids"].index(name)]
        np.testing.assert_array_equal(focal_matrix[:, i].view("u8"), original.view("u8"))
    tree = read_tree(tree_path)
    lookup = dict(A=1, C=2, G=4, T=8, R=5, y=10, W=9, N=15)
    masks = np.array([[lookup.get(base, 0) for base in row] for row in states], np.uint8)
    nodes = [tree.index[name] for name in metadata["node_ids"]]
    model = LikelihoodEngine(tree.children, tree.length, tree.root, tree.tips,
                             model="GTR", frequencies=[.1,.2,.3,.4], rates=[1,2,3,4,5,6])
    expected = model.evaluate(masks, nodes=nodes)
    np.testing.assert_array_equal(all_rows["log_likelihood"].to_numpy().view("u8"),
                                  expected.log_likelihood.view("u8"))
    for i, node in enumerate(nodes):
        np.testing.assert_array_equal(matrix[:, i].view("u8"), expected.marginals[node].view("u8"))
    np.testing.assert_allclose(matrix.sum(axis=2), 1, rtol=0, atol=4e-16)


def test_zero_length_impossible_status_and_publication(tmp_path):
    fasta = alignment(tmp_path/"dna.fa", ["AC", "AA", "NN"])
    tree = tmp_path/"tree.nwk"
    tree.write_text("(A:0,B:0)R;")
    out = tmp_path/"result.parquet"
    cmd = ["phylo", "--tree", str(tree), "--alignment", str(fasta), "--output", str(out)]
    assert main(cmd) == 0
    table, _, matrix = read(out)
    assert table["status"].to_pylist() == ["impossible", "ok", "prior_only"]
    assert np.isneginf(table["log_likelihood"][0].as_py())
    assert np.isnan(matrix[0]).all()
    np.testing.assert_array_equal(matrix[1:, 0], [[1.,0.,0.,0.], [.25]*4])
    before = out.read_bytes()
    assert main(cmd) == 1
    assert out.read_bytes() == before
