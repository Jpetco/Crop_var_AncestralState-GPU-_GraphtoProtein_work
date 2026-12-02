"""Native-only regression checks for memory layouts, scientific support and thread determinism."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq
import pysam
import pytest

from est_sfs_accel.phylo_likelihood import LikelihoodEngine

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def native(native_dir, monkeypatch):
    monkeypatch.setenv("FASTESTSFS_PHYLO_DIR", str(native_dir))
    return lambda *args, **kw: LikelihoodEngine(*args, backend="native-cpu", **kw)


def test_subnormal_supported_and_structurally_impossible(native):
    tree = [[1,2], [], []]
    r = native(tree, [0, 1e-310, 0], 0, [1,2]).evaluate([[0,15]], nodes=[0], edges=[1], joint_edges=[1])
    small = r.edge_joint[1][0,0,1]
    assert small > 0 and abs(small - .25*(1e-310/3)) <= 4*np.nextafter(0.,1.)
    assert r.log_likelihood.item() == 0
    engine = native(tree, [0,0,0], 0, [1,2])
    r = engine.evaluate([[1,2]], nodes=[0,1,2], edges=[1,2], joint_edges=[1,2])
    assert np.isneginf(r.log_likelihood[0])
    assert all(np.isnan(a).all() for d in (r.marginals,r.edge_change,r.edge_joint) for a in d.values())
    empty = engine.evaluate(np.empty((0,2),np.uint8), nodes=[0], edges=[1], joint_edges=[2])
    assert empty.log_likelihood.shape == (0,)
    assert empty.marginals[0].shape == (0,4)
    assert empty.edge_joint[2].shape == (0,4,4)


def test_threads_and_simultaneous_changing_selections(native):
    tree = ([(1,4), (2,3), (), (), ()], [.0,.1,.2,.3,.4], 0, [4,2,3])
    e1, e4 = native(*tree,threads=1), native(*tree,threads=4)
    masks = np.random.default_rng(731).integers(0,16,(1027,3),np.uint8)
    choices = [[0],[0,1,4],[2,3]]*5
    def evaluate(nodes):
        opts = dict(nodes=nodes, edges=[2], joint_edges=[4])
        row, ref = e4.evaluate(masks,**opts), e1.evaluate(masks,**opts)
        pairs = [(row.log_likelihood, ref.log_likelihood)]
        for key in ("marginals","edge_joint","edge_change"):
            pairs.extend((value,getattr(ref,key)[k]) for k,value in getattr(row,key).items())
        for actual, expected in pairs:
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(evaluate, choices))


def test_one_tip_ambiguous_and_extreme_transition(native):
    eng = native([()], [0], 0, [0], model="GTR", frequencies=[.1,.2,.3,.4], rates=[1,2,3,4,5,6])
    got = eng.evaluate([[5],[0],[2]], nodes=[0])
    np.testing.assert_allclose(got.marginals[0], [[.25,0,.75,0],[.1,.2,.3,.4],[0,1,0,0]], atol=2e-15)
    long = native([[1],[]], [0,1e300], 0, [1], model="HKY85", frequencies=[.1,.2,.3,.4])
    np.testing.assert_allclose(long.transition_matrices[1], np.repeat([[.1,.2,.3,.4]],4,axis=0), atol=2e-15)


def test_cuda_requires_a_real_device(native_dir, monkeypatch):
    monkeypatch.setenv("FASTESTSFS_PHYLO_DIR", str(native_dir))
    try:
        gpu = LikelihoodEngine([[1,2],(),()], [0,.1,.2], 0, [1,2],backend="native-cuda")
    except RuntimeError as exc:
        pytest.skip(str(exc))
    cpu = LikelihoodEngine([[1,2],(),()], [0,.1,.2], 0, [1,2],backend="native-cpu")
    rng = np.random.default_rng(31)
    for n,nodes in ((129,[0]),(1,[2]),(0,[1,2]),(1,[0]),(99,[0]),(1025,[1,2])):
        masks = rng.integers(0,16,(n,2),np.uint8)
        opts = dict(nodes=nodes, edges=[1],joint_edges=[2])
        a,b = gpu.evaluate(masks,**opts),cpu.evaluate(masks,**opts)
        np.testing.assert_allclose(a.log_likelihood,b.log_likelihood,atol=2e-13)
        for key in ("marginals","edge_change","edge_joint"):
            for k,v in getattr(a,key).items():
                np.testing.assert_allclose(v,getattr(b,key)[k],atol=2e-13)

def test_f81_joint_log_likelihood_below_double_minimum(native):
    pi = np.array([.5, 1e-200, .25, .25])
    tree = [[1,2],(),()], [0,0,1e-200], 0, [1,2]
    if np.finfo(np.longdouble).minexp == np.finfo(float).minexp:
        with pytest.raises(ValueError, match="logarithmic range"):
            native(*tree, model="HKY85", frequencies=pi, kappa=1)
        return
    engine = native(*tree, model="HKY85", frequencies=pi, kappa=1)
    # Under F81, P(A→C) = pi_C * (1-exp(-t/(1-sum(pi²)))).
    expected = np.log(pi[0]) + np.log(pi[1]) + np.log(-np.expm1(-1e-200/(1-np.dot(pi,pi))))
    result = engine.evaluate([[1,2]], nodes=[0], edges=[2], joint_edges=[2])
    np.testing.assert_allclose(result.log_likelihood, [expected], rtol=0, atol=3e-12)
    assert np.array_equal(result.marginals[0], [[1,0,0,0]])
    assert result.edge_change[2].item() == result.edge_joint[2][0,0,1] == 1

def test_normalized_exchangeability_survives_unscaled_underflow(native):
    if np.finfo(np.longdouble).minexp == np.finfo(float).minexp:
        pytest.skip("Extended-range intermediate unavailable on this platform")
    eng = native([[1],()], [0,.1], 0, [1], model="GTR", rates=[5e-324,.0001,.0001,.0001,.0001,1.])
    assert eng.rate_matrix[0,1] == 1e-323
    assert np.isfinite(eng.evaluate([[2]],nodes=[0]).marginals[0]).all()


def test_native_gtr_cli_without_scipy_or_cupy(native_dir, tmp_path):
    import json
    import os
    alignment, tree, out = tmp_path/"aln.fa", tmp_path/"tree.nwk", tmp_path/"out.parquet"
    alignment.write_text(">A\nACGN\n>B\nGTAC\n")
    pysam.faidx(str(alignment))
    tree.write_text("(A:0.1,B:0.3)Root;")
    code = """import sys
for name in ('scipy', 'cupy', 'cupyx'):
    sys.modules[name] = None
from est_sfs_accel.cli import main
raise SystemExit(main())
"""
    env = dict(os.environ, FASTESTSFS_PHYLO_DIR=str(native_dir), PYTHONPATH=str(ROOT))
    subprocess.run([sys.executable, "-c", code, "phylo", "--tree", str(tree), "--alignment", str(alignment),
                    "--reference-tip", "A", "--output", str(out),
                    "--backend", "native-cpu", "--model", "GTR", "--frequencies", ".1,.2,.3,.4",
                    "--rates", "1,2,3,4,5,6", "--nodes", "all"],
                   env=env, cwd=tmp_path, check=True)
    result = pq.read_table(out)
    meta = json.loads(result.schema.metadata[b"fastestsfs"])
    assert len(result) == 4 and meta["node_ids"] == ["Root"]
