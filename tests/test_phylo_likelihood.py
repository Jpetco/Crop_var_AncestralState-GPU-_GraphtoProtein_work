"""Exact small-tree controls and conditioning at hundreds of taxa."""

from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose

from est_sfs_accel.phylo_likelihood import LikelihoodEngine

pytestmark = pytest.mark.usefixtures("cpu_library")


def jc(t):
    different = -np.expm1(-4 * t / 3) / 4
    return different + np.eye(4) * (1 - 4 * different)


def test_invariant_biallelic_triallelic_quadallelic_full_posterior():
    # Two focal individuals carrying A/C and two outgroups carrying G. Outgroup
    # evidence can support an ancestral allele absent from the focal population.
    tip_states = np.array([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 2, 2], [0, 1, 2, 3]])
    lengths = [1.7, 1.2, .001, .003]
    eng = LikelihoodEngine([(1, 2, 3, 4), (), (), (), ()], [0, *lengths], 0, [1, 2, 3, 4])
    result = eng.evaluate(1 << tip_states, nodes=[0], edges=[1], joint_edges=[1])
    p = [jc(t) for t in lengths]
    for i, states in enumerate(tip_states):
        # Original star likelihood, summing over the four possible parent bases.
        root_weight = .25 * np.prod([m[:, b] for m, b in zip(p, states)], axis=0)
        posterior = root_weight / root_weight.sum()
        assert_allclose(result.marginals[0][i], posterior, atol=2e-14)
        assert_allclose(result.log_likelihood[i], np.log(root_weight.sum()), atol=2e-14)
        expected_joint = np.zeros((4, 4))
        expected_joint[:, states[0]] = posterior
        assert_allclose(result.edge_joint[1][i], expected_joint, atol=2e-14)
        assert_allclose(result.edge_change[1][i], 1 - posterior[states[0]], atol=2e-14)
    assert result.marginals[0][2, 2] > .999


def uniformization(pi, exchange, length):
    # Independent CTMC exponential via a Poisson mixture of discrete transitions.
    q = np.zeros((4, 4))
    for (a, b), rate in zip(((0,1),(0,2),(0,3),(1,2),(1,3),(2,3)), exchange, strict=True):
        q[a, b], q[b, a] = rate * pi[b], rate * pi[a]
    q -= np.diag(q.sum(axis=1))
    q /= -np.dot(pi, np.diag(q))
    bound = max(-np.diag(q))
    transition = np.eye(4) + q / bound
    mass, step = np.exp(-bound * length), np.eye(4)
    result = mass * step
    for n in range(1, 60):
        mass *= bound * length / n
        step = step @ transition
        result += mass * step
    return result


@pytest.mark.parametrize("model, exchange", [
    ("HKY85", [1., 3., 1., 1., 3., 1.]),
    ("GTR", [1., .5, 2., .25, 3., 1.5])])
def test_internal_and_edge_posteriors_by_complete_enumeration(model, exchange):
    pi = np.array([.1, .2, .4, .3])
    children = [(1, 4), (2, 3), (), (), ()]
    length = [0., .3, .2, .15, .4]
    tips = [3, 4, 2]  # Tip columns deliberately differ from traversal order.
    kwargs = {"rates": exchange} if model == "GTR" else {"kappa": 3.}
    eng = LikelihoodEngine(children, length, 0, tips, model=model, frequencies=pi, **kwargs)
    patterns = np.array([[5, 10, 4], [1, 2, 8], [0, 15, 0]], dtype=np.uint8)
    result = eng.evaluate(patterns, nodes=range(5), edges=range(1, 5), joint_edges=range(1, 5))
    states = np.array(list(product(range(4), repeat=5)))
    prob = pi[states[:, 0]]
    for parent, kids in enumerate(children):
        for child in kids:
            transition = uniformization(pi, exchange, length[child])
            prob = prob * transition[states[:, parent], states[:, child]]
    for i, pattern in enumerate(patterns):
        admissible = np.all(((1 << states[:, tips]) & np.where(pattern == 0, 15, pattern)) != 0, axis=1)
        weight = prob * admissible
        assert_allclose(result.log_likelihood[i], np.log(weight.sum()), atol=1e-13)
        weight /= weight.sum()
        for parent, kids in enumerate(children):
            marginal = np.bincount(states[:, parent], weights=weight, minlength=4)
            assert_allclose(result.marginals[parent][i], marginal, atol=1e-13)
            for child in kids:
                joint = np.bincount(4 * states[:, parent] + states[:, child],
                                    weights=weight, minlength=16).reshape(4, 4)
                assert_allclose(result.edge_joint[child][i], joint, atol=1e-13)
                assert_allclose(result.edge_change[child][i], joint[~np.eye(4, dtype=bool)].sum(),
                                atol=1e-13)


def test_zero_length_conflict_and_retained_valid_pattern():
    eng = LikelihoodEngine([(1,2), (), ()], [0,0,0], 0, [1,2])
    result = eng.evaluate([[1,2],[5,6]], nodes=[0,1,2], edges=[1,2], joint_edges=[1])
    assert np.isneginf(result.log_likelihood[0])
    for arr in [*result.marginals.values(), *result.edge_change.values(), *result.edge_joint.values()]:
        assert np.isnan(arr[0]).all()
    assert_allclose(result.log_likelihood[1], np.log(.25))
    assert_allclose(result.marginals[0][1], [0,0,1,0])
    assert result.edge_change[2][1] == 0


def test_500_tip_star_preserves_extremely_unlikely_conditioned_state():
    n = 500
    t = .00001
    eng = LikelihoodEngine([tuple(range(1, n+1)), *[()] * n],
                           [0, 0, *[t]*(n-1)], 0, range(1,n+1))
    patterns = np.array([[2, *[1]*(n-1)], [0]*n], dtype=np.uint8)
    result = eng.evaluate(patterns, nodes=[0,1], edges=[1,2])
    # The zero-length observed C requires a C root even with 499 short A edges.
    expected = np.log(.25) + (n-1) * np.log(jc(t)[1,0])
    assert expected < -1000
    assert_allclose(result.log_likelihood, [expected, 0], atol=3e-10, rtol=0)
    assert_allclose(result.marginals[0], [[0,1,0,0], [.25]*4], atol=1e-12)
    assert_allclose(result.edge_change[1], 0)
    assert_allclose(result.edge_change[2][0], 1)


def test_500_tip_comb_with_one_observed_base():
    n = 500
    children = [(i+1, n-1+i) for i in range(n-2)]
    children.append((2*n-3, 2*n-2))
    children += [()] * n
    eng = LikelihoodEngine(children, [0]+[.002]*(2*n-2), 0, range(n-1,2*n-1))
    pattern = np.zeros((1, n), dtype=np.uint8)
    pattern[0,-1] = 4
    result = eng.evaluate(pattern, nodes=[0, n-2], edges=[1], joint_edges=[1])
    assert_allclose(result.log_likelihood, np.log(.25), atol=2e-13)
    assert_allclose(result.marginals[0][0], jc(.002*(n-1))[:,2], atol=2e-13)
    assert_allclose(result.marginals[n-2][0], jc(.002)[:,2], atol=2e-13)
    assert_allclose(result.edge_joint[1][0].sum(axis=1), result.marginals[0][0])


def test_long_edges_and_validation():
    eng = LikelihoodEngine([(),(0,)], [1e300,0], 1, [0], model="HKY85",
                           frequencies=[.1,.2,.3,.4])
    r = eng.evaluate([[1]], nodes=[1], edges=[0])
    assert_allclose(r.marginals[1], [[.1,.2,.3,.4]])
    assert_allclose(r.edge_change[0], [.9])
    with pytest.raises(ValueError, match="endpoint"):
        eng.evaluate([[4]], joint_edges=[1])
    with pytest.raises(ValueError, match="Masks"):
        eng.evaluate([[-1]])
    with pytest.raises(ValueError, match="child"):
        LikelihoodEngine([(1,1), ()], [0,1], 0, [1])


def test_optional_gpu_agrees_with_cpu_for_all_two_tip_masks():
    args = ([(1,2), (), ()], [0,.125,.5], 0, [1,2])
    try:
        gpu = LikelihoodEngine(*args, backend="native-cuda")
    except RuntimeError as exc:
        pytest.skip(str(exc))
    masks = np.array(list(product(range(16), repeat=2)), dtype=np.uint8)
    def run(eng):
        return eng.evaluate(masks, nodes=[0,1], edges=[1], joint_edges=[2])
    actual, expected = run(gpu), run(LikelihoodEngine(*args))
    assert_allclose(actual.log_likelihood, expected.log_likelihood, atol=2e-13)
    for a, b in ((actual.marginals, expected.marginals), (actual.edge_change, expected.edge_change),
                 (actual.edge_joint, expected.edge_joint)):
        for k in a:
            assert_allclose(a[k], b[k], atol=2e-13)


def test_nonobserved_state_can_have_highest_posterior_among_all_four():
    # On very long edges the root prior dominates. Only A and C occur among
    # these tips, while G remains a legitimate high-probability ancestor.
    pi = [.05, .05, .85, .05]
    eng = LikelihoodEngine([(1,2), (), ()], [0.,100.,100.], 0, [1,2],
                           model="HKY85", frequencies=pi, kappa=2.)
    r = eng.evaluate([[1,2]], nodes=[0])
    assert_allclose(r.marginals[0][0], pi, atol=1e-12)
    assert r.marginals[0][0].argmax() == 2
