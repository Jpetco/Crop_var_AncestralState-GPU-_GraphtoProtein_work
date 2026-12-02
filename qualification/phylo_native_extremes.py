"""Independent rare-state controls on a 500-taxon star using mpmath products."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from est_sfs_accel.phylo_likelihood import LikelihoodEngine
from est_sfs_accel.phylo_native import library_path

SEED = 268273
LARGE_CASES = [
    ('F81 rare C and subnormal transitions', [.5,1e-200,.25,.25], None, [1e-110,1e-9,.17,2.3]),
    ('F81 dominant A', [1-6e-12,1e-12,2e-12,3e-12], None, [1e-18,1e-12,4e-12,.37]),
    ('GTR unequal exchanges', [.75,.000001,.049999,.20], [1e-24,1e-12,4.,1e-5,6.,.12], [1e-35,1e-15,.018,.91]),
]


def reference_matrices(pi, rates, times):
    if rates is None:
        scale = 1 / sum(pi[a]*pi[b] for a in range(4) for b in range(4) if a != b)
        def transition(t):
            changed = -mp.expm1(-scale*t)
            return mp.matrix([
                [int(a == b)*(1-changed) + pi[b]*changed for b in range(4)] for a in range(4)])
    else:
        q = mp.matrix(4)
        for (a,b), x in zip(((0,1),(0,2),(0,3),(1,2),(1,3),(2,3)), rates):
            q[a,b], q[b,a] = x*pi[b], x*pi[a]
        for a in range(4):
            q[a,a] = -sum(q[a,b] for b in range(4))
        q /= -sum(pi[a]*q[a,a] for a in range(4))
        def transition(t):
            return mp.expm(q*t)
    return [transition(mp.mpf(t)) for t in times]


def run(label, freq, rates, times, masks, backend):
    # Enumerate the four root states. Each leaf contributes a single independent factor.
    tips = masks.shape[1]
    kwargs = dict(model='GTR', rates=rates) if rates else dict(model='HKY85', kappa=1.)
    eng = LikelihoodEngine([list(range(1,tips+1)), *([()] * tips)],
                           [0, *np.resize(times, tips)], 0, range(1,tips+1),
                           backend=backend, threads=2, frequencies=freq, **kwargs)
    selected = [1, 13, 67, 394]
    got = eng.evaluate(masks, nodes=[0, *selected], edges=selected, joint_edges=selected)
    pi = list(map(mp.mpf, freq))
    pi = [p/sum(pi) for p in pi]
    transitions = reference_matrices(pi, rates, times)
    allowed = [[b for b in range(4) if not m or m & (1 << b)] for m in range(16)]
    evidence = [[[sum(matrix[a,b] for b in allowed[m]) for a in range(4)] for m in range(16)]
                for matrix in transitions]
    errors = dict(log_likelihood=0., root=0., leaf=0., joint=0., different=0.)
    def record(key, actual, ref):
        delta = np.abs(actual - np.array(ref, dtype=float))
        assert np.isfinite(delta).all(), (label, key)
        errors[key] = max(errors[key], float(np.max(delta)))
    for i, row in enumerate(masks):
        # All benchmark branch lengths here are positive. Ambiguous evidence sums
        # every permitted state of the leaf. mpmath products need no scaling.
        factors = [evidence[j % len(times)][m] for j,m in enumerate(row)]
        weight = [pi[a]*mp.fprod(f[a] for f in factors) for a in range(4)]
        total = sum(weight)
        record('log_likelihood', got.log_likelihood[i], mp.log(total))
        record('root', got.marginals[0][i], [w/total for w in weight])
        for node in selected:
            j = node-1
            matrix = transitions[j % len(times)]
            joint = [[weight[a]*matrix[a,b]/(total*factors[j][a]) if b in allowed[row[j]] else 0
                      for b in range(4)] for a in range(4)]
            record('joint', got.edge_joint[node][i], joint)
            record('leaf', got.marginals[node][i], [sum(a[b] for a in joint) for b in range(4)])
            record('different', got.edge_change[node][i], sum(joint[a][b] for a in range(4) for b in range(4) if a!=b))
    return dict(case=label, frequencies=freq, rates_ac_ag_at_cg_ct_gt=rates, kappa=1. if not rates else None,
                positive_branch_lengths=times, max_absolute_errors=errors)


def underflow_control(backend):
    pi = [.5, 1e-200, .25, .25]
    t = 1e-200
    q = list(map(mp.mpf, pi))
    matrix = reference_matrices(q, None, [t])[0]
    expected = float(mp.log(q[0] * matrix[0, 1]))
    try:
        engine = LikelihoodEngine([[1,2], (), ()], [0,0,t], 0, [1,2], backend=backend,
                                  model='HKY85', kappa=1., frequencies=pi)
    except ValueError as error:
        if np.finfo(np.longdouble).minexp < -1400 or 'logarithmic range' not in str(error):
            raise
        return dict(status='explicitly outside host long double range', error=str(error))
    actual = engine.evaluate([[1,2]], nodes=[0,2], edges=[2], joint_edges=[2])
    joint = np.zeros((4,4))
    joint[0,1] = 1.
    np.testing.assert_array_equal(actual.edge_joint[2][0], joint)
    np.testing.assert_array_equal(actual.marginals[0][0], [1,0,0,0])
    np.testing.assert_array_equal(actual.marginals[2][0], [0,1,0,0])
    np.testing.assert_array_equal(actual.edge_change[2], [1.])
    ll = float(actual.log_likelihood[0])
    assert abs(ll-expected) < 2e-12
    return dict(status='finite', frequencies=pi, kappa=1., branch_lengths=[0.,t],
                observations='A,C', expected_log_likelihood=expected, measured_log_likelihood=ll,
                max_absolute_log_likelihood_error=abs(ll-expected))


def generator_control(backend):
    rates = [float(np.nextafter(0., 1.)), .0001, .0001, .0001, .0001, 1.]
    # For equal frequencies, normalized off-diagonal Q_ij = 2*r_ij / sum(r).
    expected = float(2*mp.mpf(rates[0])/mp.fsum(rates))
    try:
        engine = LikelihoodEngine([[1], ()], [0, .5], 0, [1], backend=backend,
                                  model='GTR', rates=rates)
    except ValueError as error:
        if np.finfo(np.longdouble).minexp < -1100 or 'representable' not in str(error):
            raise
        return dict(status='explicitly outside host long double range', error=str(error))
    measured = float(engine.rate_matrix[0, 1])
    assert measured == expected and measured > 0
    return dict(status='finite', exchangeabilities=rates, expected_q_ac=expected, measured_q_ac=measured)


def large_masks():
    rng = np.random.default_rng(SEED)
    masks = np.zeros((9,500),np.uint8)
    masks[1,0] = 2
    for row, missing in zip(masks[2:5], [.99, .75, .15]):
        row[:] = rng.choice([1,2,4,8,5,10], size=500)
        row[rng.random(500)<missing] = 15
    masks[5] = np.resize([1,2],500)
    masks[6] = 8
    masks[7] = np.resize([1,2,4,8],500)
    masks[8] = np.resize([5,10],500)
    return masks


def frozen_case(spec, masks, selected, model=None):
    label, frequencies, rates, times = spec
    pi = list(map(mp.mpf, frequencies))
    pi = [p/sum(pi) for p in pi]
    matrices = reference_matrices(pi, rates, times)
    rows = []
    # Direct sum over all four root states, including disallowed zero-length outcomes.
    for row in masks:
        allowed = [[b for b in range(4) if not m or m & (1 << b)] for m in row]
        factors = [[sum(matrices[j % len(times)][a,b] for b in bases) for a in range(4)]
                   for j, bases in enumerate(allowed)]
        weights = [pi[a]*mp.fprod(f[a] for f in factors) for a in range(4)]
        total = sum(weights)
        if total == 0:
            rows.append(dict(status='impossible', log_likelihood='-inf', root=None, edges=None))
            continue
        def decimal(value):
            return mp.nstr(value, 110)
        edges = {}
        for node in selected:
            j = node - 1
            matrix = matrices[j % len(times)]
            # Exclude this edge directly; division would discard support on identity edges.
            outside = [pi[a]*mp.fprod(f[a] for k,f in enumerate(factors) if k != j) for a in range(4)]
            joint = [[outside[a]*matrix[a,b]/total if b in allowed[j] else 0 for b in range(4)] for a in range(4)]
            edges[str(node)] = dict(joint=[decimal(v) for r in joint for v in r],
                                    leaf=[decimal(sum(r[b] for r in joint)) for b in range(4)],
                                    different=decimal(sum(joint[a][b] for a in range(4) for b in range(4) if a!=b)))
        rows.append(dict(status='finite', log_likelihood=decimal(mp.log(total)),
                         root=[decimal(w/total) for w in weights], edges=edges))
    return dict(case=label, model=model or ('GTR' if rates else 'HKY85'), kappa=1.,
                frequencies=frequencies, rates=rates, branch_lengths_repeated=times,
                tips=masks.shape[1], selected_edges=selected,
                tip_masks_hex=[row.tobytes().hex() for row in masks], rows=rows)


def fixture(masks):
    cases = [frozen_case(spec, masks, [1,13,67,394]) for spec in LARGE_CASES]
    pi = [.5, 1e-200, .25, .25]
    small = np.array([[1,2],[1,1],[0,15]],dtype=np.uint8)
    cases.append(frozen_case(('positive transition below binary64', pi, None, [0.,1e-200]), small, [1,2]))
    cases.append(frozen_case(('identity conflicting hard calls', pi, None, [0.,0.]), small, [1,2]))
    cases.append(frozen_case(('representable subnormal JC69 endpoint', [.25]*4, None, [1e-310,0.]),
                             small, [1,2], model='JC69'))
    return dict(version=1, algorithm='Direct four-root sum and arbitrary-exponent products, F81 closed form and generic GTR matrix exponential',
                generator='qualification/phylo_native_extremes.py --generate-fixture', mpmath=mp.__version__,
                precision_decimal_digits=mp.mp.dps, seed=SEED, nucleotide_order='ACGT',
                joint_order='parent-major ACGT x child ACGT', cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--backend', choices=['native-cpu','native-cuda'], default='native-cpu')
    parser.add_argument('--generate-fixture', action='store_true',
                        help='Write independent high-precision reference data; no native library is required')
    args = parser.parse_args()
    mp.mp.dps = 110
    masks = large_masks()
    if args.generate_fixture:
        args.output.write_bytes(gzip.compress(json.dumps(fixture(masks), separators=(',', ':')).encode(), mtime=0))
        return
    cases = [run(*spec, masks, args.backend) for spec in LARGE_CASES]
    report = dict(algorithm='Independent 110-decimal-digit star likelihood. F81 closed form (HKY kappa=1); GTR general mpmath exponential; direct four-state summation and arbitrary-exponent leaf products.',
                  backend=args.backend, seed=SEED, tips=500, patterns=9, selected_edges=[1,13,67,394],
                  precision=mp.mp.dps, selected_backend_sha256=hashlib.sha256(library_path(args.backend.split('-')[1]).read_bytes()).hexdigest(),
                  cpu_transition_provider_sha256=hashlib.sha256(library_path('cpu').read_bytes()).hexdigest(),
                  log_transition_below_double_minimum=underflow_control(args.backend),
                  smallest_exchangeability_generator=generator_control(args.backend),
                  python_sources_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (ROOT/'est_sfs_accel/phylo_likelihood.py', ROOT/'est_sfs_accel/phylo_native.py')},
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  absolute_tolerance={'log_likelihood':1e-8,'probabilities':2e-11}, cases=cases)
    args.output.write_text(json.dumps(report, indent=2,allow_nan=False)+'\n')
    if any(e > (1e-8 if key=='log_likelihood' else 2e-11) for c in cases for key,e in c['max_absolute_errors'].items()):
        raise SystemExit('out-of-tolerance numerical difference')


if __name__ == '__main__':
    main()
