"""Replay the 110-decimal native CPU/CUDA fixture using only the installed native engine and NumPy."""
import argparse
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from est_sfs_accel.phylo_likelihood import LikelihoodEngine
from est_sfs_accel.phylo_native import library_path

FIXTURE = ROOT / 'tests/data/phylo-native-extremes-110d.json.gz'
PROB_RTOL = 3e-9
PROB_ATOL = 8 * np.nextafter(0., 1.)
LL_ATOL = 2e-9


def replay_case(case, backend):
    tips = case['tips']
    nodes = case['selected_edges']
    lengths = [0., *np.resize(case['branch_lengths_repeated'], tips)]
    try:
        engine = LikelihoodEngine([list(range(1, tips + 1)), *([()] * tips)], lengths,
                                  0, range(1, tips + 1), model=case['model'],
                                  frequencies=case['frequencies'], kappa=case['kappa'],
                                  rates=case['rates'], backend=backend, threads=2)
    except ValueError as err:
        if (case['case'] == 'positive transition below binary64' and
                np.finfo(np.longdouble).minexp == np.finfo(float).minexp and 'logarithmic range' in str(err)):
            return dict(case=case['case'], status='explicit range error on binary64 long double host')
        raise
    masks = np.array([list(bytes.fromhex(r)) for r in case['tip_masks_hex']], dtype=np.uint8)
    result = engine.evaluate(masks, nodes=[0, *nodes], edges=nodes, joint_edges=nodes)
    counts = {'finite': 0, 'impossible': 0, 'probability_cells': 0, 'positive_subnormal_cells': 0}
    errors = {'log_likelihood': 0., 'probability': 0.}

    def probabilities(actual, digits):
        # Compare against binary64 rounding of the individually archived decimal reference.
        expected = np.array([float(Decimal(s)) for s in digits])
        actual = np.ravel(actual)
        np.testing.assert_allclose(actual, expected, rtol=PROB_RTOL, atol=PROB_ATOL)
        np.testing.assert_array_equal(actual[expected == 0.], expected[expected == 0.])
        assert np.all(actual[expected > 0.] > 0.)
        counts['probability_cells'] += len(expected)
        counts['positive_subnormal_cells'] += int(np.count_nonzero((expected > 0) & (expected < np.finfo(float).tiny)))
        errors['probability'] = max(errors['probability'], float(np.max(abs(actual-expected))))

    for i, row in enumerate(case['rows']):
        counts[row['status']] += 1
        if row['status'] == 'impossible':
            assert np.isneginf(result.log_likelihood[i])
            for table in (result.marginals, result.edge_change, result.edge_joint):
                assert all(np.isnan(v[i]).all() for v in table.values())
            continue
        ll = abs(result.log_likelihood[i]-float(Decimal(row['log_likelihood'])))
        assert np.isfinite(ll) and ll <= LL_ATOL, (case['case'], i, ll)
        errors['log_likelihood'] = max(errors['log_likelihood'], float(ll))
        probabilities(result.marginals[0][i], row['root'])
        for node in nodes:
            edge = row['edges'][str(node)]
            probabilities(result.marginals[node][i], edge['leaf'])
            probabilities(result.edge_joint[node][i], edge['joint'])
            probabilities(result.edge_change[node][i], [edge['different']])
    return dict(case=case['case'], status='passed', tips=tips, **counts, max_absolute_errors=errors)


def replay(backend):
    data = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    assert data['version'] == 1 and data['precision_decimal_digits'] == 110
    inputs = [FIXTURE, ROOT/'est_sfs_accel/phylo_likelihood.py', ROOT/'est_sfs_accel/phylo_native.py',
              ROOT/'qualification/phylo_native_extremes.py', Path(__file__), library_path('cpu')]
    if backend == 'native-cuda':
        inputs.append(library_path('cuda'))
    return dict(backend=backend, precision_decimal_digits=data['precision_decimal_digits'],
                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                tolerances=dict(log_likelihood_absolute=LL_ATOL, probability_relative=PROB_RTOL,
                                probability_absolute_in_minimum_subnormal_units=8),
                cases=[replay_case(case, backend) for case in data['cases']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--backend', choices=['native-cpu','native-cuda'], required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args.backend), indent=2)+'\n')
