"""Replay permanent high-precision controls on each available native backend."""
import pytest

from est_sfs_accel.phylo_likelihood import LikelihoodEngine
from qualification.phylo_frozen_extremes import replay


@pytest.mark.parametrize('backend', ['native-cpu', 'native-cuda'])
def test_frozen_high_precision_fixture(backend, cpu_library):
    if backend == 'native-cuda':
        # Probe only device initialization. Failures during replay are test failures.
        try:
            LikelihoodEngine([()], [0], 0, [0], backend=backend)
        except RuntimeError as err:
            pytest.skip(str(err))
    report = replay(backend)
    assert sum(c.get('impossible', 0) for c in report['cases']) == 1
    assert sum(c.get('positive_subnormal_cells', 0) for c in report['cases']) > 0
    assert len(report['cases']) == 6
