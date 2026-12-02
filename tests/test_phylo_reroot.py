"""Compare marginal and joint posteriors independently on large species trees."""
import runpy
from pathlib import Path

import pytest

oracle = runpy.run_path(str(Path(__file__).resolve().parents[1] / "qualification/phylo_reroot.py"))
pytestmark = pytest.mark.usefixtures("cpu_library")


@pytest.mark.parametrize("tips", [50, 100, 200, 500])
def test_internal_marginals_against_rerooted_trees(tips):
    case = oracle["run_case"](tips)
    assert len(case["queried_internal_nodes"]) == 11
    assert oracle["accurate"](case), case
