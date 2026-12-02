"""Use the installed native library or build it once for a source test run."""
from pathlib import Path
import subprocess
import sys

import pytest

from est_sfs_accel.phylo_native import library_path

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def native_dir(tmp_path_factory):
    if library_path("cpu").is_file():
        return library_path("cpu").parent.resolve()
    target = tmp_path_factory.mktemp("native-cpu")
    subprocess.run([sys.executable, str(ROOT/"native/build_phylo.py"),
                    "--output-dir", str(target), "--no-openmp"], check=True)
    return target


@pytest.fixture
def cpu_library(native_dir, monkeypatch):
    monkeypatch.setenv("FASTESTSFS_PHYLO_DIR", str(native_dir))
