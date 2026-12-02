"""Native parser, deterministic result and optional transport failure regressions."""
import json
import os
from pathlib import Path
import subprocess

import pytest


@pytest.fixture(scope="module")
def engine():
    from est_sfs_accel import population
    default = Path(population.__file__).parent / "bin" / "est-sfs-accel"
    exe = Path(os.environ.get("ESTSFS_TEST_ENGINE") or os.environ.get("FASTESTSFS_ENGINE") or default).resolve()
    if not exe.is_file():
        pytest.skip("build native engine first or set ESTSFS_TEST_ENGINE")
    return exe


def run(engine, tmp, rows, outgroups=1, **env):
    files = [tmp / x for x in ("cfg", "input", "seed", "sfs", "sites")]
    files[0].write_text(f"n_outgroup {outgroups}\nmodel 0\nnrandom 0\n")
    files[1].write_text(rows)
    files[2].write_text("12345\n")
    settings = {**os.environ, "OMP_NUM_THREADS": "1", "ESTSFS_CUDA_LIBRARY": "",
                "ESTSFS_MULTIALLELIC": "reject", "ESTSFS_METRICS": str(tmp / "metrics"), **env}
    return subprocess.run([engine, *files], env=settings, capture_output=True, timeout=20)


@pytest.mark.parametrize("row", ["", "0,0,0,0 0,0,0,0", "5,0,0,0 0,1,1,0", "5,0,0,0",
                                 "-1,6,0,0 0,1,0,0", "2,1,2,0 0,1,0,0", "3,1,0,0 0,1,0,0\n5,0,0,0 1,0,0,0",
                                 "10000,0,0,0 0,1,0,0", "3,1,0 0,1,0,0"])
def test_invalid_count_fails_cleanly(engine, tmp_path, row):
    r = run(engine, tmp_path, row)
    assert r.returncode != 0
    assert b"est-sfs-accel:" in r.stderr
    assert not (tmp_path / "sites").exists()


def test_first_seen_codes_with_missing_outgroups(engine, tmp_path):
    # Include valid unused outgroups; this is how the original supplies TEST-DATA.
    row1 = "4,0,0,0 0,0,0,0 1,0,0,0"
    row2 = "0,0,1,3 1,0,0,0 0,0,0,0"
    r = run(engine, tmp_path, "\n".join([row1, row2, row1, row2]))
    assert r.returncode == 0, r.stderr
    rows = [line.split() for line in (tmp_path / "sites").read_text().splitlines()
            if not line.startswith("0 ")]
    assert [r[1] for r in rows] == ["0", "1", "0", "1"]
    assert rows[0][2:] == rows[2][2:]
    stats = json.loads((tmp_path / "metrics").read_text())
    assert (stats["sites"], stats["unique_patterns"], stats["spool_bytes"]) == (4, 2, 16)
    assert stats["branch_converged"] + stats["branch_capped"] + stats["branch_other_stop"] >= 2


def test_multiallelic_legacy_opt_in(engine, tmp_path):
    r = run(engine, tmp_path, "2,1,1,0 1,0,0,0\n4,0,0,0 0,1,0,0",
            ESTSFS_MULTIALLELIC="legacy")
    assert r.returncode == 0, r.stderr
    assert len((tmp_path / "sfs").read_text().split(",")) == 5


def test_gpu_fails_if_explicitly_requested_and_unavailable(engine, tmp_path):
    r = run(engine, tmp_path, "3,1,0,0 0,1,0,0", ESTSFS_CUDA_LIBRARY=str(tmp_path / "missing.so"))
    assert r.returncode != 0 and b"CUDA" in r.stderr


def test_threaded_output_and_seed_identity(engine, tmp_path):
    # Two ingroup allele pairs x every typed/unknown trio fill all 500 signatures.
    states = ["1,0,0,0", "0,1,0,0", "0,0,1,0", "0,0,0,1", "0,0,0,0"]
    rows = "\n".join(f"{ingroup} {a} {b} {c}" for ingroup in ("2,0,3,0", "0,2,0,3")
                     for a in states for b in states for c in states)
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    for directory, threads in [(one, "1"), (two, "2")]:
        r = run(engine, directory, rows, outgroups=3, OMP_NUM_THREADS=threads)
        assert r.returncode == 0, r.stderr
    observed = json.loads((two / "metrics").read_text())
    assert observed["root_outgroup_signatures"] == 500
    if observed["requested_threads"] == 2:
        assert observed["actual_tree_threads"] == 2
    for name in ["seed", "sfs", "sites"]:
        assert (one / name).read_bytes() == (two / name).read_bytes()


def test_invalid_internal_results_rejected_before_site_emission(tmp_path):
    import shlex
    import shutil
    cxx = shlex.split(os.environ.get("CXX", "c++"))
    if not shutil.which(cxx[0]):
        pytest.skip("C++ compiler required for fault-injection probe")
    root = Path(__file__).resolve().parents[1]
    probe = tmp_path / "probe"
    subprocess.run([*cxx, "-std=c++17", "-O2", "-I", root / "native",
                    root / "tests/native_output_probe.cpp", root / "native/engine.cpp",
                    "-ldl", "-o", probe], check=True)
    counts = tmp_path / "counts"
    counts.write_text("2,0,0,0 1,0,0,0\n")
    settings = {**os.environ, "ESTSFS_CUDA_LIBRARY": ""}
    for fault in ("nonfinite-p", "negative-term", "nonfinite-term", "zero-total", "invalid-code"):
        r = subprocess.run([probe, counts, fault], env=settings, capture_output=True)
        assert r.returncode > 0 and not r.stdout
        assert b"configuration" in r.stderr or b"site-index" in r.stderr
    # These two configurations have identical structural profiles, but the
    # probe injects different signed zero bits for one valid tree column.
    counts.write_text("2,2,0,0 1,0,0,0 1,0,0,0\n3,1,0,0 1,0,0,0 1,0,0,0\n")
    r = subprocess.run([probe, counts, "signed-zero"], env=settings, capture_output=True, check=True)
    assert [row.split()[4] for row in r.stdout.splitlines()] == [b"0.000000", b"-0.000000"]


def test_row_cache_preserves_numeric_identity_and_spool_order(engine, tmp_path):
    # Include two alternate, legal encodings of the same configuration. One
    # exceeds the cache's per-row limit. A final partial block follows two full ones.
    common = "3,1,0,0 1,0,0,0"
    padded = "0003,01,0,0\t01,0,0,00\r"
    long_row = " " * 130 + common
    other = "0,0,4,0 0,0,0,0"
    period = (common, common, other, padded, long_row, other, common)
    size = 2 * 32768 + 11
    rows = "\n".join(period[i % len(period)] for i in range(size))
    r = run(engine, tmp_path, rows)
    assert r.returncode == 0, r.stderr
    metrics = json.loads((tmp_path / "metrics").read_text())
    assert metrics["sites"] == size and metrics["unique_patterns"] == 2
    assert 0 < metrics["cached_input_rows"] < size
    fields = {}
    count = 0
    with (tmp_path / "sites").open() as probabilities:
        for row in probabilities:
            if row.startswith("0 "):
                continue
            site, code, tail = row.split(" ", 2)
            expected = int(period[count % len(period)] == other)
            count += 1
            assert int(site) == count and int(code) == expected
            assert tail == fields.setdefault(code, tail)
    assert count == size


@pytest.mark.parametrize("invalid, message", [
    ("3,1,0,0 1,0,0,0 0,0,1,1", "one-hot"),
    ("3,2,0,0 1,0,0,0 0,0,1,0", "AN changed")])
def test_cache_validates_new_row_after_spool_flush(engine, tmp_path, invalid, message):
    # The valid row's second outgroup is unused by the one-outgroup fit but must
    # still be validated if its spelling changes after a run of cache hits.
    row = "3,1,0,0 1,0,0,0 0,0,1,0\n"
    r = run(engine, tmp_path, row * 32769 + invalid)
    assert r.returncode != 0
    assert b"line 32770" in r.stderr and message.encode() in r.stderr
    assert not (tmp_path / "sites").exists()
