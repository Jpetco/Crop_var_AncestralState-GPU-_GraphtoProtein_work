"""Prepared-input CLI boundary and released native output regressions."""
import argparse
from itertools import product
import json
import os
from pathlib import Path
import subprocess

import pytest

from est_sfs_accel import population


@pytest.fixture
def engine(monkeypatch):
    shipped = Path(population.__file__).parent / "bin" / "est-sfs-accel"
    exe = Path(os.environ.get("FASTESTSFS_ENGINE") or shipped).resolve()
    if not exe.is_file():
        pytest.skip("install package or set FASTESTSFS_ENGINE")
    monkeypatch.setenv("FASTESTSFS_ENGINE", str(exe))
    return exe


def invoke(counts, out, groups, model, restarts):
    argv = ["infer", "--counts", str(counts), "--out-dir", str(out), "--n-outgroups", str(groups),
            "--model", model, "--nrandom", str(restarts)]
    parser = argparse.ArgumentParser()
    population.add_parser(parser.add_subparsers())
    population.run(parser.parse_args(argv))
    return argv


@pytest.mark.parametrize("model,groups", tuple(product(population.MODELS, (1, 2, 3))))
def test_native_file_parity(engine, tmp_path, model, groups, monkeypatch):
    states = ("1,0,0,0", "0,1,0,0", "0,0,1,0", "0,0,0,1", "0,0,0,0")
    ingroup = ("4,0,0,0", "3,1,0,0", "0,1,3,0")
    rows = [" ".join((a, *g)) for a, g in product(ingroup, product(states, repeat=groups))]
    rows = [rows[-1], *rows, rows[-1]]  # missing comes before a typed configuration
    counts = tmp_path / "counts"
    counts.write_text("\n".join(rows) + "\n")
    baseline, mini = tmp_path / "baseline", tmp_path / "mini"
    monkeypatch.setenv("ESTSFS_CUDA_LIBRARY", str(tmp_path / "must-not-load"))
    argv = invoke(counts, mini, groups, model, restarts=2)
    reference_mini = os.environ.get("FASTESTSFS_MINI_BASELINE")
    old_cli = reference_mini or os.environ.get("FASTESTSFS_BASELINE")
    if old_cli:
        argv[argv.index(str(mini))] = str(baseline)
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "FASTESTSFS_ENGINE"}}
        gpu_options = [] if reference_mini else ["--gpu", "off"]
        subprocess.run([old_cli, *argv, *gpu_options], check=True, env=env)
    else:
        baseline.mkdir()
        config, seed = baseline / "config.txt", baseline / "seed.txt"
        config.write_text(f"n_outgroup {groups}\nmodel {population.MODELS[model]}\nnrandom 2\n")
        seed.write_text("12345\n")
        env = dict(os.environ, GSL_RNG_TYPE="mt19937", OMP_NUM_THREADS="1", ESTSFS_CUDA_LIBRARY="")
        subprocess.run([engine, config, counts, seed, baseline / "sfs.txt",
                        baseline / "probabilities.txt"], env=env, check=True, capture_output=True)
    for name in ("sfs.txt", "seed.txt"):
        assert (mini / name).read_bytes() == (baseline / name).read_bytes()
    # The first header embeds argv[0], which differs between installations.
    mini_post, reference_post = ((root / "probabilities.txt").read_bytes().split(b"\n", 1)[1]
                                 for root in (mini, baseline))
    assert mini_post == reference_post
    report = json.loads((mini / "fit.json").read_text())
    if reference_mini:
        expected = json.loads((baseline / "fit.json").read_text())
        for fit in (report, expected):
            del fit["engine_seconds"]
        assert report == expected
    assert (report["sites"], report["n_called"], report["gsl_rng"]) == (len(rows), 4, "mt19937")
    assert len(report["restart_ml"]) == 2


@pytest.mark.parametrize("row,match", [("3,2,0,0 1,0,0,0", "AN changed"),
                                        ("2,1,1,0 1,0,0,0", "two observed"),
                                        ("3,1,0,0 1,1,0,0", "one-hot")])
def test_invalid_counts_roll_back(engine, tmp_path, row, match):
    counts, out = tmp_path / "counts", tmp_path / "result"
    counts.write_text("3,1,0,0 0,0,0,0\n" + row + "\n")
    with pytest.raises(ValueError, match=match):
        invoke(counts, out, 1, "JC", restarts=0)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["counts"]


def test_atomic_publication_rejects_existing_empty_target(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "results").write_text("ready")
    dst.mkdir()
    with pytest.raises(FileExistsError):
        population._publish(src, dst)
    assert not list(dst.iterdir())
    assert (src / "results").read_text() == "ready"
