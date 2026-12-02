#!/usr/bin/env python3
"""Replay the immutable 0.4.0 tests and independent CPU reference calculations."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
import pysam

ROOT = Path(__file__).resolve().parents[1]
FROZEN = "5453f4d05fd9109dfbe4961f751c00cd499be63e0332e0a53defc31639c95d4f"
PATTERNS = (
    "AAAA",
    "ACTA",
    "ACGT",
    "AATT",
    "NN??",
    "--??",
    "RACT",
    "YRSW",
    "KMBD",
    "HVnn",
    "rY?-",
    "ACGT",
    "AAAA",
    "AAGT",
    "????",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(argv, *, cwd, env):
    args = list(map(str, argv))
    start = time.perf_counter()
    result = subprocess.run(
        args,
        check=False,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=1800,
    )
    if result.returncode:
        raise RuntimeError(f"{args} exited {result.returncode}\n{result.stdout}")
    return {"argv": args, "elapsed_seconds": time.perf_counter() - start}


def compare_columns(work, frozen, env):
    """Compare every field, including NaN bits and selected-node order."""
    alignment = work / "corners.fa"
    alignment.write_text(
        "".join(
            f">{tip}\n{''.join(bases)}\n" for tip, bases in zip("ABCD", zip(*PATTERNS), strict=True)
        )
    )
    pysam.faidx(str(alignment))
    ages = work / "ages.tsv"
    ages.write_text("node\tage\tunit\nAB\t2\tMa\nCD\t4\tMa\nRoot\t11\tMa\n")
    summary = []
    for topology, ab in (("positive", ".031"), ("zero_siblings", "0")):
        tree = work / f"{topology}.nwk"
        tree.write_text(f"((A:{ab},B:{ab})AB:.22,(C:.16,D:.09)CD:.19)Root;\n")
        for model, params in (
            ("JC69", []),
            ("HKY85", ["--kappa", "2.7"]),
            ("GTR", ["--rates", "1.1,2.3,0.7,0.9,3,1"]),
        ):
            common = [
                "phylo",
                "--tree",
                tree,
                "--alignment",
                alignment,
                "--ages",
                ages,
                "--batch-size",
                "4",
                "--reference-tip",
                "A",
                "--model",
                model,
                *params,
            ]
            if model != "JC69":
                common.extend(("--frequencies", ".1,.2,.3,.4"))
            modes = {}
            for mode, selection in (("all", ["--nodes", "all"]), ("focal", ["--focal", "B"])):
                data, metadata, commands = [], [], []
                for directory in (frozen, ROOT):
                    path = work / f"{topology}-{model}-{mode}-{len(data)}.parquet"
                    commands.append(
                        command(
                            [
                                sys.executable,
                                "-m",
                                "est_sfs_accel",
                                *common,
                                *selection,
                                "--output",
                                path,
                            ],
                            cwd=work,
                            env=dict(env, PYTHONPATH=str(directory)),
                        )
                    )
                    table = pq.read_table(path)
                    data.append(table)
                    info = json.loads(table.schema.metadata[b"fastestsfs"])
                    expected_version = "0.4.0" if directory == frozen else "0.4.1"
                    assert info.pop("version") == expected_version
                    metadata.append(info)
                assert data[0].schema.equals(data[1].schema) and metadata[0] == metadata[1]
                for name in data[0].column_names:
                    if name == "posterior":
                        a, b = [t[name].combine_chunks().values.to_numpy() for t in data]
                    elif name == "log_likelihood":
                        a, b = [t[name].to_numpy() for t in data]
                    else:
                        assert data[0][name].equals(data[1][name])
                        continue
                    assert a.dtype == b.dtype == np.dtype("float64")
                    np.testing.assert_array_equal(a.view("u8"), b.view("u8"))
                table = data[1]
                assert table["observed"].to_pylist() == [p.encode() for p in PATTERNS]
                status = table["status"].to_pylist()
                assert status.count("prior_only") == 3
                assert (status.count("impossible") > 0) == (topology == "zero_siblings")
                values = (
                    table["posterior"].combine_chunks().values.to_numpy().reshape(len(table), -1, 4)
                )
                impossible = np.array(status) == "impossible"
                assert np.isnan(values[impossible]).all()
                assert np.isneginf(table["log_likelihood"].to_numpy()[impossible]).all()
                np.testing.assert_allclose(values[~impossible].sum(axis=2), 1, rtol=0, atol=8e-16)
                modes[mode] = metadata[1]["node_ids"], values
                summary.append(
                    {
                        "tree": topology,
                        "model": model,
                        "selection": mode,
                        "sites": len(table),
                        "status": dict(Counter(status)),
                        "commands_frozen_then_candidate": commands,
                        "bitwise_equal_probability_cells": values.size,
                        "bitwise_equal_log_likelihoods": len(table),
                        "tree_sha256": sha(tree),
                    }
                )
            full_ids, full = modes["all"]
            focal_ids, focal = modes["focal"]
            select = [full_ids.index(label) for label in focal_ids]
            np.testing.assert_array_equal(focal.view("u8"), full[:, select].view("u8"))
    return {
        "patterns": PATTERNS,
        "alignment_sha256": sha(alignment),
        "ages_sha256": sha(ages),
        "permitted_metadata_difference": "release version only",
        "cases": summary,
    }


def validate(args, work):
    if sha(args.reference_zip) != FROZEN:
        raise ValueError("Unexpected 0.4.0 source archive digest")
    with ZipFile(args.reference_zip) as archive:
        archive.extractall(work)
    frozen = work / "FastESTSFS-Mini-0.4.0"
    original = sorted(p.relative_to(frozen) for p in (frozen / "tests").rglob("*") if p.is_file())
    suite = work / "frozen-suite-candidate-code"
    shutil.copytree(frozen / "tests", suite / "tests")
    for name in ("native", "est_sfs_accel", "qualification", "examples"):
        (suite / name).symlink_to(ROOT / name, target_is_directory=True)
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        FASTESTSFS_PHYLO_DIR=str(args.native_dir),
        FASTESTSFS_ENGINE=str(args.engine),
        ESTSFS_TEST_ENGINE=str(args.engine),
        FASTESTSFS_BASELINE=str(args.baseline_03),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    report = {
        "release": "0.4.1",
        "reference_sha256": FROZEN,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "argv": sys.argv,
        "cpu": platform.machine(),
        "cwd": str(Path.cwd()),
        "source_root": str(ROOT),
        "packages": {
            p: version(p) for p in ("biopython", "numpy", "pysam", "pyarrow", "pytest", "scipy")
        },
        "tools_sha256": {
            str(p): sha(p)
            for p in (args.engine, args.native_dir / "phylo_cpu.so", args.iqtree, args.baseline_03)
        },
        "environment": {
            k: v
            for k, v in env.items()
            if k
            in {
                "FASTESTSFS_ENGINE",
                "PYTHONPATH",
                "FASTESTSFS_PHYLO_DIR",
                "FASTESTSFS_BASELINE",
                "ESTSFS_TEST_ENGINE",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "LD_LIBRARY_PATH",
                "PYTHONNOUSERSITE",
                "PYTHONDONTWRITEBYTECODE",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
            }
        },
        "runtime_sha256": {
            str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "est_sfs_accel").glob("*.py"))
        },
        "inherited_tests_sha256": {str(p): sha(suite / p) for p in original},
    }
    if hasattr(os, "sched_getaffinity"):
        report["affinity_logical_cpus"] = sorted(os.sched_getaffinity(0))
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        report["cpu"] = next(
            (
                line.partition(":")[2].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            report["cpu"],
        )
    so = args.native_dir / "phylo_cuda.so"
    if so.is_file():
        report["tools_sha256"][str(so)] = sha(so)
    report["build_reference"] = (
        "See results/build-and-tests.json for frozen binary hashes, compilers and flags."
    )
    xml_file = work / "suite.xml"
    files = [p for p in original if p.name.startswith("test_") and p.suffix == ".py"]
    run = command(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rs",
            "-p",
            "no:cacheprovider",
            *files,
            f"--junitxml={xml_file}",
        ],
        cwd=suite,
        env=env,
    )
    cases = ET.parse(xml_file).findall(".//testcase")
    skips = {
        f"{c.get('classname')}.{c.get('name')}": c.find("skipped").get("message")
        for c in cases
        if c.find("skipped") is not None
    }
    allowed_skips = {
        "test_frozen_high_precision_fixture[native-cuda]",
        "test_optional_gpu_agrees_with_cpu_for_all_two_tip_masks",
        "test_cuda_requires_a_real_device",
    }
    if len(cases) != 80 or any(k.split(".")[-1] not in allowed_skips for k in skips):
        raise ValueError(f"Unexpected inherited test collection or skips: {len(cases)}, {skips}")
    report["pytest"] = dict(
        **run,
        passed=len(cases) - len(skips),
        skipped=skips,
        failures=0,
        successful_tests=[c.get("name") for c in cases if c.find("skipped") is None],
    )
    added_files = sorted(
        p.relative_to(ROOT)
        for p in (ROOT / "tests").glob("test_*.py")
        if p.relative_to(ROOT) not in files
    )
    if added_files:
        supplemental = command(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-rs",
                "-p",
                "no:cacheprovider",
                *added_files,
                f"--junitxml={xml_file}",
            ],
            cwd=ROOT,
            env=env,
        )
        cases = ET.parse(xml_file).findall(".//testcase")
        if not cases or any(c.find("skipped") is not None for c in cases):
            raise ValueError("Expected extra input regressions to run")
        report["supplemental_pytest"] = dict(
            **supplemental,
            passed=len(cases),
            source_sha256={str(p): sha(ROOT / p) for p in added_files},
        )
    for name, script, argv in (
        ("frozen_extremes", "phylo_frozen_extremes.py", ["report", "--backend", "native-cpu"]),
        (
            "native_check",
            "phylo_native_check.py",
            ["--backend", "native-cpu", "--threads", "2", "--output", "report"],
        ),
        ("reroot", "phylo_reroot.py", ["report"]),
        (
            "iqtree_500",
            "phylo_iqtree_large.py",
            ["--iqtree", args.iqtree, "--tips", "500", "--report", "report"],
        ),
    ):
        path = work / f"{name}.json"
        cmd = [
            sys.executable,
            ROOT / "qualification" / script,
            *[path if a == "report" else a for a in argv],
        ]
        report[name] = {**command(cmd, cwd=ROOT, env=env), "result": json.loads(path.read_text())}
    report["matched_cpu_corners"] = compare_columns(work, frozen, env)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("reference-zip", "baseline-03", "engine", "native-dir", "iqtree", "output"):
        parser.add_argument("--" + option, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        results = validate(args, Path(tmp))
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
