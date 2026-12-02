#!/usr/bin/env python3
"""Compare indexed FASTA inference with the immutable FastESTSFS 0.3.0 release."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

from Bio import Phylo
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pysam

from phylo_fixtures import prepare


ROOT = Path(__file__).resolve().parent.parent
BASELINE_SHA256 = "de16c3ac9e47bb838b68c79aa08b6d4b74a23e7e1bf43d30b72b0db963f43f0d"
BASES = ("p_a", "p_c", "p_g", "p_t")


def sha256(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


@dataclass
class Batch:
    columns: np.ndarray
    positions: np.ndarray
    observations: np.ndarray
    likelihood: np.ndarray
    status: np.ndarray
    posterior: np.ndarray

    def __len__(self):
        return len(self.columns)

    def __getitem__(self, key):
        return Batch(*(getattr(self, field)[key] for field in self.__dataclass_fields__))


def binary_array(column):
    width = column.type.byte_width
    return np.frombuffer(column.buffers()[1], dtype=np.dtype(f"V{width}"),
                         count=len(column), offset=column.offset * width)


def minimal_metadata(path):
    return json.loads(pq.read_schema(path).metadata[b"fastestsfs"])


def minimal_batches(path, nodes):
    """Decode one row batch of the published format to logical sites × nodes × A,C,G,T."""
    file = pq.ParquetFile(path)
    labels = minimal_metadata(path)["node_ids"]
    if set(labels) != set(nodes) or len(labels) != len(nodes):
        raise ValueError(f"Incorrect node set in {path}")
    order = [labels.index(node) for node in nodes]
    reorder = labels != list(nodes)
    fields = ["column", "pos", "observed", "log_likelihood", "status", "posterior"]
    size = max(1, min(8192, 131072 // len(nodes)))
    for block in file.iter_batches(columns=fields, batch_size=size, use_threads=False):
        columns, positions, observed, likelihood, status, posterior = block.columns
        values = posterior.flatten().to_numpy(zero_copy_only=False)
        if values.dtype != np.float64 or len(values) != block.num_rows * len(nodes) * 4:
            raise ValueError("Invalid FP64 posterior array")
        values = values.reshape(block.num_rows, len(nodes), 4)
        yield Batch(columns.to_numpy(), positions.to_numpy(zero_copy_only=False),
                    binary_array(observed), likelihood.to_numpy(zero_copy_only=False),
                    status.to_numpy(zero_copy_only=False), values[:, order, :] if reorder else values)


def original_batches(path, nodes):
    """Expand each original pattern-compressed output part in logical site order."""
    for part in sorted((path / "parts").iterdir()):
        commit = json.loads((part / "commit.json").read_text())
        patterns = commit["patterns"]
        file = pq.ParquetFile(part / "nodes.parquet")
        table = file.read(columns=["pattern_id", "node_id", *BASES], use_threads=False)
        encoded = pc.run_end_encode(table["node_id"].combine_chunks())
        labels = encoded.values.to_pylist()
        ends = np.arange(1, len(nodes) + 1, dtype=np.int64) * patterns
        if set(labels) != set(nodes) or not np.array_equal(encoded.run_ends.to_numpy(), ends):
            raise ValueError(f"Invalid 0.3.0 node ordering in {part}")
        order = np.array([labels.index(node) for node in nodes])
        ids = table["pattern_id"].to_numpy().reshape(len(nodes), patterns)
        if not np.all(ids == np.arange(patterns)):
            raise ValueError(f"Incorrect 0.3.0 pattern map in {part}")
        values = np.column_stack([table[name].to_numpy() for name in BASES])
        if values.dtype != np.float64:
            raise ValueError("0.3.0 output is not float64")
        values = values.reshape(len(nodes), patterns, 4)
        fields = ["column", "pos", "observed", "log_likelihood", "status", "pattern_id"]
        for block in pq.ParquetFile(part / "sites.parquet").iter_batches(
                columns=fields, use_threads=False):
            columns, positions, observed, likelihood, status, lookup = block.columns
            state = status.to_numpy(zero_copy_only=False)
            log_likelihood = np.where(state == "impossible", -np.inf,
                                      likelihood.to_numpy(zero_copy_only=False))
            posterior = values[order[None, :], lookup.to_numpy()[:, None], :]
            yield Batch(columns.to_numpy(), positions.to_numpy(zero_copy_only=False),
                        binary_array(observed), log_likelihood, state, posterior)


def pairs(left, right):
    left, right = iter(left), iter(right)
    a, b = next(left, None), next(right, None)
    while a is not None and b is not None:
        size = min(len(a), len(b))
        yield a[:size], b[:size]
        a = a[size:] if size < len(a) else next(left, None)
        b = b[size:] if size < len(b) else next(right, None)
    if a is not None or b is not None:
        raise ValueError("Alignment outputs differ in length")


def probability_error(left, right):
    if not np.array_equal(np.isfinite(left), np.isfinite(right)):
        raise ValueError("Missing probability or likelihood status differs")
    valid = np.isfinite(left)
    if not np.all(valid):
        left, right = left[valid], right[valid]
    a, b = np.asarray(left, dtype="<f8"), np.asarray(right, dtype="<f8")
    error = np.max(np.abs(a-b), initial=0.)
    different_words = np.count_nonzero(a.view("<u8") != b.view("<u8"))
    return float(error), int(different_words)


def compare(left, right, posterior_tol=5e-12, likelihood_tol=1e-9):
    report = dict(checked_sites=0, checked_posterior_vectors=0, checked_float64_values=0,
                  impossible_sites=0, max_abs_posterior_error=0., max_abs_log_likelihood_error=0.,
                  differing_posterior_words=0, differing_log_likelihood_words=0,
                  max_abs_probability_sum_error=0.)
    digest = hashlib.sha256()
    left_digest = hashlib.sha256()
    for a, b in pairs(left, right):
        if (not np.array_equal(a.columns, b.columns) or
                not np.array_equal(a.positions, b.positions, equal_nan=True) or
                not np.array_equal(a.observations, b.observations) or
                not np.array_equal(a.status, b.status)):
            raise ValueError(f"Site identity/status differs near aligned column {a.columns[0]}")
        expected = np.arange(report["checked_sites"] + 1, report["checked_sites"] + len(a) + 1)
        if not np.array_equal(a.columns, expected):
            raise ValueError("Alignment output is unordered or contains absent columns")
        impossible = b.status == "impossible"
        if (not np.isneginf(b.likelihood[impossible]).all() or
                not np.isnan(b.posterior[impossible]).all() or
                not np.isfinite(b.likelihood[~impossible]).all()):
            raise ValueError("Impossible state lacks the documented sentinel")
        numeric = b.posterior[~impossible] if np.any(impossible) else b.posterior
        if not np.isfinite(numeric).all() or numeric.min(initial=0) < 0 or numeric.max(initial=0) > 1:
            raise ValueError("Invalid posterior probability")
        sum_error = np.max(np.abs(numeric.sum(axis=2)-1), initial=0.)
        if sum_error > 2e-12:
            raise ValueError(f"Posterior normalization failed: {sum_error}")
        error, diff = probability_error(a.posterior, b.posterior)
        lik_error, lik_diff = probability_error(a.likelihood, b.likelihood)
        if error > posterior_tol or lik_error > likelihood_tol:
            raise ValueError(f"Likelihood and posterior errors exceed tolerance: {lik_error}, {error}")
        report["checked_sites"] += len(a)
        report["checked_posterior_vectors"] += b.posterior.size // 4
        report["checked_float64_values"] += b.posterior.size
        report["impossible_sites"] += int(np.count_nonzero(impossible))
        report["max_abs_posterior_error"] = max(report["max_abs_posterior_error"], error)
        report["max_abs_log_likelihood_error"] = max(report["max_abs_log_likelihood_error"], lik_error)
        report["differing_posterior_words"] += diff
        report["differing_log_likelihood_words"] += lik_diff
        report["max_abs_probability_sum_error"] = max(report["max_abs_probability_sum_error"],
                                                      float(sum_error))
        digest.update(np.asarray(b.posterior, dtype="<f8", order="C"))
        left_digest.update(np.asarray(a.posterior, dtype="<f8", order="C"))
    if not report["checked_sites"]:
        raise ValueError("Empty output")
    return {**report, "baseline_posterior_sha256": left_digest.hexdigest(),
            "reconstructed_posterior_sha256": digest.hexdigest()}


def compare_minimal(baseline, candidate, *, posterior_tol=5e-12, likelihood_tol=1e-9):
    """Compare all published site outputs for two minimal runs, for example CPU and CUDA."""
    left, right = minimal_metadata(baseline), minimal_metadata(candidate)
    nodes = left["node_ids"]
    if left["tip_ids"] != right["tip_ids"]:
        raise ValueError("Tip ordering differs")
    return compare(minimal_batches(baseline, nodes), minimal_batches(candidate, nodes),
                   posterior_tol=posterior_tol, likelihood_tol=likelihood_tol)


def distinct_patterns(fasta, tips, sites):
    # This preflight is outside each measured process. It establishes exact global
    # pattern counts for the synthetic fixture independently of any inference batch.
    calls = np.empty((tips, sites), dtype=np.uint8)
    with pysam.FastxFile(str(fasta)) as records:
        for i, row in enumerate(records):
            calls[i] = np.frombuffer(row.sequence.encode(), dtype=np.uint8)
    if i + 1 != tips:
        raise ValueError("Unexpected number of FASTA rows")
    keys = np.ascontiguousarray(calls.T).view(np.dtype(f"V{tips}")).ravel()
    return len(np.unique(keys))


def version_info(python):
    script = """import importlib.metadata as m, json, platform
print(json.dumps(dict(python=platform.python_version(),
    dependencies={name:m.version(name) for name in ('pysam','numpy','biopython','pyarrow')})))
"""
    return json.loads(subprocess.check_output([python, "-c", script]))


def measured_run(python, source, native, flags, scratch, name):
    # Measure a child of a fresh standard-library-only process. On Linux a
    # fork of this benchmark could otherwise inherit its RSS high-water mark.
    env = dict(PYTHONPATH=str(source), FASTESTSFS_PHYLO_DIR=str(native), OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(scratch))
    argv = [str(python), "-m", "est_sfs_accel", "phylo", *map(str, flags)]
    log, metrics = scratch / (name + ".log"), scratch / (name + ".json")
    measure = [sys.executable, "-S", str(ROOT/"qualification/measure.py"),
               "--report", str(metrics), "--log", str(log), "--timeout", "3600", "--", *argv]
    subprocess.run(measure, env={**os.environ, **env}, check=True)
    stats = json.loads(metrics.read_text())
    if stats["exit_code"]:
        raise RuntimeError(f"Benchmark exited {stats['exit_code']}: {log.read_text()[-2000:]}")
    return {**stats, "command": argv, "measurement_command": measure, "environment": env}


def fixture_benchmark(args, base_root, scratch, tips, sites, repetitive, scopes, flip):
    fixture = prepare(scratch/"input", tips, sites, 128 if repetitive else 0, seed=args.seed)
    tree, fasta = fixture/"tree.nwk", fixture/"alignment.fa"
    pysam.faidx(str(fasta))
    n_patterns = distinct_patterns(fasta, tips, sites)
    phylo = Phylo.read(tree, "newick")
    all_nodes = [node.name for node in phylo.get_nonterminals()]
    focal = [phylo.root.name] + [node.name for node in phylo.get_path("T000")[:-1]]
    rows = []
    for view in scopes:
        nodes = all_nodes if view == "all" else focal
        native_out, base_out = scratch/"minimal.parquet", scratch/"release03"
        common = ["--tree", tree, "--alignment", fasta, "--reference-tip", "T000",
                  "--model", "JC69", "--backend", "native-cpu", "--threads", args.threads,
                  "--memory-mib", args.memory_mib, "--batch-size", args.batch_size]
        base_flags = [*common, "--output", base_out, "--format", "fasta", "--assembly", "SimRef",
                      "--layout", "patterns", "--io-mode", "inline",
                      "--nodes", "all" if view == "all" else ",".join(nodes)]
        native_flags = [*common, "--output", native_out]
        native_flags += ["--nodes", "all"] if view == "all" else ["--focal", "T000"]
        jobs = [("release03", args.baseline_python, base_root, base_flags),
                ("minimal", args.minimal_python, ROOT, native_flags)]
        if flip:
            jobs.reverse()
        results = {name: measured_run(py, source, args.native_dir, flags, scratch, name)
                   for name, py, source, flags in jobs}
        meta = minimal_metadata(native_out)
        baseline_meta = json.loads((base_out/"metadata.json").read_text())
        if meta["tip_ids"] != baseline_meta["tip_ids"]:
            raise ValueError("Benchmark tip ordering differs")
        t0 = time.monotonic()
        checked = compare(original_batches(base_out, nodes), minimal_batches(native_out, nodes))
        if checked["checked_sites"] != sites or checked["differing_posterior_words"] or checked["differing_log_likelihood_words"]:
            raise ValueError(f"Reconstruction is not bit exact or changes site count: {checked}")
        results["release03"]["output_bytes"] = sum(p.stat().st_size for p in base_out.rglob("*") if p.is_file())
        results["minimal"]["output_bytes"] = native_out.stat().st_size
        for item in results.values():
            item["sites_per_second"] = sites / item["wall_s"]
        rows.append(dict(tips=tips, sites=sites, pattern_cap=128 if repetitive else 0, view=view,
                         distinct_input_patterns=n_patterns, node_count=len(nodes),
                         alignment_sha256=sha256(fasta), tree_sha256=sha256(tree),
                         index_sha256=sha256(str(fasta)+".fai"), run_order=[job[0] for job in jobs],
                         released_actual_batch=baseline_meta["actual_batch_size"],
                         minimal_actual_batch=meta["batch_size"],
                         minimal_parquet_row_groups=pq.ParquetFile(native_out).num_row_groups,
                         verifier_wall_s=time.monotonic()-t0, results=results, **checked))
        print(f"{tips:>3} {sites:>8} {'repeat' if repetitive else 'diverse':7} {view:5} "
              f"{results['release03']['wall_s']:7.2f}s → {results['minimal']['wall_s']:7.2f}s "
              f"({checked['checked_posterior_vectors']:,} vectors)", flush=True)
        native_out.unlink()
        # The directory is owned by this fixture's TemporaryDirectory.
        shutil.rmtree(base_out)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-archive", required=True, type=Path)
    parser.add_argument("--native-dir", required=True, type=Path,
                        help="Directory with the unchanged compiled phylo_cpu.so used by both programs")
    parser.add_argument("--baseline-python", required=True, type=Path,
                        help="Python with FastESTSFS 0.3.0 dependencies")
    parser.add_argument("--minimal-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tips", nargs="+", type=int, default=[25, 50, 200, 500])
    parser.add_argument("--sites", nargs="+", type=int, default=[100000])
    parser.add_argument("--views", nargs="+", choices=("all", "focal"), default=["all", "focal"])
    parser.add_argument("--panels", nargs="+", choices=("repeat", "diverse"), default=["repeat", "diverse"])
    parser.add_argument("--seed", type=int, default=36591)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--memory-mib", type=int, default=512)
    args = parser.parse_args()
    if min(args.tips) < 2 or min(*args.sites, args.threads, args.batch_size, args.memory_mib) < 1:
        parser.error("At least two tips and positive sites, thread, batch and memory counts are required")
    if sha256(args.baseline_archive) != BASELINE_SHA256:
        parser.error("SHA-256 mismatch for the immutable FastESTSFS 0.3.0 ZIP")
    for name in ("native_dir", "baseline_python", "minimal_python", "work", "output"):
        setattr(args, name, getattr(args, name).absolute())
    args.work.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error("Choose a new output report path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cpuinfo = Path("/proc/cpuinfo").read_text()
    model = next(line.split(":", 1)[1].strip()
                 for line in cpuinfo.splitlines() if line.startswith("model name"))
    report = dict(platform=platform.platform(), cpu_model=model, affinity=sorted(os.sched_getaffinity(0)),
                  command=[sys.executable, *sys.argv], script_sha256=sha256(__file__),
                  baseline_sha256=BASELINE_SHA256,
                  cpu_binary_sha256=sha256(args.native_dir/"phylo_cpu.so"),
                  minimal_code_sha256={p.relative_to(ROOT).as_posix(): sha256(p)
                                       for p in sorted((ROOT/"est_sfs_accel").glob("*.py"))},
                  fixture_generator_sha256=sha256(ROOT/"qualification/phylo_fixtures.py"),
                  baseline_environment=version_info(args.baseline_python),
                  minimal_environment=version_info(args.minimal_python), seed=args.seed,
                  parameters=dict(model="JC69", shape="balanced", missing_probability=.05,
                                  threads=args.threads, memory_mib=args.memory_mib, batch_size=args.batch_size),
                  method="Alternated sequential CLI runs. Wall/RSS include startup, inference and output; exclude input preparation, FASTA indexing, global pattern counting and readback. OS page cache uncontrolled. Both use the same native CPU library. Peak RSS uses Linux wait4 (KiB).", runs=[])
    with TemporaryDirectory(dir=args.work, prefix="baseline-") as tmp:
        with ZipFile(args.baseline_archive) as archive:
            archive.extractall(tmp)
        base_root = Path(tmp)/"FastESTSFS-0.3.0"
        if any(sha256(base_root/"native"/name) != sha256(ROOT/"native"/name)
               for name in ("phylo_cpu.cc", "phylo_cuda.cu", "phylo_kernel.h")):
            raise ValueError("Native traversal source differs")
        i = 0
        for tips in args.tips:
            for sites in args.sites:
                for panel in args.panels:
                    with TemporaryDirectory(dir=args.work, prefix=f"{tips}-{sites}-{panel}-") as fixture:
                        rows = fixture_benchmark(args, base_root, Path(fixture), tips, sites,
                                                 panel == "repeat", args.views, i % 2)
                    report["runs"].extend(rows)
                    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
                    i += 1


if __name__ == "__main__":
    main()
