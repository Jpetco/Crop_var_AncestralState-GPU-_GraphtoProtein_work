#!/usr/bin/env python3
"""Compare Mini to the immutable Mini 0.4.0 source release, on Linux."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
import pysam

from benchmark import distinct_patterns, measured_run, sha256, version_info
from phylo_fixtures import prepare


ROOT = Path(__file__).resolve().parents[1]
BASE = 'FastESTSFS-Mini-0.4.0'
ZIP_SHA256 = '5453f4d05fd9109dfbe4961f751c00cd499be63e0332e0a53defc31639c95d4f'
NATIVE = ('phylo_kernel.h', 'phylo_cpu.cc', 'phylo_cuda.cu')


def validate(left, right):
    a, b = (pq.ParquetFile(f, pre_buffer=False) for f in (left, right))
    if a.schema_arrow != b.schema_arrow or a.num_row_groups != b.num_row_groups:
        raise ValueError('Parquet schema or row group count changed')
    if any(a.metadata.row_group(i).num_rows != b.metadata.row_group(i).num_rows
           for i in range(a.num_row_groups)):
        raise ValueError('Row group boundaries changed')
    a_meta, b_meta = (dict(file.schema_arrow.metadata) for file in (a, b))
    am, bm = (json.loads(metadata.pop(b'fastestsfs')) for metadata in (a_meta, b_meta))
    versions = [m.pop('version') for m in (am, bm)]
    if a_meta != b_meta or am != bm:
        raise ValueError('Non-version schema metadata changed')
    if versions != ['0.4.0', '0.4.1']:
        raise ValueError(f'Unexpected versions: {versions}')
    nodes = len(am['node_ids'])
    status_counts = Counter()
    digest = hashlib.sha256()
    log_digest = hashlib.sha256()
    rows = null_pos = nan_values = 0
    worst_error = 0.0
    batch_size = max(1, min(8192, 65536 // nodes))
    def blocks(file):
        for index in range(file.num_row_groups):
            yield from file.iter_batches(batch_size=batch_size, row_groups=[index], use_threads=False)

    for x, y in zip(blocks(a), blocks(b), strict=True):
        if not all(x.column(k).equals(y.column(k)) for k in [0, 1, 2, 4]):
            raise ValueError(f'Site coordinates, observation bytes, null mask or status differ at {rows}')
        if not np.array_equal(y[0].to_numpy(), np.arange(rows + 1, rows + len(y) + 1)):
            raise ValueError('Sites missing or out of order')
        status = y[4].to_numpy(zero_copy_only=False)
        status_counts.update(status)
        for k, hashed in [(3, log_digest), (5, digest)]:
            arrays = [(chunk[k].flatten() if k == 5 else chunk[k]) for chunk in (x, y)]
            if x[k].null_count or y[k].null_count or any(v.null_count for v in arrays):
                raise ValueError('Unexpected null scientific value')
            values = [v.to_numpy() for v in arrays]
            if any(v.dtype != np.float64 for v in values):
                raise ValueError('Expected float64 science outputs')
            if not np.array_equal(values[0].view(np.uint64), values[1].view(np.uint64)):
                raise ValueError(f'Float64 words differ at {rows}, field {k}')
            hashed.update(values[1])
            impossible = status == 'impossible'
            if k == 3:
                if (not np.all(np.isneginf(values[1][impossible])) or
                        not np.all(np.isfinite(values[1][~impossible]))):
                    raise ValueError('Unexpected site likelihood')
            else:
                posterior = values[1].reshape(len(y), nodes, 4)
                if not np.all(np.isnan(posterior[impossible])):
                    raise ValueError('Impossible site has defined posterior')
                nan_values += int(impossible.sum()) * nodes * 4
                valid = posterior[~impossible] if impossible.any() else posterior
                if (not np.all(np.isfinite(valid)) or valid.min(initial=0) < 0 or
                        valid.max(initial=0) > 1):
                    raise ValueError('Invalid probabilities')
                worst_error = max(worst_error, float(np.abs(valid.sum(axis=2) - 1).max(initial=0)))
        rows += len(y)
        null_pos += y[1].null_count
    if rows == 0 or worst_error > 2e-12:
        raise ValueError('Empty or non-normalized ancestral output')
    return dict(sites=rows, nodes=nodes, checked_posterior_vectors=rows * nodes,
                posterior_sha256=digest.hexdigest(), likelihood_sha256=log_digest.hexdigest(),
                differing_posterior_words=0, differing_likelihood_words=0,
                status_counts=dict(status_counts), posterior_nan_words=nan_values,
                null_reference_positions=null_pos, max_normalization_error=worst_error,
                row_groups=a.num_row_groups, batch_size=am['batch_size'])


def source_hashes(root):
    sources = [root / 'setup.py', root / 'pyproject.toml', *(root / 'est_sfs_accel').glob('*.py')]
    sources += [p for p in (root / 'native').iterdir()
                if p.suffix in ('.cc', '.cpp', '.cu', '.h', '.py')]
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(sources)}


def make_fixture(directory, tips, sites, panel):
    if panel == 'edge':
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'tree.nwk').write_text('((T000:0,T001:0)N1:0.1,T002:0.2,T003:0.3)Root;\n')
        # T003 absent. Includes an impossible zero-branch mismatch and a reference gap.
        (directory / 'alignment.fa').write_text('>T000\nA-?RNACG\n>T001\nCNNRNACT\n>T002\nT??YNAGG\n')
    else:
        prepare(directory, tips, sites, 128 if panel == 'repeat' else 0, seed=36591)
    fasta = directory / 'alignment.fa'
    pysam.faidx(str(fasta))
    return dict(tips=tips, sites=sites, panel=panel, fasta_sha256=sha256(fasta),
                index_sha256=sha256(str(fasta) + '.fai'), tree_sha256=sha256(directory / 'tree.nwk'),
                raw_patterns=distinct_patterns(fasta, tips, sites) if panel != 'edge' else None)


def pair(args, roots, native, directory, outputs, tip_count, site_count, panel, view, flip):
    fixture = make_fixture(directory, tip_count, site_count, panel)
    flags = ['--tree', directory / 'tree.nwk', '--alignment', directory / 'alignment.fa',
             '--reference-tip', 'T000', '--model', 'JC69', '--backend', 'native-cpu',
             '--threads', 1, '--batch-size', 8192, '--memory-mib', 512]
    flags += ['--nodes', 'all'] if view == 'all' else ['--focal', 'T000']
    trials = []
    reference_hashes = {}
    check = None
    versions = tuple(roots)
    for i in range(args.repeats if panel != 'edge' else 1):
        order = versions[::-1] if (i + flip) % 2 else versions
        trial = {}
        for label in order:
            dest = outputs / (label + '.parquet')
            trial[label] = measured_run(sys.executable, roots[label], native,
                                        [*flags, '--output', dest], outputs, label)
            trial[label]['output_bytes'] = dest.stat().st_size
        if check is None:
            check = validate(*(outputs / (label + '.parquet') for label in versions))
            if check['sites'] != site_count:
                raise ValueError('Incomplete output')
            if panel == 'edge' and not (check['posterior_nan_words'] and check['null_reference_positions']
                                        and check['status_counts'].get('prior_only')):
                raise ValueError('Edge fixture did not exercise expected sentinels')
        for label in versions:
            dest = outputs / (label + '.parquet')
            digest = sha256(dest)
            if i and digest != reference_hashes[label]:
                raise ValueError(f'Output changed across repeated runs of {label}')
            reference_hashes[label] = digest
            trial[label]['output_sha256'] = digest
            dest.unlink()
        trials.append(dict(order=order, results=trial))
        print(f'{tip_count} {site_count} {panel} {view} pair {i+1} ' +
              ' / '.join(f"{trial[label]['wall_s']:.2f}s" for label in versions), flush=True)
    medians = {label: statistics.median(run['results'][label]['wall_s'] for run in trials)
               for label in versions}
    ratios = [r['results']['candidate']['wall_s'] / r['results']['frozen']['wall_s'] for r in trials]
    return dict(**fixture, view=view, validation=check, trials=trials, median_wall_s=medians,
                paired_ratio_median=statistics.median(ratios), paired_ratios=ratios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-archive', required=True, type=Path)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tips', nargs='+', type=int, default=[50, 200, 500])
    parser.add_argument('--sites', type=int, default=100000)
    parser.add_argument('--panels', nargs='+', choices=['repeat', 'diverse'], default=['repeat', 'diverse'])
    parser.add_argument('--views', nargs='+', choices=['all', 'focal'], default=['all', 'focal'])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--edge', action='store_true', help='Also compare null/NaN/ambiguity fixture')
    args = parser.parse_args()
    args.work, args.output = args.work.resolve(), args.output.resolve()
    if args.output.exists() or sha256(args.baseline_archive) != ZIP_SHA256 or args.repeats < 1:
        parser.error('Specify a new output path, the original 0.4.0 archive, and positive repeats')
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(n, args.sites, p, v) for n in args.tips for p in args.panels for v in args.views]
    if args.edge:
        jobs.insert(0, (4, 8, 'edge', 'all'))
    run_command = [sys.executable, *sys.argv]
    with TemporaryDirectory(dir=args.work) as temp, ZipFile(args.baseline_archive) as archive:
        scratch = Path(temp)
        archive.extractall(scratch)  # SHA-256 verified before opening.
        os.chdir(scratch)  # -m must resolve from each explicit PYTHONPATH, not the caller's cwd.
        roots = dict(frozen=scratch / BASE, candidate=ROOT)
        for name in NATIVE:
            if (roots['frozen'] / 'native' / name).read_bytes() != (ROOT / 'native' / name).read_bytes():
                raise ValueError(f'Native tree algorithm changed: {name}')
        native = scratch / 'native'
        native.mkdir()
        build = ['c++', '-std=c++17', '-O3', '-ffp-contract=off', '-fPIC', '-shared', '-fopenmp',
                 str(roots['frozen'] / 'native/phylo_cpu.cc'), '-o', str(native / 'phylo_cpu.so')]
        subprocess.run(build, check=True)
        cpuinfo = Path('/proc/cpuinfo').read_text().splitlines()
        report = dict(command=run_command, driver_sha256=sha256(__file__), baseline_sha256=ZIP_SHA256,
                      release_versions=['0.4.0', '0.4.1'], code={k: source_hashes(v) for k, v in roots.items()},
                      traversal_sha256={f: sha256(ROOT / 'native' / f) for f in NATIVE},
                      shared_cpu_binary_sha256=sha256(native / 'phylo_cpu.so'), build_command=build,
                      compiler=subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
                      cpu=next(l.split(':')[1].strip() for l in cpuinfo if l.startswith('model name')),
                      memtotal=Path('/proc/meminfo').read_text().splitlines()[0], os=platform.platform(),
                      affinity=sorted(os.sched_getaffinity(0)), environment=version_info(sys.executable),
                      fixture_generator_sha256=sha256(ROOT / 'qualification/phylo_fixtures.py'),
                      seed=36591, parameters=dict(shape='balanced', per_tip_change=.2, missing=.05,
                      model='JC69', threads=1, memory_mib=512, max_batch_columns=8192), runs=[])
        for i, (tips, sites, panel, view) in enumerate(jobs):
            result = pair(args, roots, native, scratch / f'fixture-{i}', scratch, tips, sites, panel, view, i)
            report['runs'].append(result)
            args.output.write_text(json.dumps(report, indent=2) + '\n')
        report['code_after'] = {k: source_hashes(v) for k, v in roots.items()}
        if report['code'] != report['code_after']:
            raise ValueError('Source code changed during benchmark')
        args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
