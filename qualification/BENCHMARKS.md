# Matched CPU benchmark

For the current Mini 0.4.1 vs Mini 0.4.0 matched trials, see [the release-quality benchmark](STYLE_BENCHMARKS.md). The measurements below compare Mini 0.4.0 with the original full 0.3.0 package.

The benchmark expands both outputs to logical alignment column, ancestral node and A/C/G/T state order. It compares every finite float64 posterior and likelihood word, site status, alignment position, reference position and observed tip vector. It also checks normalization and records hashes of both reconstructed probability streams. The benchmark includes 25, 50, 200 and 500-tip balanced trees, 100,000 columns, all-node and focal-path outputs, and a 50-tip, one-million-column all-node run. Focal runs request the same ancestral nodes in both tools. They measure node marginals along the reference-to-root path.

The full matrix uses JC69, the same native CPU binary, one requested CPU thread, a 512 MiB requested working-memory budget, 5% simulated missing calls on nonreference tips and seed 36591. Repetitive fixtures cycle through 128 simulated columns. Diverse fixtures draw a new column each time with a 20% per-tip change probability from a shared site state. The report independently counts exact raw patterns, which can repeat by chance even in a diverse fixture. These synthetic performance fixtures are separate from biological simulation.

Linux `wait4` supplies peak process RSS. The command measures wall time from process launch through finished output on the same shared filesystem. Input generation, FASTA indexing, exact pattern counting and validation readback occur outside the measured CLI. File byte counts include all published files for each tool. The 0.3.0 baseline uses its pattern-compressed layout and emits additional site annotations. Mini emits site-by-node vectors with built-in Parquet dictionary encoding in a single schema. The scientific payload compared here is identical. Wall times are single observations, with alternating order and pinned CPU affinity. The host, filesystem and page cache were shared, including with the separate million-column run on another pinned CPU. Raw results include combined user and system CPU times.

- [100,000-column matrix](../results/benchmark-100k-final.json)
- [50-tip, one-million-column diverse run](../results/benchmark-1m-50-diverse.json)

## Measured results

All 17 pairs recovered **208.8 million** four-state vectors with identical FP64 words and matching log likelihoods. The maximum absolute normalization error was 4.44 × 10⁻¹⁶. The pairs below show **0.3.0 / Mini**, with MB in decimal units.

| Tips | Columns | Distinct patterns | Selection | Wall seconds | Peak host MiB | Output MB |
|---:|---:|---:|---|---:|---:|---:|
| 25 | 100,000 | 128 | All | 1.09 / 1.16 | 92.6 / 152.1 | 3.20 / 2.12 |
| 25 | 100,000 | 128 | Focal | 0.98 / 0.68 | 94.5 / 102.6 | 1.47 / 0.58 |
| 25 | 100,000 | 99,075 | All | 5.38 / 3.77 | 178.1 / 288.9 | 132.60 / 88.09 |
| 25 | 100,000 | 99,075 | Focal | 2.38 / 1.64 | 141.9 / 158.1 | 32.15 / 20.76 |
| 50 | 100,000 | 128 | All | 1.56 / 2.12 | 95.5 / 169.7 | 5.52 / 5.57 |
| 50 | 100,000 | 128 | Focal | 1.22 / 0.77 | 94.6 / 103.2 | 1.59 / 0.65 |
| 50 | 100,000 | 100,000 | All | 7.62 / 5.43 | 202.1 / 339.8 | 242.95 / 165.81 |
| 50 | 100,000 | 100,000 | Focal | 3.00 / 3.04 | 121.1 / 166.5 | 38.01 / 25.67 |
| 200 | 100,000 | 128 | All | 4.89 / 11.89 | 102.5 / 193.6 | 44.40 / 81.64 |
| 200 | 100,000 | 128 | Focal | 2.46 / 1.28 | 94.7 / 108.4 | 2.30 / 1.18 |
| 200 | 100,000 | 100,000 | All | 15.45 / 19.07 | 228.3 / 352.6 | 945.02 / 647.10 |
| 200 | 100,000 | 100,000 | Focal | 3.66 / 2.84 | 120.2 / 161.3 | 54.69 / 37.30 |
| 500 | 100,000 | 128 | All | 10.26 / 14.00 | 140.0 / 210.4 | 263.05 / 581.55 |
| 500 | 100,000 | 128 | Focal | 2.01 / 1.48 | 94.3 / 116.4 | 5.26 / 3.11 |
| 500 | 100,000 | 100,000 | All | 34.95 / 23.63 | 252.7 / 332.2 | 2,401.74 / 1,618.81 |
| 500 | 100,000 | 100,000 | Focal | 7.19 / 6.93 | 111.2 / 140.2 | 67.30 / 49.01 |
| 50 | 1,000,000 | 999,997 | All | 31.77 / 25.74 | 202.7 / 339.7 | 2,422.56 / 1,652.88 |

Mini's 50-tip diverse all-node RSS was 339.8 MiB at 100,000 columns and 339.7 MiB at one million using the same memory budget. Mini reached higher absolute RSS than 0.3.0 in this matrix. The 0.3.0 pattern layout also used less storage for some repetitive all-node workloads.

## Reproduce

On Linux, install Mini and the 0.3.0 baseline in separate environments. From the extracted Mini source, activate the Mini environment. Use the exact 0.3.0 source ZIP and a directory with the installed or freshly compiled Mini `phylo_cpu.so`. The benchmark verifies the immutable ZIP and the unchanged traversal source, then routes both releases to that same native CPU binary.

```sh
native_dir=$(python -I -c 'from est_sfs_accel.phylo_native import library_path; print(library_path("cpu").parent)')
python qualification/benchmark.py --baseline-archive /path/FastESTSFS-0.3.0.zip \
  --baseline-python /path/baseline-venv/bin/python --native-dir "$native_dir" \
  --work /path/temporary-scratch --output benchmark-100k.json

python qualification/benchmark.py --baseline-archive /path/FastESTSFS-0.3.0.zip \
  --baseline-python /path/baseline-venv/bin/python --native-dir "$native_dir" \
  --work /path/temporary-scratch --output benchmark-1m-50.json \
  --tips 50 --sites 1000000 --views all --panels diverse
```

Set affinity with `taskset -c` on a permitted dedicated CPU if available. Each live fixture may temporarily use several GB for both tools' outputs, the generated FASTA and the 0.3.0 alignment spool. Outputs created inside the fixture's temporary directory are removed as the run completes.
