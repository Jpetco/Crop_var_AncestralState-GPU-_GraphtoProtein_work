# Mini 0.4.1 matched CPU qualification

Frozen Mini 0.4.0 and Mini 0.4.1 ran from the same Python environment with the same native CPU binary and equal CLI settings. Each timing covers startup, FASTA validation, inference, lossless Parquet compression and publication of the output file. Input generation, indexing, validation readback and hashing were outside the timed interval.

## Measurements

| Tips | Columns | Pattern panel | Nodes | Wall s, 0.4.0 / 0.4.1 | Paired time ratio¹ | 0.4.1 sites/s | Peak MiB, 0.4.0 / 0.4.1² | Parquet MB³ |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 50 | 100,000 | repeat | all (49) | 0.89 / 1.12 | 1.313 [0.594, 1.357] | 89,585 | 159.9 / 159.5 | 5.57 |
| 50 | 100,000 | repeat | focal (6) | 0.39 / 0.38 | 0.925 [0.487, 2.212] | 266,375 | 105.4 / 105.2 | 0.65 |
| 50 | 100,000 | diverse | all (49) | 2.60 / 2.85 | 1.130 [1.003, 1.166] | 35,047 | 341.2 / 341.4 | 165.81 |
| 50 | 100,000 | diverse | focal (6) | 1.10 / 0.99 | 0.900 [0.848, 1.162] | 100,743 | 168.7 / 168.4 | 25.67 |
| 200 | 100,000 | repeat | all (199) | 3.63 / 4.11 | 1.012 [0.866, 1.165] | 24,319 | 189.5 / 197.1 | 81.64 |
| 200 | 100,000 | repeat | focal (8) | 0.60 / 0.81 | 1.273 [1.016, 1.391] | 123,546 | 110.5 / 109.7 | 1.18 |
| 200 | 100,000 | diverse | all (199) | 9.33 / 9.39 | 1.007 [0.914, 1.032] | 10,646 | 344.1 / 355.0 | 647.10 |
| 200 | 100,000 | diverse | focal (8) | 2.73 / 2.81 | 1.047 [0.861, 1.128] | 35,537 | 164.1 / 155.0 | 37.30 |
| 500 | 100,000 | repeat | all (499) | 14.91 / 14.05 | 0.943 [0.813, 1.004] | 7,116 | 220.3 / 231.4 | 581.55 |
| 500 | 100,000 | repeat | focal (9) | 1.72 / 1.59 | 0.995 [0.754, 1.044] | 62,846 | 118.5 / 118.4 | 3.11 |
| 500 | 100,000 | diverse | all (499) | 20.24 / 20.70 | 1.022 [0.874, 1.075] | 4,832 | 341.0 / 343.9 | 1,618.81 |
| 500 | 100,000 | diverse | focal (9) | 5.22 / 5.55 | 1.103 [0.931, 1.130] | 18,030 | 140.5 / 140.0 | 49.01 |
| 50 | 1,000,000 | diverse | all (49) | 22.68 / 21.47 | 0.946 [0.915, 1.078] | 46,586 | 339.2 / 339.6 | 1,652.88 |

¹ Wall times are medians. Each paired ratio divides the candidate time by the frozen time for that pair. The table gives the median [minimum, maximum]. Three pairs per condition describe run-to-run variability and give limited power to resolve small differences.

² Linux wait4 reports the high-water resident set size for each CLI process. The table gives the median peak across runs in MiB. The 512 MiB budget applies to working buffers.

³ MB uses decimal units. The output includes raw observations, coordinates, status, log likelihood, metadata and node-major float64 A/C/G/T values. Focal runs request the path from T000 to the root.

## Scientific and storage parity

The matrix reconstructed **203,000,000** site-by-node probability vectors and **2,200,000** site log likelihoods across the selected views. Every 64-bit word matched. The largest absolute deviation of a four-state sum from one was 4.44e-16. Every column number, nullable reference position, raw tip byte, status, schema type, node/tip order, non-version metadata field and row-group boundary matched. The release version in Parquet metadata changed from 0.4.0 to 0.4.1. Repeated files were byte-identical within each release and scenario. The largest file-size difference between releases was 0 bytes.

A separate eight-column control included an absent tip row, missing symbols, IUPAC ambiguity, a reference gap, prior-only sites, and conflicting observations on zero-length branches. It recovered 1 null reference position, 3 prior-only and 2 impossible sites. All 16 posterior NaN words and every impossible-site negative-infinity likelihood were bit-identical.

The 50-tip diverse all-node runs used the same effective 8,192-column batch at both lengths. Median candidate peak RSS was 341.4 MiB at 100,000 columns and 339.6 MiB at one million. Their raw pattern counts were 100,000 and 999,997, respectively. This tests bounded working memory for these inputs.

## Isolated timing checks

Every primary scenario with a candidate/frozen wall ratio above 1.05 under either estimator was repeated on its original CPU after the other benchmark shards had exited. Each confirmation used six alternating pairs with three starts per release. The paired estimate is the median of within-pair candidate/frozen ratios. The unpaired estimate divides the two separate release medians. They can differ when paired trials are variable. The CPU ratio uses child user plus system time, paired. The range is the minimum and maximum observed paired wall ratio.

| Tips | Columns | Panel | View | Original paired / unpaired | Isolated wall s, 0.4.0 / 0.4.1 | Isolated paired wall ratio [range] | Isolated unpaired wall ratio | Isolated paired CPU ratio |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 50 | 100,000 | repeat | all | 1.313 / 1.258 | 0.94 / 0.79 | 0.844 [0.674, 1.368] | 0.843 | 0.876 |
| 50 | 100,000 | diverse | all | 1.130 / 1.096 | 2.58 / 2.55 | 0.984 [0.915, 1.072] | 0.990 | 0.987 |
| 200 | 100,000 | repeat | all | 1.012 / 1.134 | 3.34 / 3.45 | 1.027 [0.942, 1.114] | 1.033 | 1.023 |
| 200 | 100,000 | repeat | focal | 1.273 / 1.347 | 0.59 / 0.59 | 0.997 [0.867, 1.169] | 0.994 | 0.997 |
| 500 | 100,000 | diverse | focal | 1.103 / 1.063 | 5.19 / 5.15 | 1.001 [0.953, 1.023] | 0.992 | 1.000 |

The initial slowdowns did not recur above 5% in the isolated paired medians. These fixtures support retaining the cleanup. The measured variability limits conclusions about small effects and other hardware.

## Verifier memory

A preliminary million-column readback was killed while multiple verifiers were active. Both inference processes had already exited successfully. Replaying the original inspection on the saved outputs under a controlled virtual memory limit produced an ArrowMemoryError during direct multi-row-group reads. Disabling Parquet prebuffering and requesting one row group at a time read the same 1.65 GB files and reproduced all 49 million four-state vectors under that limit with 177.8 MiB peak verifier RSS. This change affects the qualification reader only. The archived 100,000-column matrix used the original reader, and its timed CLI code is unchanged. The prepared benchmark reports contain the driver hash actually used. The small reverse patch recreates the earlier driver from the release copy. [Readback diagnosis](../results/style-readback.json) · [Original reader patch](style_benchmark_initial_reader.patch)

## Reproduction

Run on Linux from the extracted 0.4.1 source with its runtime dependencies installed, GCC with OpenMP, and the original Mini 0.4.0 source ZIP. The driver verifies the archive SHA-256, extracts to a temporary directory, verifies all three native traversal source files byte-for-byte, compiles one shared CPU library, and alternates release order in consecutive pairs. Select available CPU IDs with taskset. The three 100,000-column shards ran on distinct CPUs and shared a filesystem and OS cache. The one-million-column run reused CPU 6 after its 50-tip shard and overlapped the remaining larger-tip shards. Within each shard all runs were sequential. Use a new result filename for each run.

~~~sh
archive=/path/to/FastESTSFS-Mini-0.4.0.zip
work=/scratch/style-runs
bench=qualification/style_benchmark.py
taskset -c 6 python "$bench" --baseline-archive "$archive" --work "$work" --tips 50 --repeats 3 --edge --output "$work/style-50.json" &
small_pid=$!
taskset -c 7 python "$bench" --baseline-archive "$archive" --work "$work" --tips 200 --repeats 3 --output "$work/style-200.json" &
taskset -c 8 python "$bench" --baseline-archive "$archive" --work "$work" --tips 500 --repeats 3 --output "$work/style-500.json" &
wait "$small_pid"
taskset -c 6 python "$bench" --baseline-archive "$archive" --work "$work" --tips 50 --sites 1000000 --panels diverse --views all --repeats 3 --output "$work/style-1m.json"
wait
~~~

The raw reports record source hashes before and after each run, compiler and flags, shared CPU binary hash, software versions, Linux platform, affinity, fixture hashes, shell-equivalent commands and environment, run order, individual wall/user/system times, peak RSS, output bytes and deterministic hashes. The fixture generator uses balanced trees, JC69, seed 36591, a 20% per-tip state-change draw and 5% missing calls on non-reference tips. Repetitive panels cycle 128 simulated patterns. Diverse panels independently draw each column. Physical GPU execution was untested.

Raw data

- [style-benchmark-1m.json](../results/style-benchmark-1m.json)
- [style-benchmark-200.json](../results/style-benchmark-200.json)
- [style-benchmark-50.json](../results/style-benchmark-50.json)
- [style-benchmark-500.json](../results/style-benchmark-500.json)
- [style-benchmark-confirm-200-100000-repeat-all.json](../results/style-benchmark-confirm-200-100000-repeat-all.json)
- [style-benchmark-confirm-200-100000-repeat-focal.json](../results/style-benchmark-confirm-200-100000-repeat-focal.json)
- [style-benchmark-confirm-50-100000-diverse-all.json](../results/style-benchmark-confirm-50-100000-diverse-all.json)
- [style-benchmark-confirm-50-100000-repeat-all.json](../results/style-benchmark-confirm-50-100000-repeat-all.json)
- [style-benchmark-confirm-500-100000-diverse-focal.json](../results/style-benchmark-confirm-500-100000-diverse-focal.json)
