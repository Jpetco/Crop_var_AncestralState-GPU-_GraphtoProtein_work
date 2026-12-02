# Reproducibility and validation

## Release identity

The immutable comparison release is FastESTSFS Mini 0.4.0, SHA-256 `5453f4d05fd9109dfbe4961f751c00cd499be63e0332e0a53defc31639c95d4f`. Version 0.4.1 retains its native traversal, ctypes binding, corrected population fitter and embedded EST-SFS 2.04 source byte for byte. The freeze script checks their bytes against the original ZIP before it packages the new sources. The inner `SHA256SUMS` covers every payload file. [Frozen 0.4.0 source](https://chatgpt.com/library?file_id=libfile_e13f4a0d945c8191817633392a0ac1af&account_id=personal)

```sh
python qualification/release.py --reference ../FastESTSFS-Mini-0.4.0.zip
python qualification/release.py --reference ../FastESTSFS-Mini-0.4.0.zip --output ..
sha256sum -c SHA256SUMS
```

The frozen definition counts physical lines, including comments and blank lines, in every first-party runtime source and wrapper. It includes `native/build.py`, which adapts the upstream statistical driver. Pure build files are counted separately. The audit also tabulates nonblank and noncomment lines, file-by-file decisions and tooling results. [Source audit](docs/SOURCE_AUDIT.md)

## Scientific checks

```sh
python -m pip install '.[test]'
bin=$(python -I -c 'from pathlib import Path; import est_sfs_accel; print(Path(est_sfs_accel.__file__).parent / "bin")')
FASTESTSFS_ENGINE="$bin/est-sfs-accel" FASTESTSFS_PHYLO_DIR="$bin" \
  FASTESTSFS_BASELINE=/path/to/0.3.0-environment/bin/fastestsfs python -m pytest -q tests
export FASTESTSFS_PHYLO_DIR="$bin"
python qualification/phylo_frozen_extremes.py frozen.json --backend native-cpu
python qualification/phylo_native_check.py --backend native-cpu --threads 2 --output native.json
python qualification/phylo_iqtree_large.py --iqtree /path/to/iqtree2 --report iqtree.json
```

Run qualification scripts against the installed Mini package. The archived IQ-TREE fixture also checks 500 tips without requiring an IQ-TREE installation. Its five-decimal output sets the probability tolerance. The frozen arbitrary-precision fixture spans positive probabilities below normal binary64, including a transition that rounds to zero in linear storage, and distinguishes impossible observations. The population comparison tests all three population models and one to three outgroups with the validated fitter. They include fixed-point controls and the independent missing-outgroup lookup oracle. Record versions, input seeds, settings and exact generated commands from [the result files](results/).

## Mini 0.4.1 versus immutable Mini 0.4.0

Use an installed candidate and an independently installed 0.3.0 CLI for the inherited full-release comparisons. The validation driver extracts the 0.4.0 tests from the checksummed archive, points them at candidate code and records skipped tests individually. The supplemental population check in the current test suite can target an installation of Mini 0.4.0 through `FASTESTSFS_MINI_BASELINE`. The results directory retains the dated records for both releases. Files whose names start with `style-` describe the 0.4.1 review.

```sh
ref=/path/to/FastESTSFS-Mini-0.4.0.zip
python qualification/style_validate.py --reference-zip "$ref" \
  --baseline-03 /path/to/v03/bin/fastestsfs --engine "$bin/est-sfs-accel" \
  --native-dir "$bin" --iqtree /path/to/iqtree2 --output style-validation.json
FASTESTSFS_MINI_BASELINE=/path/to/mini040/bin/fastestsfs \
  FASTESTSFS_ENGINE="$bin/est-sfs-accel" FASTESTSFS_PHYLO_DIR="$bin" python -m pytest -q tests
python qualification/style_benchmark.py --baseline-archive "$ref" \
  --work /path/to/scratch --output style-benchmark.json --edge
python qualification/style_benchmark.py --baseline-archive "$ref" --tips 50 \
  --sites 1000000 --views all --panels diverse --work /path/to/scratch \
  --output style-benchmark-1m.json
```

The matched benchmark compares reconstructed posterior and likelihood words, positions including nulls, raw observations, status and provenance. It compares node selections, branch lengths, ages and model parameters and permits the version identifier to differ. The report includes input hashes, dependencies, compiler settings and exact commands. The larger inputs are synthetic. [Matched CPU measurements](qualification/STYLE_BENCHMARKS.md) · [Validation record](results/style-validation.json) · [Installation record](results/style-install.json)

## Historical 0.3.0 versus 0.4.0 CPU scalability

The original 0.4.0 release included this comparison to its full 0.3.0 predecessor. Its frozen results remain in the distribution. The historical benchmark opens the checksummed reference ZIP and checks the preserved source, generates both repeat-heavy and diverse aligned FASTA, measures each full command, and reconstructs site-by-node-by-base output in batches. It compares the original dictionary expansion with the Mini Parquet reader. Linux `wait4` peak RSS includes imports and output buffers. Wall time includes FASTA validation, inference and writing, and excludes FASTA generation, indexing and readback. CPU affinity, input hashes, seed, dependencies, native-library hash and exact commands appear in the JSON.

```sh
python -m pip install '.[benchmark]'
python qualification/benchmark.py --baseline-archive ../FastESTSFS-0.3.0.zip \
  --native-dir /absolute/path/to/installed/est_sfs_accel/bin \
  --baseline-python /path/to/0.3.0-environment/bin/python \
  --work /path/to/scratch --output benchmark.json
```

The data are synthetic. Pattern redundancy and selected node count materially affect timing and output size. The memory budget limits working arrays per batch. Peak RSS also includes the Python interpreter, shared libraries, tree and input index metadata, and the Parquet footer's row-group metadata.

## Physical native CUDA qualification

Build on a CUDA-enabled machine with `FASTESTSFS_BUILD_CUDA=1 python -m pip install '.[test,benchmark]'`. From the source root on HPC3, activate that environment, load your site's GSL and CUDA modules or set the required paths, and submit with your authorized GPU account.

```sh
sbatch --account="$GPU_ACCOUNT" qualification/phylo_gpu.slurm
```

Change the partition when using a cluster with a different GPU queue name. Set `FASTESTSFS_GPU_RESULTS` for the report directory, `FASTESTSFS_GPU_SITES` to change the fixture length, and `SLURM_TMPDIR` or `TMPDIR` to scratch space with enough free storage for two completed Parquet files. The job requires a functioning NVIDIA device and fails if device-side tests cannot run. It checks the frozen rare cases, independent enumerations, randomized JC69/HKY85/GTR comparisons, archived 500-tip IQ-TREE output and complete Parquet readback on CPU versus GPU. Per-command reports record wall time, host RSS and output size. Include profiler measurements if separately reporting device memory, transfers or kernel timing.

The native kernel uploads only a batch of unique tip masks and changed selections. It computes upward and downward passes and extracts output on the device. The host synchronizes before writing the resulting batch. The current release reports CPU validation and CUDA compilation evidence. Physical numerical parity, GPU performance and device memory have not been measured here.
