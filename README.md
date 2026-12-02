# FastESTSFS Mini 0.4.1

FastESTSFS Mini calculates ancestral states from prepared inputs. It includes the validated population fitter and the native fixed-tree CPU/CUDA traversal from FastESTSFS 0.3.0. Use the [full 0.3.0 release](https://chatgpt.com/library?file_id=libfile_9c7b1c9ccb088191974cfab9069443b3&account_id=personal) for population VCF/BCF preparation, MAF, downstream joins, archives and resumable workflow stages.

## Install

Use Python 3.11 or later, a C and C++17 toolchain, and GSL development libraries. On Debian or Ubuntu the system packages are `build-essential libgsl-dev python3-venv`. On macOS, install GSL with Homebrew and set `CPPFLAGS` and `LDFLAGS` if the compiler cannot locate it. The macOS build selects serial execution by default. On a compiler without OpenMP, set `FASTESTSFS_NO_OPENMP=1`.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
fastestsfs --version
```

Run these commands in the extracted 0.4.1 source directory. Use a separate environment for each version because both Mini and the full release install the `fastestsfs` command and the `est_sfs_accel` Python namespace.

To compile the optional fixed-tree GPU library on a CUDA system, install with `FASTESTSFS_BUILD_CUDA=1 python -m pip install .`. Set `FASTESTSFS_CUDA_ARCH` to the target architecture if needed, for example `sm_80`. The runtime requires the toolkit shared runtime and a working NVIDIA driver. Select the library explicitly with `--backend native-cuda`. The population fit runs on CPU.

## Population inference

```sh
fastestsfs infer --input examples/counts.txt --n-outgroups 2 --model K2 \
  --seed 12345 --nrandom 0 --threads 4 --out-dir pop
```

Use the original EST-SFS order **A,C,G,T** in each comma-separated quartet, with whitespace between the focal quartet and each of one to three outgroup quartets. Put the closest outgroup first. A zero outgroup quartet represents an unobserved base. Use a fixed focal chromosome count across input rows, with a maximum of two observed focal alleles per site. The native parser checks this contract.

The output directory contains the original-format `sfs.txt` and `probabilities.txt`, the fit configuration, updated seed, and run diagnostics. The per-site quantity is the probability that the population-major allele is ancestral, subject to the original fixed-site sentinel. See [statistical methods and fixed-site interpretation](METHODS.md).

## Fixed-tree inference

```sh
samtools faidx examples/alignment.fa
fastestsfs phylo --tree examples/tree.nwk --alignment examples/alignment.fa \
  --reference-tip plantA --model JC69 --nodes all --output posteriors.parquet

fastestsfs phylo --tree examples/tree.nwk --alignment examples/alignment.fa \
  --reference-tip plantA --focal plantA --ages examples/ages.tsv \
  --age-units Ma --output focal.parquet
```

Supply a rooted Newick tree with finite nonnegative branch lengths and unique tip IDs. The FASTA must already be aligned, with equal-length named rows and a matching `.fai` index. Plain FASTA and BGZF FASTA are supported. BGZF requires a matching `.gzi` index. A missing tip is unobserved at all columns. For measured alignments, columns must already represent homologous positions. Include invariant sites when they belong to the analysis. All four states enter each posterior regardless of the set of observed nucleotides.

Use `--nodes all` for every internal node or `--focal TIP[,TIP...]` for one or more tip-to-root paths. `--ages` provides optional calibrated node ages as a TSV. Ages are annotated on the nodes, and branch lengths still determine the nucleotide transition probabilities. JC69 uses equal frequencies. HKY85 and GTR accept `--frequencies A,C,G,T`; use `--kappa` for HKY85 and `--rates AC,AG,AT,CG,CT,GT` for GTR. Values are supplied by the user. The engine conditions on them.

The output is one lossless Zstandard-compressed Parquet file. The schema metadata under `fastestsfs` declares the tip order, node order, model, and branch lengths and ages. Each site row includes the one-based alignment column, a nullable reference-tip coordinate if requested, raw tip bytes, log likelihood, status and one fixed-size binary64 posterior vector. The vector is node-major and each node uses A, C, G, T order. A focal reference gap has a null coordinate. Missing observations and IUPAC ambiguity remain in the raw tip bytes. An impossible column has log likelihood `-inf` and undefined posterior values. Both use native IEEE 754 representations.

```python
import json
import pyarrow.parquet as pq

f = pq.ParquetFile("posteriors.parquet", pre_buffer=False)
meta = json.loads(f.schema_arrow.metadata[b"fastestsfs"])
for batch in f.iter_batches(batch_size=1024, columns=["posterior"]):
    values = batch.column(0).flatten().to_numpy(zero_copy_only=False)
    posteriors = values.reshape(-1, len(meta["node_ids"]), 4)
```

`--batch-size` caps columns per row group and `--memory-mib` budgets working buffers. Python, library and Parquet footer overhead are outside this budget. Writes publish atomically and require a new destination on a local or shared filesystem that supports hard links for Parquet and no-replace rename for population output. Both commands consume one independent dataset per invocation. Large independent alignments can be submitted as separate jobs.

## Reproduce and cite

[Reproducibility and qualification](REPRODUCIBILITY.md) gives test and benchmark commands, including the SLURM CUDA script. See the [0.4.1 source review](docs/SOURCE_AUDIT.md), [matched 0.4.0 and 0.4.1 timings](qualification/STYLE_BENCHMARKS.md), [installation tests](results/style-install.json), [methods](METHODS.md), [software citation](CITATION.cff), [bibliography](REFERENCES.bib), and [attribution](NOTICE.md).
