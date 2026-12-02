# Source audit for FastESTSFS Mini 0.4.1

Mini 0.4.1 has **1,845 physical runtime lines** across 14 files, down from 1,852 in Mini 0.4.0 (7 lines, 0.38%). Both releases contain a further 75 lines in two build-only files. The byte-identical 323-line native traversal and 706-line population fitter account for 1,029 lines. Reaching 1,500 would leave 471 lines for the remaining 816, including both scientific input formats, model validation, the public Python interface, FFI ownership and lossless output. The review found seven lines of net savings without weakening those interfaces. It found no simplification that would recover another 345 lines under the preservation constraints. Some functions gained lines to name quantities and explain a check.

## Accounting

The reference is the original `FastESTSFS-Mini-0.4.0.zip`, SHA-256 `5453f4d05fd9109dfbe4961f751c00cd499be63e0332e0a53defc31639c95d4f`. Physical lines are byte `splitlines()` counts, the same accounting as the frozen release. Nonblank lines have at least one non-whitespace character. Noncomment nonblank lines still have content after lexical comment removal. A mixed code/comment line counts once. Python docstrings, preprocessor directives, multiline literals, declaration-only lines and braces count as code. Scientific comments count toward the physical budget. The source adaptation generator `native/build.py` is charged in full to runtime. The unmodified upstream archive is an external dependency. Generated build products, tests, qualification, data, documentation and configuration are excluded from the headline. All distributed runtime wrappers are included.

| File | Physical before | Nonblank before | Noncomment nonblank before | Physical after | Nonblank after | Noncomment nonblank after |
|---|---:|---:|---:|---:|---:|---:|
| `est_sfs_accel/__init__.py` | 3 | 2 | 2 | 3 | 2 | 2 |
| `est_sfs_accel/__main__.py` | 3 | 2 | 2 | 3 | 2 | 2 |
| `est_sfs_accel/cli.py` | 25 | 21 | 21 | 22 | 18 | 18 |
| `est_sfs_accel/phylo.py` | 164 | 148 | 147 | 163 | 146 | 145 |
| `est_sfs_accel/phylo_input.py` | 250 | 228 | 223 | 244 | 222 | 216 |
| `est_sfs_accel/phylo_likelihood.py` | 109 | 97 | 92 | 111 | 98 | 93 |
| `est_sfs_accel/phylo_native.py` | 136 | 124 | 124 | 136 | 124 | 124 |
| `est_sfs_accel/population.py` | 133 | 122 | 122 | 134 | 122 | 122 |
| `native/build.py` | 132 | 123 | 120 | 132 | 123 | 120 |
| `native/build_phylo.py` (build only) | 29 | 24 | 24 | 29 | 24 | 24 |
| `native/engine.cpp` | 540 | 519 | 496 | 540 | 519 | 496 |
| `native/engine.h` | 34 | 34 | 33 | 34 | 34 | 33 |
| `native/phylo_cpu.cc` | 91 | 87 | 84 | 91 | 87 | 84 |
| `native/phylo_cuda.cu` | 102 | 97 | 96 | 102 | 97 | 96 |
| `native/phylo_kernel.h` | 130 | 124 | 115 | 130 | 124 | 115 |
| `setup.py` (build only) | 46 | 38 | 38 | 46 | 38 | 38 |
| **First-party runtime** | 1852 | 1728 | 1677 | 1845 | 1718 | 1666 |
| **Pure build** | 75 | 62 | 62 | 75 | 62 | 62 |
| Runtime + build | 1927 | 1790 | 1739 | 1920 | 1780 | 1728 |

The 16 production/build files comprise 11 Python files and five C++/CUDA sources or headers. The four direct runtime Python dependencies are NumPy, Biopython, pysam and PyArrow. The population executable additionally links GSL and its CBLAS library. OpenMP is optional. Native compilation requires a C and a C++17 compiler, and the optional GPU build needs NVIDIA's toolkit and compatible driver. The two Python build requirements are setuptools and wheel. HTSlib, Arrow/Parquet and Zstandard are provided through the I/O packages. Those bundled/transitive libraries are excluded from the count of direct Python requirements. The optional test extra names two dependencies, pytest and SciPy, and the optional benchmark extra names threadpoolctl. Specialty reference and audit tools are documented separately. [Build metadata](../pyproject.toml) · [Third-party notices](../THIRD_PARTY_NOTICES.md)

Outside runtime, qualification code grew from 1,762 to 2,575 physical lines. The new replay scripts are style_audit.py (231), style_benchmark.py (221), style_validate.py (361). Test code grew from 921 to 948 physical lines, including FASTA read boundaries and comparisons of fitted parameters and outputs with Mini 0.4.0. These counts include .py, .cpp and .slurm sources in qualification/ and tests/. The archived 25-line [reader differential](../qualification/style_benchmark_initial_reader.patch) reconstructs the initial qualification reader. It is reported separately from executable scripts and excluded from runtime and qualification code totals. All original test and qualification source files remain present. The release helper now verifies the Mini baseline hash. The audit JSON includes file hashes and counts for these additions. Neither the entry points nor the wheel runtime import qualification code.

## Original program and style decisions

I/O terminology and program structure were checked against Peter D. Keightley's EST-SFS 2.04 source (`est-sfs.c` and `routine-library.c`) and Jacob Pacheco's `VCF_to_ESTSFS.py` and `ESTSFS_to_ancestral.py` at MorrellLAB commit `829efbf1d73f41e1483aa7fdce5ceb7c62ac1e6c`. The converter scripts served as historical style references. The Mini input contract starts with prepared counts or an indexed alignment. [EST-SFS 2.04](https://sourceforge.net/projects/est-usfs/files/est-sfs-release-2.04.tar.gz/download) · [Conversion scripts at the reviewed revision](https://github.com/MorrellLAB/File_Conversions/tree/829efbf1d73f41e1483aa7fdce5ceb7c62ac1e6c) · [Provenance and source hashes](../reference/provenance.json)

| Area | Original examples | Decision for Mini |
|---|---|---|
| Function organization | EST-SFS divides probability, likelihood, simplex and output work into procedures. Each converter follows one main transformation. | Keep the CLI procedural. Group per-tree data and native resources in the existing small classes. |
| Names | The C program uses names such as `n_outgroup`, `kappa`, and `prob_for_tree`. The scripts mix `est_vcf_convert`, `SecondParse` and VCF field names. | Keep scientific and established ABI names. Use snake case for Python procedures and descriptive names at the input/output boundary. |
| Files | The C driver shares a small C helper library. Each conversion direction has a separate script. | Keep population fitting and fixed-tree reconstruction separate. The CLI dispatches both modes. |
| Comments | Source comments identify the six rates, array indexing and configurations. Converter comments explain BED coordinates and outgroup order. | Explain field ordering, model citations, likelihood scaling, the final FASTA line and CUDA ownership; preserve upstream notices. |
| Numerical calculations | Fixed-size arrays and loops over bases, branches and tree configurations expose calculation order. GSL handles simplex optimization. | Keep the order of floating-point operations in the fit and traversal. The Python layer checks parameters and uses float64 NumPy arrays. |
| Arguments | The C program consumes positional files and a configuration file. The scripts read `sys.argv` directly. | Preserve the native file protocol. Use the existing typed argparse options in the public CLI. |
| Errors and resources | The C helper `gabort` terminates the process. The scripts contain direct indexing and explicit file handling. | Validate at input boundaries, report an informative exit status, close files with context managers, stage outputs and publish on success. |
| Data and control flow | Both styles use explicit loops and simple tables. The C program uses a global configuration array, while the converters build lists and dictionaries. | Use bounded packed arrays, checked iterative tree walks and tile reads. Keep straightforward loops where a vector expression would obscure indexing or checks. |

The review used Google's language guidance for naming, imports, comments, ownership, const use and formatting, and NVIDIA's best practices for CUDA resource handling. The original source also uses conventions such as C globals, short names and statement packing that the frozen mathematical sections preserve. [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) · [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) · [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)

## Function-level decisions

The machine-readable audit records the start/end lines and SHA-256 of **each function and local lambda** in each version, including class methods and callbacks. Decorators are included in Python ranges. A local function's span may overlap its parent's span. The per-file metrics count each line once. File-level declarations and module setup are covered by whole-file hashes. Of the 79 definitions in the 16 production/build files, 14 changed and 65 stayed byte-identical. The public and internal function sets have the same membership. [Full before-and-after inventory](../results/style-lines.json)

| Component | Decision and reason |
|---|---|
| `__init__.py`, `__main__.py`, `cli.py` | Release metadata changed. Module entry point retained. Simplified `main` dispatch, preserving argument parsing and CLI failure reporting. |
| `phylo.py` | In `_record_batch`, the unique pattern input is already flat, so its inverse index needs no second flatten. Use the dtype tuple directly. Assemble age units in `_schema` and check tree metadata lengths with strict zip. In `run`, share the context scope for input and staging while preserving successful-close-before-publish order. Keep selection, cached evaluation and input identity checks. |
| `phylo_input.py` | In `_fasta_lines`, derive physical line widths from stream offsets. In `validate_fasta`, keep the current record directly and track the preceding physical line once. In `_check_bgzf`, pack each little-endian index pair and count with the standard struct library. In `_read_ages`, check label/parent lengths. Keep Newick lexical coverage, escape handling, rooted-tree validation, node ages, matched tip/FAI verification, IUPAC encoding and tiled reading. |
| `phylo_likelihood.py` | Normalize model spelling and frequency totals once in `_model_parameters`; retain the extended-precision retry. `LikelihoodEngine.__init__` consumes validated child indices with the standard `map`; `working_bytes_per_pattern` exposes the same arithmetic with spacing; `evaluate` checks node/edge bounds directly. Preserve the public result type and native delegation. |
| `phylo_native.py` | Keep all six definitions. `library_path`, `_function` and `_check` isolate loader/ABI failure handling. The tree object owns contiguous buffers, persistent CUDA context and cached field layouts. `evaluate` guards shared device state and returns typed array views. CPU and GPU buffer strides differ. |
| `population.py` | In `_summary`, validate native header fields as bytes, pair fitted names/values with strict zip and decode at the JSON boundary. `run` opens the engine log once and reads only its tail on failure. Keep argument bounds, original fit configuration, input identity checks and OS-specific no-overwrite publication. |
| `native/build.py`, `native/engine.h` | The three build/adapter procedures and C ABI declarations remain byte-identical. The adapter applies checksum-pinned transformations to upstream GSL and branch code. Removing it changes the link between the original driver and the corrected fitter. |
| `native/engine.cpp` | Keep the count parser, pattern interning, missing-outgroup likelihoods, worker setup, optimized SFS reductions, original-order spool/output, counters and native error paths as validated. STL, OpenMP and C ABI serve different responsibilities. |
| `native/phylo_kernel.h` | Keep `logsum`, `normalize`, `transport` and `infer`. The same functions supply the CPU and CUDA arithmetic, including normalization and rare transitions. |
| `native/phylo_cpu.cc`, `native/phylo_cuda.cu` | Keep the CPU transition calculation, its local matrix product and batched CPU entry. Keep the CUDA create/free/run ABI, upload and reserve operations, and traversal kernel. CPU and CUDA layout and allocation lifetimes intentionally differ. |
| `native/build_phylo.py`, `setup.py` | Keep the compiler driver and setuptools build hooks. They handle strict floating-point compilation, OpenMP selection, pinned source verification and optional CUDA. |

Two tiny input identity functions retain the five device/inode/size/timestamp fields in each mode. Sharing them would couple the population runner to fixed-tree I/O or add a separate module for two statements. The staged-output procedures differ because one publishes a file and the other an entire directory.

### Native function details

Every function or method below was reviewed in source. All seven native source, header and build files listed here remain byte-identical to Mini 0.4.0. No native formatting or optimization was applied. The scientific reason to keep prescribed evaluation order is that the fitted likelihood feeds a derivative-free optimizer, and the frozen regression requires exact text outputs from the authoritative implementation.

| File | Function or group | Role and disposition |
| --- | --- | --- |
| `native/engine.cpp` | `fail`, `elapsed` | Shared process error and metrics helpers. The C driver calls into this translation unit, and the CLI consumes native timing and error output. |
| | `SiteParser` constructor, `counts`, `done`, `bad`, `space`, `spaces` | A cursor enforces four bounded nonnegative integers, commas, column boundaries and line-specific errors. It avoids constructing one object per input field. |
| | `open_spool`, `intern_row`, `accel_load` | Map sites to integer configuration IDs and spill them in input order to a private unlinked file. Numeric keys keep an all-missing outgroup distinct from each observed base regardless of encounter order. Raw-line cache collisions require exact content matches. Preserves validation, site counts and bounded site-order memory. |
| | `signature`, `index_patterns`, `set_up_workers` | Index reusable major/minor branch patterns and spectrum bins in deterministic order, set OpenMP policies and retain the binary's legacy hook. The prepared-input CLI explicitly clears the population CUDA hook. |
| | `calculate_trees`, `accel_branch` | Compute labeled branch products using original substitution probabilities and deterministic within-bin reductions. Retain the audited JC/K2/R6 arithmetic and thread ownership. |
| | `accel_prepare_sfs`, `accel_sfs` | Preserve the original branch estimates used during each fit stage, fixed-site convention, prior-weighted spectrum objectives and per-configuration ancestry. The last evaluated branch parameters and the selected restart can differ. |
| | `accel_output` (including its flush lambda) | Validate normalized outputs, build reusable configuration suffixes and reconstruct the original indexed rows from the spool in blocks. Retains file format, record order and write error handling. |
| | `accel_validate_args` | Enforce legacy path limits and distinct input/output paths, parse seed/config and reject invalid arguments before the original C program touches outputs. |
| | `accel_iteration`, `accel_eval`, `accel_stop`, `accel_stats` | Measure objective calls and convergence and write checked metrics. The runner also uses the measured input site count to validate both output files. |
| `native/engine.h` | C declarations, `data_struct` and constants | Shared ABI with checksum-pinned, build-adapted upstream C code. Fields and one-based tree indices are part of that data layout. No standalone implementations. |
| `native/phylo_kernel.h` | `logsum`, `normalize`, `transport<Down>` | Stable four-state sum, conditional normalization and direction-specific transition. Signed infinities, rare probabilities and impossible states are covered by the numerical fixtures. Both backends share this arithmetic. |
| | `infer` | Inside/outside traversal over the selected tree, including site likelihood, node marginals and optional edge quantities. Prefix/suffix child sums preserve polytomies and zero-probability observations. |
| `native/phylo_cpu.cc` | `phylo_transition_log` and local `multiply` | Stable closed-form JC69 or uniformization with extended-precision intermediate matrices, retained rare logs and long-edge stationary limit. The high-precision fixture protects this implementation. |
| | `phylo_cpu` | Validate workspace size and allocate per-worker traversal storage with RAII. Distributes independent patterns across OpenMP workers, with a portable serial path. |
| `native/phylo_cuda.cu` | `phylo_cuda_create`, `phylo_cuda_free` and upload lambda | Keep tree, branch and root data resident, track device/stream ownership and clean up partially constructed contexts. |
| | `traverse`, `phylo_cuda_run` and reserve lambda | Reuse capacity, check allocation size and status, upload masks and selected slots, run one fused traversal launch per nonempty batch, return requested results and propagate asynchronous errors. Physical GPU execution remains unverified. |
| `native/build.py` | `between`, `adapt`, `main` | Validate exact upstream source hashes, adapt the released C driver to the validated fitter, and compile/link against GSL without floating-point contraction. Replacement order and convergence instrumentation are part of the release contract. |
| `native/build_phylo.py` | `main` | Build the C++ library and optional native CUDA binary through their respective compilers. Their compilation flags and OpenMP controls serve different toolchains. |

## Automated checks

| Check | 0.4.0 | 0.4.1 |
|---|---:|---:|
| Ruff 0.17.6, E4/E7/E9/F/B, all 11 Python source/build files | 2 B905 diagnostics | 0 |
| Ruff format, files differing from the default layout | 9 of 11 | 9 of 11 |
| YAPF 0.43.0, files differing from its Google preset | 9 of 11 | 9 of 11 |
| clang-format 23.1.5, Google preset, replacements across five C++/CUDA files | 483 | 483 |
| GCC 14.2.0, `-std=c++17 -fopenmp -Wall -Wextra -Wpedantic -fsyntax-only`, engine.cpp and phylo_cpu.cc | 0 diagnostics | 0 diagnostics |

The tools reported line wrapping, import spacing and layout discrepancies. Both native formats were checked without applying edits to the frozen native ABI, conditionals or mathematical source. Python keeps the established compact scientific call layout, some lines over 80 columns and local imports at dependency boundaries. Google-style formatting of every inherited line would entail a broad formatting-only diff. YAPF and clang-format results describe mechanical formatting differences. Neither tool verifies scientific accuracy. The host GCC checks compile the CPU and population translation units and their headers. CUDA execution and numerical parity still require physical hardware. See the separate qualification results for device build and runtime coverage. [Raw diagnostics and formatting counts](../results/style-lines.json)

## Replay

From the unpacked candidate root, with Python 3.12, GNU g++ 14.2 and the original 0.4.0 archive available:

```sh
python -m venv /tmp/fastestsfs-audit
. /tmp/fastestsfs-audit/bin/activate
python -m pip install tree-sitter==0.27.0 tree-sitter-cpp==0.23.4 ruff==0.17.6 yapf==0.43.0 clang-format==23.1.5
python qualification/style_audit.py --reference /path/to/FastESTSFS-Mini-0.4.0.zip --output /tmp/style-lines.json --static
```

The counter uses Python's tokenizer/AST and the tree-sitter C++ grammar. It maps the two native signature qualifiers to equal-length tokens when locating definitions and comments. SHA-256 is always applied to original source bytes. The format and audit tools are qualification-only. [Audit source](../qualification/style_audit.py) · [tree-sitter](https://tree-sitter.github.io/tree-sitter/) · [Ruff](https://docs.astral.sh/ruff/) · [YAPF](https://github.com/google/yapf) · [ClangFormat](https://clang.llvm.org/docs/ClangFormat.html)
