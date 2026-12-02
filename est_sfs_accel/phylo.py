"""Reconstruct ancestral nucleotides from a rooted tree and indexed alignment."""

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import __version__
from .phylo_input import iter_tiles, open_alignment, read_tree
from .phylo_likelihood import LikelihoodEngine


def add_parser(subparsers):
    parser = subparsers.add_parser("phylo", help=__doc__)
    for name in ("tree", "alignment", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference-tip", help="Give 1-based positions along this FASTA tip")
    parser.add_argument("--ages", type=Path, help="TSV with node, age and optional unit")
    parser.add_argument("--age-units")
    parser.add_argument("--model", choices=("JC69", "HKY85", "GTR"), default="JC69")
    parser.add_argument("--frequencies", help="A,C,G,T stationary frequencies")
    parser.add_argument("--rates", help="GTR rates in AC,AG,AT,CG,CT,GT order")
    parser.add_argument("--kappa", type=float, default=2.)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--nodes", help="all internal nodes (default), root, or CSV IDs")
    selection.add_argument("--focal", help="CSV tips whose ancestral paths to the root are requested")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--backend", choices=("native-cpu", "native-cuda"), default="native-cpu")
    parser.add_argument("--batch-size", type=int, default=8192, help="Maximum columns per row group")
    parser.add_argument("--memory-mib", type=int, default=256, help="Working-buffer budget")


def _selected_nodes(tree, nodes, focal):
    if focal is not None:
        paths = {}
        for name in focal.split(","):
            tip = tree.index.get(name)
            if tip not in tree.tips:
                raise ValueError(f"Focal ID {name!r} is not a tree tip")
            paths[name] = tuple(i for i in tree.ancestors(tip) if i != tip or tip == tree.root)
        return tuple(dict.fromkeys(i for path in paths.values() for i in path)), paths
    if nodes is None or nodes == "all":
        return tuple(i for i in tree.preorder if tree.children[i] or i == tree.root), {}
    names = (tree.ids[tree.root],) if nodes == "root" else nodes.split(",")
    selected = tuple(dict.fromkeys(tree.index[name] for name in names))
    if any(node in tree.tips and node != tree.root for node in selected):
        raise ValueError("Explicit posterior nodes must be ancestral nodes")
    return selected, {}


def _input_identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _schema(args, tree, tips, nodes, paths, engine, batch):
    metadata = dict(
        version=__version__, base_order="ACGT", model=engine.metadata, batch_size=batch,
        tip_ids=tips, node_ids=[tree.ids[i] for i in nodes], age_units=args.age_units or tree.age_unit,
        focal={name: [tree.ids[i] for i in path] for name, path in paths.items()},
        reference_tip=args.reference_tip, coordinate_system="one-based",
        tree_sha256=hashlib.sha256(args.tree.read_bytes()).hexdigest(),
        ages_sha256=hashlib.sha256(args.ages.read_bytes()).hexdigest() if args.ages else None,
        tree=[dict(node_id=name, parent_id=None if parent == -1 else tree.ids[parent],
                   branch_length=length, age=age)
              for name, parent, length, age in zip(tree.ids, tree.parent, tree.length, tree.age, strict=True)],
    )
    return pa.schema([
        ("column", pa.int64()), ("pos", pa.int64()), ("observed", pa.binary(len(tips))),
        ("log_likelihood", pa.float64()), ("status", pa.string()),
        ("posterior", pa.list_(pa.float64(), 4 * len(nodes))),
    ], metadata={b"fastestsfs": json.dumps(metadata).encode()})


def _record_batch(start, codes, masks, nodes, schema, evaluate, ref_col, last_pos):
    # Identical complete tip patterns share one likelihood [kobert_stamatakis_flouri_2017].
    masks[masks == 0] = 15
    keys = np.ascontiguousarray(masks).view((np.void, masks.shape[1])).ravel()
    unique, inverse = np.unique(keys, return_inverse=True)
    result = evaluate(unique.tobytes())
    likelihood = result.log_likelihood[inverse]
    status = np.where(np.isneginf(likelihood), "impossible",
                      np.where((masks == 15).all(axis=1), "prior_only", "ok"))
    values = np.empty((len(codes), len(nodes), 4))
    for i, node in enumerate(nodes):
        values[:, i] = result.marginals[node][inverse]
    posterior = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), 4 * len(nodes))
    observed = pa.Array.from_buffers(schema.field("observed").type, len(codes),
                                     [None, pa.py_buffer(codes)])
    if ref_col is None:
        pos = pa.nulls(len(codes), pa.int64())
    else:
        occupied = codes[:, ref_col] != ord("-")
        positions = last_pos + np.cumsum(occupied, dtype=np.int64)
        last_pos = int(positions[-1])
        pos = pa.array(positions, mask=~occupied)
    return pa.record_batch([
        pa.array(np.arange(start + 1, start + len(codes) + 1, dtype=np.int64)),
        pos, observed, pa.array(likelihood), pa.array(status), posterior,
    ], schema=schema), last_pos


def run(args):
    if min(args.batch_size, args.memory_mib, args.threads) < 1:
        raise ValueError("Batch size, memory and thread count must be positive")
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    inputs = [args.alignment, Path(str(args.alignment) + ".fai"), args.tree]
    if args.ages:
        inputs.append(args.ages)
    gzi = Path(str(args.alignment) + ".gzi")
    if gzi.exists():
        inputs.append(gzi)
    if not inputs[1].is_file():
        raise ValueError(f"Missing FASTA index {inputs[1]}. Run samtools faidx first.")
    original = [_input_identity(path) for path in inputs]
    tree = read_tree(args.tree, ages=args.ages)
    tips = [tree.ids[i] for i in tree.tips]
    if args.reference_tip and args.reference_tip not in tips:
        raise ValueError("Reference ID must name a tree tip")
    nodes, paths = _selected_nodes(tree, args.nodes, args.focal)
    if args.age_units and tree.age_unit and args.age_units != tree.age_unit:
        raise ValueError("Age units disagree with the age table")
    frequencies = list(map(float, args.frequencies.split(","))) if args.frequencies else None
    rates = list(map(float, args.rates.split(","))) if args.rates else None
    engine = LikelihoodEngine(tree.children, tree.length, tree.root, tree.tips, model=args.model,
                              frequencies=frequencies, rates=rates, kappa=args.kappa,
                              backend=args.backend, threads=args.threads)
    working = engine.working_bytes_per_pattern(nodes) + 24 * len(tips) + 128 * len(nodes) + 512
    batch = min(args.batch_size, args.memory_mib * 2**20 // (2 * working))
    if batch < 1:
        raise ValueError("Memory budget is too small for one column")
    schema = _schema(args, tree, tips, nodes, paths, engine, batch)

    @lru_cache(maxsize=1)
    def evaluate(patterns):
        return engine.evaluate(np.frombuffer(patterns, np.uint8).reshape(-1, len(tips)), nodes=nodes)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (open_alignment(args.alignment, tree) as (fasta, width),
          TemporaryDirectory(dir=args.output.parent, prefix=".fastestsfs-") as tmp):
        reference = args.reference_tip
        ref_col = tips.index(reference) if reference is not None and reference in fasta else None
        temporary = Path(tmp) / "posterior.parquet"
        last_pos = 0
        with pq.ParquetWriter(
            temporary, schema, compression="zstd",
            use_dictionary=["status", "posterior.list.element"],
            dictionary_pagesize_limit=4 * 1024**2,
        ) as writer:
            for start, codes, masks in iter_tiles(fasta, width, tips, batch):
                batch_rows, last_pos = _record_batch(start, codes, masks, nodes, schema,
                                                     evaluate, ref_col, last_pos)
                writer.write_batch(batch_rows)
        if [_input_identity(path) for path in inputs] != original:
            raise ValueError("An input changed during inference")
        os.link(temporary, args.output)
