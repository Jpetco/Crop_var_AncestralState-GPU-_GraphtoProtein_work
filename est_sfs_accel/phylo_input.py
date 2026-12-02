"""Rooted Newick input and bounded aligned-DNA tiles for phylogenetic inference."""

import csv
from collections import namedtuple
from contextlib import contextmanager
import gzip
import hashlib
from io import StringIO
import math
from pathlib import Path
import re
import struct

from Bio.Data.IUPACData import ambiguous_dna_values
import numpy as np
import pysam


class Tree(namedtuple("Tree", "ids parent children length age age_unit tips root preorder postorder index")):
    def ancestors(self, node):
        """Yield the node, its parent, and successive ancestors through the root."""
        if not 0 <= node < len(self.ids):
            raise ValueError("Node index outside tree")
        while node != -1:
            yield node
            node = self.parent[node]


def _preorder(root):
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.clades))


def _read_ages(path, labels, parent):
    if path is None:
        return (None,) * len(labels), None
    with Path(path).open(newline="") as inp:
        data = csv.DictReader(inp, delimiter="\t")
        if data.fieldnames not in (["node", "age"], ["node", "age", "unit"]):
            raise ValueError("Node-age TSV requires node, age and optional unit")
        rows = list(data)
    units = {r["unit"] for r in rows if r.get("unit")}
    if len(units) > 1:
        raise ValueError("All node ages must have the same unit")
    dated = {r["node"]: float(r["age"] or "nan") for r in rows}
    if len(dated) != len(rows) or set(dated).difference(labels) or any(None in r for r in rows):
        raise ValueError("Unknown, duplicate or malformed node-age record")
    values = tuple(dated.get(name) for name in labels)
    upper = [math.inf] * len(labels)
    for i, (age, p) in enumerate(zip(values, parent, strict=True)):
        if age is not None and not (math.isfinite(age) and 0 <= age <= upper[p]):
            raise ValueError(f"Age is invalid or older than an ancestor for {labels[i]!r}")
        upper[i] = upper[p] if age is None else age
    return values, next(iter(units), None)


def read_tree(path, ages=None):
    """Read a rooted tree; sort tip IDs and assign stable topology-based internal IDs."""
    from Bio import Phylo
    from Bio.Phylo import NewickIO
    text = Path(path).read_text(encoding="utf-8")
    # Check lexical coverage before Bio.Phylo parses: it can skip stray punctuation
    # and overwrite consecutive labels. Mask doubled quote escapes only for this check.
    def symbol(match):
        value = match.group()
        if value.startswith("["):
            return "!" if value.upper() == "[&U]" else ""
        if value.startswith(":"):
            return "B"  # branch length
        return value if value in "(),;\n" else "L"  # node label
    syntax = "".join(NewickIO.tokenizer.sub(symbol, text.replace("''", "Q")).split())
    if not syntax.endswith(";") or re.search(r"[^(),;LB]|[LB]L|[,(B]B", syntax):
        raise ValueError("Invalid Newick syntax or explicitly unrooted tree")
    try:
        # Keep numeric internal labels as identifiers, including leading zeroes.
        root = Phylo.read(StringIO(text), "newick", rooted=True, comments_are_confidence=True).root
    except NewickIO.NewickError as error:
        raise ValueError(f"Invalid Newick tree: {error}") from error
    if root.branch_length not in (None, 0):
        raise ValueError("A root has no parent edge. Omit the root stem or use zero")
    root.branch_length = 0.0
    for node in reversed(list(_preorder(root))):
        if (not node.clades and not node.name) or not all(c.isprintable() for c in node.name or ""):
            raise ValueError("Each tree tip needs a printable, nonempty ID")
        if node.branch_length is None or not 0 <= node.branch_length < math.inf:
            raise ValueError(f"Invalid or missing branch length for {node.name or 'internal node'}")
        node.clades.sort(key=lambda c: c.signature)
        content = b"I" + b"".join(c.signature for c in node.clades) if node.clades else b"T" + node.name.encode()
        node.signature = hashlib.sha256(content).digest()
        node.name = node.name or "clade_" + node.signature.hex()[:24]
    nodes = list(_preorder(root))
    ids = tuple(n.name for n in nodes)
    index = {name: i for i, name in enumerate(ids)}
    if len(index) != len(ids):
        raise ValueError("Tip and internal node IDs must be unique")
    children = tuple(tuple(index[c.name] for c in node.clades) for node in nodes)
    parents = {child: i for i, group in enumerate(children) for child in group}
    parent = tuple(parents.get(i, -1) for i in range(len(ids)))
    age, unit = _read_ages(ages, ids, parent)
    tips = tuple(index[name] for name in sorted(n.name for n in nodes if not n.clades))
    order = tuple(range(len(ids)))
    return Tree(ids, parent, children, tuple(n.branch_length for n in nodes),
                age, unit, tips, 0, order, order[::-1], index)


_DNA = b"ACGTRYSWKMBDHVN-?acgtryswkmbdhvn"
_MASK = np.zeros(256, dtype=np.uint8)
for _code in _DNA:
    _bases = ambiguous_dna_values.get(chr(_code).upper(), "")
    _MASK[_code] = sum(1 << "ACGT".index(base) for base in _bases)


def _fasta_lines(stream):
    """Report byte offsets, headers and widths without loading unwrapped rows."""
    chunk = 65536
    offset = 0
    while line := stream.readline(chunk):
        if line.startswith(b">"):
            if len(line) == chunk and not line.endswith(b"\n"):
                raise ValueError("FASTA header exceeds 64 KiB")
            name = line[1:].split(None, 1)
            if not name or b"\0" in name[0]:
                raise ValueError("Empty or invalid FASTA sequence ID")
            yield offset, name[0].decode(), 0, 0
            offset += len(line)
            continue
        start, bases = offset, 0
        while line:
            # Keep a CRLF pair together when it straddles the read limit.
            if len(line) == chunk and line.endswith(b"\r"):
                line += stream.read(1)
            content = line.removesuffix(b"\n").removesuffix(b"\r")
            if content.translate(None, _DNA):
                raise ValueError(f"Invalid aligned DNA at FASTA byte {offset}")
            offset += len(line)
            bases += len(content)
            if len(line) != chunk or line.endswith(b"\n"):
                break
            line = stream.readline(chunk)
        yield start, None, bases, offset - start


def validate_fasta(path):
    """Check every record and reconstruct standard .fai offsets before random access."""
    with path.open("rb") as raw:
        opener = gzip.open if raw.peek(2)[:2] == b"\x1f\x8b" else open
    records = {}
    record = name = None
    last = (0, 0)
    with opener(path, "rb") as stream:
        for offset, header, bases, size in _fasta_lines(stream):
            if header is not None:
                if record is not None and not record[0]:
                    raise ValueError(f"Empty aligned FASTA record {name!r}")
                name = header
                if header in records:
                    raise ValueError(f"Duplicate FASTA ID {header!r}")
                record = records[header] = [0, 0, 0, 0]
            elif bases:
                if record is None:
                    raise ValueError("FASTA sequence appears before a header")
                if not record[0]:
                    # FAI fields are length, offset, bases per line and bytes per line.
                    # HTSlib counts a synthetic LF for an unterminated line at EOF.
                    record[1:] = offset, bases, max(size, bases + 1)
                elif last != tuple(record[2:]) or bases > record[2]:
                    raise ValueError(f"Inconsistent FASTA line wrapping for {name!r}")
                record[0] += bases
            last = bases, size
    if record is None or not record[0]:
        raise ValueError("Empty or incomplete aligned FASTA")
    if len({row[0] for row in records.values()}) != 1:
        raise ValueError("Aligned FASTA records must have equal widths")
    return records


def _check_bgzf(path):
    """Verify compressed and uncompressed offsets of all BGZF data blocks."""
    index = Path(str(path) + ".gzi")
    with path.open("rb") as data:
        if data.peek(2)[:2] != b"\x1f\x8b":
            return
        if not index.is_file():
            raise ValueError(f"Missing BGZF index {index}. Run samtools faidx first.")
        with index.open("rb") as entries:
            size = entries.read(8)
            offset = total = count = 0
            while header := data.read(18):
                if len(header) != 18 or header[:4] != b"\x1f\x8b\x08\x04" or header[10:16] != b"\x06\x00BC\x02\x00":
                    raise ValueError("Indexed compressed FASTA must use BGZF")
                length = int.from_bytes(header[16:18], "little") + 1
                if length < 28:
                    raise ValueError("Invalid BGZF block length")
                data.seek(length - 22, 1)
                end = data.read(4)
                if len(end) != 4:
                    raise ValueError("Truncated BGZF block")
                uncompressed = int.from_bytes(end, "little")
                if uncompressed and offset:
                    if entries.read(16) != struct.pack("<QQ", offset, total):
                        raise ValueError("BGZF index disagrees with FASTA. Rebuild it with samtools faidx.")
                    count += 1
                total += uncompressed
                offset += length
            if size != struct.pack("<Q", count) or entries.read(1):
                raise ValueError("Malformed BGZF index. Rebuild it with samtools faidx.")


@contextmanager
def open_alignment(path, tree):
    """Open a validated indexed plain or BGZF aligned FASTA."""
    path = Path(path)
    index = Path(str(path) + ".fai")
    if not index.is_file():
        raise ValueError(f"Missing FASTA index {index}. Run samtools faidx first.")
    _check_bgzf(path)
    records = validate_fasta(path)
    with index.open(encoding="utf-8") as source:
        for name, record in records.items():
            fields = source.readline().rstrip("\n").split("\t")
            if fields != [name, *map(str, record)]:
                raise ValueError("FASTA index disagrees with alignment. Rebuild it with samtools faidx.")
        if source.readline():
            raise ValueError("FASTA index has extra entries. Rebuild it with samtools faidx.")
    if not any(tree.ids[tip] in records for tip in tree.tips):
        raise ValueError("No alignment sequence names match tree tips")
    with pysam.FastaFile(str(path)) as fasta:
        yield fasta, next(iter(records.values()))[0]


def iter_tiles(fasta, width, tips, batch_size):
    matched = [(i, name) for i, name in enumerate(tips) if name in fasta]
    for start in range(0, width, batch_size):
        stop = min(start + batch_size, width)
        codes = np.full((stop - start, len(tips)), ord("?"), dtype=np.uint8)
        for i, name in matched:
            seq = fasta.fetch(name, start, stop).encode("ascii")
            if len(seq) != stop - start or seq.translate(None, _DNA):
                raise ValueError(f"Invalid indexed FASTA slice for {name!r} at {start}")
            codes[:, i] = np.frombuffer(seq, dtype=np.uint8)
        yield start, codes, _MASK[codes]
