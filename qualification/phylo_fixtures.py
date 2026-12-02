#!/usr/bin/env python3
"""Build deterministic labeled trees and DNA alignments for ASR qualification."""
import argparse
import json
from pathlib import Path

import numpy as np


def topology(tips, shape):
    leaves = [f"T{i:03}" for i in range(tips)]
    serial = 0

    def length(index):
        return f"{(index % 13 + 2) / 100:.2f}"

    def join(children):
        nonlocal serial
        serial += 1
        return "(" + ",".join(children) + f")N{serial:03}:{length(serial)}"

    trees = [f"{name}:{length(i)}" for i, name in enumerate(leaves)]
    if shape == "star":
        root = join(trees)
    elif shape == "comb":
        root = trees[0]
        for tree in trees[1:]:
            root = join([root, tree])
    else:
        while len(trees) > 1:
            trees = [join(trees[i:i + 2]) if i + 1 < len(trees) else trees[i]
                     for i in range(0, len(trees), 2)]
        root = trees[0]
    return leaves, root[:root.rfind(")") + 1] + "Root;\n"


def prepare(directory, tips, sites, pattern_cap, shape="balanced", missing=0.05, seed=36591):
    """Pattern cap controls intentional repeats. Small alphabets can collide naturally."""
    directory.mkdir(parents=True, exist_ok=True)
    leaves, tree = topology(tips, shape)
    (directory / "tree.nwk").write_text(tree)
    patterns = min(sites, pattern_cap or sites)
    alphabet = np.frombuffer(b"ACGT", dtype=np.uint8)
    with (directory / "alignment.fa").open("wb") as out:
        for i, leaf in enumerate(leaves):
            rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
            shared = np.random.default_rng(seed + 1).integers(4, size=patterns, dtype=np.uint8)
            substitutions = rng.random(patterns) < 0.20
            offsets = rng.integers(1, 4, size=patterns, dtype=np.uint8)
            chars = alphabet[(shared + substitutions * offsets) % 4]
            if i:
                chars[rng.random(patterns) < missing] = ord("N")
            seq = chars.tobytes()
            out.write(b">" + leaf.encode() + b"\n")
            # Preserve line boundaries even when the repeated panel ends mid-line.
            for start in range(0, sites, 65536):
                count = min(65536, sites - start)
                offset = start % patterns
                first = min(count, patterns - offset)
                repeats, tail = divmod(count - first, patterns)
                fragment = seq[offset:offset + first] + seq * repeats + seq[:tail]
                out.write(b"\n".join(fragment[j:j + 128] for j in range(0, count, 128)) + b"\n")
    info = dict(tips=tips, sites=sites, pattern_cap=pattern_cap, shape=shape, missing=missing,
                seed=seed, reference_tip=leaves[0], alignment_bytes=(directory / "alignment.fa").stat().st_size)
    (directory / "fixture.json").write_text(json.dumps(info, indent=2) + "\n")
    return directory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--tips", type=int, required=True)
    p.add_argument("--sites", type=int, required=True)
    p.add_argument("--patterns", type=int, default=64, help="0 generates a fresh random draw per column")
    p.add_argument("--shape", choices=["balanced", "comb", "star"], default="balanced")
    p.add_argument("--missing", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=36591)
    a = p.parse_args()
    if a.tips < 2 or a.sites < 1 or a.patterns < 0 or not 0 <= a.missing <= 1:
        p.error("At least two tips and positive sites are required. Missing fraction must be in [0,1].")
    prepare(a.directory, a.tips, a.sites, a.patterns, a.shape, a.missing, a.seed)


if __name__ == "__main__":
    main()
