"""Generate reproducible EST-SFS count fixtures and known segregating-site ancestors.

This is a small conditional site simulator, independent of EST-SFS likelihood code.
It does not simulate a coalescent, a genome, selection or plant ascertainment.
"""

import argparse
import json
from pathlib import Path
import random

ONE_HOT = ("1,0,0,0", "0,1,0,0", "0,0,1,0", "0,0,0,1")
BASES = "ACGT"


def changed(base, rng, probability):
    if rng.random() >= probability:
        return base
    # Give transitions twice the weight of each transversion.
    return rng.choice([b for b in range(4) if b != base] + [base ^ 2])


def generate(directory, sites, n, outgroups, seed=18437, divergence=0.15,
             missing=0.0, repeat_panel=0):
    if not (1 <= outgroups <= 3 and 2 <= n <= 9999 and sites > 0):
        raise ValueError("require 1–3 outgroups, 2–9999 chromosomes and at least one site")
    if repeat_panel < 0 or not (0 <= divergence <= 1 and 0 <= missing <= 1):
        raise ValueError("invalid repeat panel, divergence or missingness")
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    if repeat_panel and sites > 10_000_000 and repeat_panel < sites:
        # Only a panel of unique truth labels is needed for a repeated-row timing
        # stress test. Emit exactly the same count bytes as the row-wise generator.
        import tempfile
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            base = Path(tmp)
            meta = generate(base, repeat_panel, n, outgroups, seed, divergence, missing)
            rows = (base / "counts.txt").read_bytes().splitlines(keepends=True)
            block = b"".join(rows)
            cycles, tail = divmod(sites, repeat_panel)
            block_repeats = max(1, (1 << 20) // len(block))
            large = block * block_repeats
            with (directory / "counts.txt").open("wb") as out:
                for _ in range(cycles // block_repeats):
                    out.write(large)
                out.write(block * (cycles % block_repeats))
                out.write(b"".join(rows[:tail]))
            truth = (base / "truth.tsv").read_bytes()
            (directory / "truth.tsv").write_bytes(truth)
            tail_fixed = sum(row.endswith(b"\t1") for row in truth.splitlines()[1:tail+1])
            meta.update(sites=sites, repeated_panel=repeat_panel, truth_period=repeat_panel,
                        fixed_sites=cycles*meta["fixed_sites"] + tail_fixed)
            (directory / "fixture.json").write_text(json.dumps(meta, indent=2) + "\n")
            return meta
    rng = random.Random(seed)
    panel = []
    patterns = set()
    fixed = 0
    with (directory / "counts.txt").open("w") as counts, (directory / "truth.tsv").open("w") as truth:
        truth.write("site\tancestor\tmajor\tminor\tfixed\n")
        for i in range(sites):
            if repeat_panel and i >= repeat_panel:
                line, anc, major, minor, is_fixed = panel[i % repeat_panel]
            else:
                anc = rng.randrange(4)
                other = rng.choice([b for b in range(4) if b != anc])
                if rng.random() < 0.40:
                    d = 0
                elif rng.random() < 0.4:
                    d = rng.choice([1, n // 2, n - 1])
                else:
                    d = rng.randrange(1, n)
                arr = [0, 0, 0, 0]
                arr[anc] = n - d
                arr[other] = d
                major, minor = sorted(range(4), key=lambda x: -arr[x])[:2]
                is_fixed = d == 0
                root = changed(anc, rng, divergence)
                outer = changed(root, rng, divergence)
                tips = [changed(root, rng, divergence / 2),
                        changed(outer, rng, divergence), changed(outer, rng, divergence)]
                obs = ["0,0,0,0" if rng.random() < missing else ONE_HOT[b]
                       for b in tips[:outgroups]]
                line = "\t".join([",".join(map(str, arr)), *obs])
                if repeat_panel:
                    panel.append((line, anc, major, minor, is_fixed))
            patterns.add(line)
            fixed += is_fixed
            counts.write(line + "\n")
            truth.write(f"{i+1}\t{BASES[anc]}\t{BASES[major]}\t{BASES[minor]}\t{int(is_fixed)}\n")
    meta = dict(sites=sites, chromosomes=n, outgroups=outgroups, seed=seed,
                divergence=divergence, missing=missing, repeated_panel=repeat_panel,
                unique_count_rows=len(patterns), fixed_sites=fixed)
    (directory / "fixture.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory")
    p.add_argument("--sites", type=int, default=512)
    p.add_argument("--chromosomes", type=int, default=20)
    p.add_argument("--outgroups", type=int, choices=[1, 2, 3], default=2)
    p.add_argument("--seed", type=int, default=18437)
    p.add_argument("--divergence", type=float, default=0.15)
    p.add_argument("--missing", type=float, default=0.0)
    p.add_argument("--repeat-panel", type=int, default=0)
    a = p.parse_args()
    generate(a.directory, a.sites, a.chromosomes, a.outgroups, a.seed,
             a.divergence, a.missing, a.repeat_panel)
