#!/usr/bin/env python3
"""Check missingness handling against a reference with only the lookup defect fixed."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from fixtures import generate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--cpu", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    original = (a.source / "est-sfs.c").read_bytes()
    if hashlib.sha256(original).hexdigest() != "6daf279855b6ffc6fb3be1783b63658a191fee49d243e52e08f67cf6e88a23de":
        p.error("expected original EST-SFS 2.04")
    before = "if (outgroup[bo][j] == 0)"
    after = ("if (bo < 0 ? (outgroup[0][j] || outgroup[1][j] || "
             "outgroup[2][j] || outgroup[3][j]) : outgroup[bo][j] == 0)")
    code = original.decode()
    assert code.count(before) == 1
    result = []
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        src = t / "lookup.c"
        src.write_text(code.replace(before, after))
        oracle = t / "fixed-lookup"
        subprocess.run([*shlex.split(os.getenv("CC","cc")), "-O3", "-ffp-contract=off",
                        "-I", a.source, *shlex.split(os.getenv("CPPFLAGS","")), src,
                        a.source / "routine-library.c", *shlex.split(os.getenv("LDFLAGS","")),
                        "-lm", "-lgsl", "-lgslcblas", "-o", oracle], check=True)
        for g in (1,2,3):
            data = t / f"g{g}"
            meta = generate(data, 512, 12, g, missing=.18)
            for model in range(3):
                config = t / "config"
                config.write_text(f"n_outgroup {g}\nmodel {model}\nnrandom 0\n")
                records = []
                for label, exe in (("lookup", oracle), ("cpu", a.cpu.resolve())):
                    seed, sfs, post = (t / (label+s) for s in (".seed",".sfs",".post"))
                    seed.write_text("12345\n")
                    with (t / (label+".log")).open("w") as log:
                        subprocess.run([exe, config, data/"counts.txt", seed, sfs, post],
                                       stdout=log, stderr=log, check=True,
                                       env={**os.environ, "OMP_NUM_THREADS":"1"})
                    records.append([hashlib.sha256(sfs.read_bytes()).hexdigest(),
                                    hashlib.sha256(post.read_bytes().split(b"\n",1)[1]).hexdigest()])
                result.append(dict(model=model,outgroups=g,fixture=meta,
                                   oracle_sfs_post_sha256=records[0], candidate_sfs_post_sha256=records[1],
                                   equal=records[0]==records[1],
                                   oracle_binary_sha256=hashlib.sha256(oracle.read_bytes()).hexdigest(),
                                   cpu_binary_sha256=hashlib.sha256(a.cpu.read_bytes()).hexdigest()))
    a.report.write_text(json.dumps(result,indent=2)+"\n")
    return int(not all(row["equal"] for row in result))


if __name__ == "__main__":
    raise SystemExit(main())
