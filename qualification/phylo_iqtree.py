#!/usr/bin/env python3
"""Compare all four nucleotide marginals at shared internal nodes with IQ-TREE 2."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

from phylo_fixtures import prepare
from phylo_oracle import model_parameters

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from est_sfs_accel.phylo_likelihood import LikelihoodEngine


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(iqtree, folder):
    prepare(folder, 6, 500, 0, missing=0.12)
    children = [[], [], [], [], [], [], [0, 1], [2, 3], [4, 5], [6, 7], [9, 8]]
    lengths = [.02, .03, .04, .05, .06, .07, .03, .04, .05, .06, 0]
    assert (folder / "tree.nwk").read_text().strip() == (
        "(((T000:0.02,T001:0.03)N001:0.03,(T002:0.04,T003:0.05)N002:0.04)N004:0.06,"
        "(T004:0.06,T005:0.07)N003:0.05)Root;")
    # IQ-TREE suppresses the degree-two root of this reversible tree. Compare its four
    # named shared internal nodes; exhaustive enumeration independently checks root and edges.
    shared = {"N001": 6, "N002": 7, "N003": 8, "N004": 9}
    sequences = (folder / "alignment.fa").read_text().split(">")[1:]
    mask_lookup = {"A": 1, "C": 2, "G": 4, "T": 8, "N": 15}
    masks = np.array([[mask_lookup[c] for c in "".join(x.splitlines()[1:])]
                      for x in sequences], dtype=np.uint8).T
    diversity = np.array([len(set(row) - {0, 15}) for row in masks])
    cases = []
    for model, iq_model in [("JC69", "JC"), ("HKY85", "HKY{2.5}+F{.1,.2,.3,.4}"),
                            ("GTR", "GTR{0.5,2.0,0.8,1.3,1.7}+F{.1,.2,.3,.4}")]:
        prefix = folder / model
        cmd = [str(iqtree), "-s", str(folder / "alignment.fa"), "-te", str(folder / "tree.nwk"),
               "-blfix", "-asr", "-m", iq_model, "-nt", "1", "--prefix", str(prefix), "--redo"]
        start = time.monotonic()
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        elapsed = time.monotonic() - start
        ll = float(re.search(r"Log-likelihood of the tree: ([-.0-9]+)",
                             prefix.with_suffix(".iqtree").read_text())[1])
        pi, rates = model_parameters(model)
        opts = {"model": model, "frequencies": pi}
        if model == "GTR":
            opts["rates"] = rates
        if model == "HKY85":
            opts["kappa"] = 2.5
        eng = LikelihoodEngine(children, lengths, 10, list(range(6)), **opts)
        result = eng.evaluate(masks, nodes=list(shared.values()))
        errors = [[] for _ in range(5)]
        count = 0
        with prefix.with_suffix(".state").open() as handle:
            rows = csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t")
            for row in rows:
                node, site = shared[row["Node"]], int(row["Site"]) - 1
                expected = np.asarray([float(row["p_" + nuc]) for nuc in "ACGT"])
                error = np.abs(expected - result.marginals[node][site])
                errors[diversity[site]].extend(error.tolist())
                count += 1
        max_error = max(max(group) for group in errors if group)
        ll_error = abs(ll - result.log_likelihood.sum())
        # Upstream .state prints 5 decimal places and .iqtree logs 4 places.
        if count != 500 * len(shared) or max_error > 5.01e-6 or ll_error > 5.01e-5:
            raise ValueError((model, count, max_error, ll_error))
        cases.append({"model": model, "iq_model": iq_model, "iqtree_wall_s": elapsed,
                      "node_site_rows": count, "max_abs_probability": max_error,
                      "max_abs_probability_by_observed_base_count": {
                          str(i): max(group) for i, group in enumerate(errors) if group},
                      "iqtree_log_likelihood": ll, "sum_log_likelihood": float(result.log_likelihood.sum()),
                      "abs_log_likelihood_difference": ll_error,
                      "iqtree_state_sha256": digest(prefix.with_suffix(".state"))})
    version = subprocess.check_output([str(iqtree), "-version"], text=True).splitlines()[0]
    return {"iqtree": version, "binary_sha256": digest(iqtree), "tree": (folder / "tree.nwk").read_text().strip(),
            "alignment_sha256": digest(folder / "alignment.fa"),
            "n_sites_by_observed_base_count": {str(i): int((diversity == i).sum()) for i in range(1, 5)},
            "cases": cases}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iqtree", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        report = compare(a.iqtree.resolve(), Path(temp))
    a.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
