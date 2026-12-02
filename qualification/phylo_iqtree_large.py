#!/usr/bin/env python3
"""External IQ-TREE fixed-tree ASR check for arbitrary tip counts and all shared internal nodes."""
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

from measure import measure
from phylo_fixtures import prepare
ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0,str(ROOT))
from est_sfs_accel.phylo_input import read_tree
from est_sfs_accel.phylo_likelihood import LikelihoodEngine
from est_sfs_accel.phylo_native import library_path


def signature(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(args, path):
    src=prepare(path,args.tips,1024,0)
    tree=read_tree(src/"tree.nwk")
    opts=[str(args.iqtree.resolve()), "-s",src/"alignment.fa","-te",src/"tree.nwk",
          "-blfix","-asr","-m","JC","-seed",str(args.seed),"-nt",1,"--prefix",src/"iq","--redo"]
    met=measure(opts,src/"iq-stdout.log",600,{"OPENBLAS_NUM_THREADS":"1"})
    if met["exit_code"]:
        raise ValueError((src/"iq-stdout.log").read_text()[-2048:])
    seq={}
    for part in (src/"alignment.fa").read_text().split(">")[1:]:
        header,*lines=part.splitlines()
        seq[header]="".join(lines)
    tip_mask={"A":1,"C":2,"G":4,"T":8,"N":15}
    masks=np.asarray([[tip_mask[v] for v in seq[tree.ids[t]]] for t in tree.tips],np.uint8).T
    start=time.perf_counter()
    eng=LikelihoodEngine(tree.children,tree.length,tree.root,tree.tips,backend=args.backend)
    nodes=[i for i,kids in enumerate(tree.children) if kids and i!=tree.root]
    result=eng.evaluate(masks,nodes=nodes)
    kernel_elapsed=time.perf_counter()-start
    ll=float(re.search(r"Log-likelihood of the tree: ([-.0-9]+)",(src/"iq.iqtree").read_text())[1])
    count=0; maximum=0.
    seen=np.zeros((len(tree.ids),len(masks)),bool)
    with (src/"iq.state").open() as f:
        for row in csv.DictReader((x for x in f if not x.startswith("#")),delimiter="\t"):
            nid=tree.index[row["Node"]]
            site=int(row["Site"])-1
            if nid not in result.marginals or not 0 <= site < len(masks) or seen[nid,site]:
                raise ValueError("Unexpected shared internal node or duplicate/out-of-range site")
            seen[nid,site]=True
            expected=[float(row["p_"+b]) for b in "ACGT"]
            error=np.abs(result.marginals[nid][int(row["Site"])-1]-expected).max()
            maximum=max(maximum,float(error))
            count+=1
    delta=abs(ll-result.log_likelihood.sum())
    if count!=len(nodes)*len(masks) or maximum>5.01e-6 or delta>5.01e-5:
        raise ValueError((count,maximum,delta))
    return {"backend":eng.backend,"input_seed":36591,"iqtree_seed":args.seed,"iqtree_command":list(map(str,opts)),"program_argv":sys.argv,
            "iqtree_version":subprocess.check_output([str(args.iqtree.resolve()), "--version"], text=True).splitlines()[0],
            "native_cpu_sha256":signature(library_path("cpu")),"nucleotide_probability_cells":4*count,
            "shared_node_coverage_complete":bool(seen[nodes,:].all()),"tips":args.tips,"sites":1024,"model":"JC69","shared_nodes":len(nodes),"node_site_rows":count,
            "tree_sha256":signature(src/"tree.nwk"),"alignment_sha256":signature(src/"alignment.fa"),
            "iqtree_binary_sha256":signature(args.iqtree),"iqtree_pipeline":met,
            "fastestsfs_likelihood_kernel_only_s":kernel_elapsed,"max_abs_node_probability":maximum,
            "iqtree_log_likelihood":ll,"sum_log_likelihood":float(result.log_likelihood.sum()),
            "abs_log_likelihood_difference":float(delta),
            "iqtree_state_bytes":(src/"iq.state").stat().st_size}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=19181)
    p.add_argument("--backend",choices=("native-cpu","native-cuda"),default="native-cpu")
    p.add_argument("--tips",default=500,type=int)
    p.add_argument("--iqtree",required=True,type=Path)
    p.add_argument("--report",required=True,type=Path)
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result=check(a,Path(tmp))
    a.report.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
