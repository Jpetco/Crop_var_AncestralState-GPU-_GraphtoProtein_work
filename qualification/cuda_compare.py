"""Compare two Mini CLI backends with full Parquet readback on a bounded fixture."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pysam

from benchmark import compare_minimal, sha256, version_info
from est_sfs_accel.phylo_native import library_path
from phylo_fixtures import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=("native-cpu", "native-cuda"), default="native-cuda")
    parser.add_argument("--tips", type=int, default=200)
    parser.add_argument("--sites", type=int, default=100000)
    parser.add_argument("--patterns", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--memory-mib", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model", choices=("JC69", "HKY85", "GTR"), default="GTR")
    parser.add_argument("--focal", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(fixture={k: v for k, v in vars(args).items() if k != "output"},
                  environment=version_info(sys.executable), backends={})
    if args.candidate == "native-cuda":
        report["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv"], text=True)
    with TemporaryDirectory(prefix="fastestsfs-cuda-") as tmp:
        work = prepare(Path(tmp), args.tips, args.sites, args.patterns, seed=36591)
        alignment, tree = work / "alignment.fa", work / "tree.nwk"
        pysam.faidx(str(alignment))
        report["inputs"] = {p.name: sha256(p) for p in (alignment, tree)}
        reference = ["--reference-tip", "T000"]
        scope = ["--focal", "T000"] if args.focal else ["--nodes", "all"]
        model = ["--model", args.model]
        if args.model != "JC69":
            model += ["--frequencies", ".31,.19,.21,.29"]
        if args.model == "GTR":
            model += ["--rates", "1,3,.7,1.4,2.3,.9"]
        for label, backend in (("baseline", "native-cpu"), ("candidate", args.candidate)):
            destination = work / f"{label}.parquet"
            command = [sys.executable, "-m", "est_sfs_accel", "phylo", "--alignment", alignment,
                       "--tree", tree, "--output", destination, "--backend", backend,
                       "--batch-size", args.batch_size, "--memory-mib", args.memory_mib,
                       "--threads", args.threads, *model, *reference, *scope]
            command = list(map(str, command))
            stats = work / f"{label}.json"
            log = args.output.with_suffix(f".{label}.log")
            subprocess.run([sys.executable, "-S", Path(__file__).with_name("measure.py"),
                            "--report", stats, "--log", log, "--timeout", "7200", "--", *command],
                           cwd=work, check=True)
            result = json.loads(stats.read_text())
            if result["exit_code"]:
                raise RuntimeError(f"{backend} exited {result['exit_code']}. See {log}")
            kind = "cuda" if backend == "native-cuda" else "cpu"
            report["backends"][label] = dict(**result, argv=command, bytes=destination.stat().st_size,
                                              library_sha256=sha256(library_path(kind)))
        report["parity"] = compare_minimal(work / "baseline.parquet", work / "candidate.parquet",
                                           posterior_tol=2e-11, likelihood_tol=2e-9)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
