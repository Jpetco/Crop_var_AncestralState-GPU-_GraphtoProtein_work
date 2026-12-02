"""Run the validated EST-SFS fitter on a prepared count file."""

import ctypes
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

MODELS = {"JC": 0, "K2": 1, "R6": 2}


def add_parser(subparsers):
    parser = subparsers.add_parser("infer", help="fit original-format EST-SFS counts on CPU")
    parser.add_argument("--input", "--counts", type=Path, required=True)
    parser.add_argument("--n-outgroups", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--model", type=str.upper, choices=MODELS, default="JC")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--nrandom", type=int, help="random restarts (0 for fixed initialization)")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, required=True)


def _publish(source, target):
    """Atomically publish all files without overwriting a racing directory."""
    libc = ctypes.CDLL(None, use_errno=True)
    old, new = os.fsencode(source), os.fsencode(target)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        status = libc.renameat2(-100, old, -100, new, 1)  # AT_FDCWD, RENAME_NOREPLACE
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        status = libc.renamex_np(old, new, 4)  # RENAME_EXCL
    else:
        raise RuntimeError("Atomic population output requires renameat2 on Linux or renamex_np on macOS")
    if status != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), target)


def _identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _summary(out, model, groups, nrandom):
    """Cross-check site counts, fitted parameters and restart likelihoods."""
    spectrum = list(map(float, (out / "sfs.txt").read_text().split(",")))
    sites = json.loads((out / "native-metrics.json").read_text())["sites"]
    if not 1 < len(spectrum) <= 10000 or not all(math.isfinite(x) and x >= 0 for x in spectrum):
        raise ValueError("Invalid fitted spectrum")
    if sites < 1 or not math.isclose(math.fsum(spectrum), sites, abs_tol=len(spectrum) * 1e-6):
        raise ValueError("Fitted spectrum total differs from the site count")
    header, fitted = {}, {}
    with (out / "probabilities.txt").open("rb") as source:
        for line in source:
            fields = line.split()
            if fields[:2] == [b"0", b"Site"]:
                break
            if len(fields) < 3 or fields[0] != b"0":
                raise ValueError("Malformed EST-SFS posterior header")
            tag = fields[1]
            header[tag] = fields[2:]
            if tag.startswith(b"r6["):  # Repeated triples: 0 r6[i] value.
                fitted.update(zip(fields[1::3], fields[2::3], strict=True))
        else:
            raise ValueError("Missing EST-SFS posterior header")
        rows = 0
        for rows, line in enumerate(source, 1):
            if int(line.split(b" ", 1)[0]) != rows:
                raise ValueError(f"Unexpected native site index at row {rows}")
    if rows != sites or int(header[b"sites"][0]) != sites or int(header[b"model"][0]) != MODELS[model]:
        raise ValueError("EST-SFS header, native metrics, or posterior rows disagree")
    rates = header[b"Rates:"]
    if len(rates) != 2 * (2 * groups - 1):
        raise ValueError("Wrong number of fitted branches")
    fitted.update(zip(rates[::2], rates[1::2], strict=True))
    if model == "K2":
        fitted[b"kappa"] = header[b"kappa"][0]
    parameters = {name.decode("ascii"): float(value) for name, value in fitted.items()}
    if model == "R6" and not all(f"r6[{i}]" in parameters for i in range(6)):
        raise ValueError("Missing fitted R6 exchangeabilities")
    starts = list(map(float, header[b"ML-random-starts"]))
    ml = float(header[b"ML"][0])
    if (len(starts) != max(nrandom, 1) or not all(map(math.isfinite, [ml, *starts, *parameters.values()]))
            or max(starts) <= -999999999):
        raise ValueError("Nonfinite, incomplete or invalid-parameter EST-SFS fit")
    return {"sites": sites, "n_called": len(spectrum) - 1, "reported_ml": ml,
            "best_restart_ml": max(starts), "restart_ml": starts, "parameters": parameters}


def run(args):
    nrandom = args.nrandom if args.nrandom is not None else (10 if args.model == "R6" else 1)
    if not (0 <= nrandom <= 1000 and 0 < args.seed <= 4294967295 and 1 <= args.threads <= 2**31 - 1):
        raise ValueError("Use 0..1000 restarts, a seed in 1..4294967295 and a positive 32-bit thread count")
    shipped = Path(__file__).parent / "bin" / "est-sfs-accel"
    engine = Path(os.environ.get("FASTESTSFS_ENGINE") or shipped).resolve()
    if not engine.is_file() or not os.access(engine, os.X_OK):
        raise ValueError("Native population fitter missing. Install FastESTSFS or set FASTESTSFS_ENGINE")
    counts, target = args.input.resolve(strict=True), args.out_dir.absolute()
    if not counts.is_file() or not counts.stat().st_size:
        raise ValueError("Input must be a nonempty regular count file")
    if os.path.lexists(target):
        raise FileExistsError(f"Choose a new output directory: {target}")
    before = _identity(counts)
    target.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE",
               OMP_MAX_ACTIVE_LEVELS="1", GSL_RNG_TYPE="mt19937",
               ESTSFS_MULTIALLELIC="reject", ESTSFS_TEAM_POLICY="adaptive", ESTSFS_METRICS="native-metrics.json")
    env.pop("ESTSFS_CUDA_LIBRARY", None)
    with TemporaryDirectory(dir=target.parent, prefix=".fastestsfs-") as temporary:
        out = Path(temporary)
        (out / "counts.input").symlink_to(counts)
        (out / "config.txt").write_text(
            f"n_outgroup {args.n_outgroups}\nmodel {MODELS[args.model]}\nnrandom {nrandom}\n")
        (out / "seed.txt").write_text(f"{args.seed}\n")
        command = [engine, "config.txt", "counts.input", "seed.txt", "sfs.txt", "probabilities.txt"]
        start = time.monotonic()
        with (out / "engine.log").open("w+b") as log:
            fit = subprocess.run(command, cwd=out, env=env, check=False, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT)
            if fit.returncode:
                log.seek(max(0, log.tell() - 4096))
                raise ValueError(f"Native inference exited {fit.returncode}. {log.read().decode(errors='replace')}")
        elapsed = time.monotonic() - start
        summary = _summary(out, args.model, args.n_outgroups, nrandom)
        if _identity(counts) != before:
            raise ValueError("Count input changed during inference")
        (out / "counts.input").unlink()
        summary.update(model=args.model, n_outgroup=args.n_outgroups, seed=args.seed, nrandom=nrandom,
                       threads=args.threads, gsl_rng="mt19937", engine_seconds=elapsed)
        (out / "fit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        _publish(out, target)
