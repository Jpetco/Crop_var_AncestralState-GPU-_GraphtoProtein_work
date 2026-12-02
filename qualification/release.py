"""Count first-party code and create a deterministic, checksummed release ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "5453f4d05fd9109dfbe4961f751c00cd499be63e0332e0a53defc31639c95d4f"
CORE = ("native/phylo_kernel.h", "native/phylo_cpu.cc", "native/phylo_cuda.cu")
POPULATION = ("native/build.py", "native/engine.cpp", "native/engine.h")
SHARED = (*CORE, *POPULATION, "est_sfs_accel/phylo_native.py", "native/build_phylo.py", "reference/est-sfs-release-2.04.tar.gz")
BUILD = ("setup.py", "native/build_phylo.py")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_count(root):
    sources = sorted((*root.glob("est_sfs_accel/*.py"), *root.glob("native/*"), root / "setup.py"))
    counts = {p.relative_to(root).as_posix(): len(p.read_bytes().splitlines())
              for p in sources if p.is_file()}
    return dict(runtime=sum(n for p, n in counts.items() if p not in BUILD),
                with_pure_build=sum(counts.values()), core=sum(counts[p] for p in CORE),
                population_fitter=sum(counts[p] for p in POPULATION), files=counts)


def verify_reference(root, reference):
    if sha(reference.read_bytes()) != BASELINE:
        raise ValueError("FastESTSFS Mini 0.4.0 archive hash differs")
    with ZipFile(reference) as archive:
        if any((root / p).read_bytes() != archive.read("FastESTSFS-Mini-0.4.0/" + p) for p in SHARED):
            raise ValueError("A locked FastESTSFS Mini 0.4.0 component changed")


def release(root, output):
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    prefix = f"FastESTSFS-Mini-{version}"
    target = output / (prefix + ".zip")
    directories = {"build", "dist", "__pycache__", ".pytest_cache", "bin"}
    files = {}
    for f in sorted(root.rglob("*")):
        rel = f.relative_to(root)
        if (not f.is_file() or f.is_symlink() or rel.as_posix() == "SHA256SUMS" or
                f.suffix in {".so", ".o", ".pyc", ".zip"} or
                any(p in directories or p.endswith(".egg-info") or p.startswith(".") for p in rel.parts)):
            continue
        files[rel.as_posix()] = f.read_bytes()
    files["SHA256SUMS"] = "".join(f"{sha(data)}  {name}\n" for name, data in files.items()).encode()
    with ZipFile(target, "w") as archive:
        for name, data in files.items():
            member = ZipInfo(f"{prefix}/{name}", (2026, 11, 24, 0, 0, 0))
            member.create_system = 3
            member.external_attr = (0o100755 if name.endswith(".slurm") else 0o100644) << 16
            archive.writestr(member, data, compress_type=ZIP_DEFLATED, compresslevel=7)
    with ZipFile(target) as archive:
        if archive.testzip() or any(sha(archive.read(f"{prefix}/{name}")) != sha(data)
                                    for name, data in files.items()):
            raise ValueError("Release ZIP verification failed")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    verify_reference(ROOT, args.reference)
    print(json.dumps(source_count(ROOT), indent=2))
    if args.output:
        target = release(ROOT, args.output)
        print(sha(target.read_bytes()), target)
