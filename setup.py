"""Compile the pinned population fitter and native fixed-tree libraries."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
UPSTREAM = "est-sfs-release-2.04"
SHA256 = "27cb250a981eb7bab3b1b795eda86de00a364716ec95516fa01978a6007e797d"


class PlatformDistribution(Distribution):
    def has_ext_modules(self):
        return True


class BuildPackage(build_py):
    def run(self):
        super().run()
        archive = ROOT / "reference" / (UPSTREAM + ".tar.gz")
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
            raise RuntimeError("EST-SFS source archive checksum mismatch")
        target = Path(self.build_lib).resolve() / "est_sfs_accel" / "bin"
        target.mkdir(parents=True, exist_ok=True)
        setting = os.environ.get("FASTESTSFS_NO_OPENMP")
        omp = ["--no-openmp"] if setting == "1" or (sys.platform == "darwin" and setting != "0") else []
        with TemporaryDirectory() as tmp, tarfile.open(archive) as tar:
            source = Path(tmp)
            for name in ("est-sfs.c", "routine-library.c", "routine-library.h"):
                (source / name).write_bytes(tar.extractfile(f"{UPSTREAM}/{name}").read())
            subprocess.run([sys.executable, ROOT / "native/build.py", "--source", source,
                            "--output", target / "est-sfs-accel", *omp], check=True)
        cuda = ["--cuda"] if os.environ.get("FASTESTSFS_BUILD_CUDA") == "1" else []
        if not cuda:
            (target / "phylo_cuda.so").unlink(missing_ok=True)
        subprocess.run([sys.executable, ROOT / "native/build_phylo.py", "--output-dir", target,
                        *omp, *cuda], check=True)


setup(distclass=PlatformDistribution, cmdclass={"build_py": BuildPackage})
