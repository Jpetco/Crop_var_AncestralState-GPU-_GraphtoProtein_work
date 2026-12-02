"""Build the fixed-tree CPU library and optional native CUDA library."""
import argparse
import os
from pathlib import Path
import subprocess

SOURCE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--no-openmp", action="store_true")
    parser.add_argument("--cuda-arch", default=os.environ.get("FASTESTSFS_CUDA_ARCH", "all-major"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cpu = [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared"]
    if not args.no_openmp:
        cpu.append("-fopenmp")
    subprocess.run([*cpu, SOURCE/"phylo_cpu.cc", "-o", args.output_dir/"phylo_cpu.so"], check=True)
    if args.cuda:
        subprocess.run([os.environ.get("NVCC", "nvcc"), "-std=c++17", "-O3", "--fmad=false",
                        "--cudart=shared", "-Xcompiler=-fPIC", f"-arch={args.cuda_arch}", "--shared", SOURCE/"phylo_cuda.cu",
                        "-o", args.output_dir/"phylo_cuda.so"], check=True)


if __name__ == "__main__":
    main()
