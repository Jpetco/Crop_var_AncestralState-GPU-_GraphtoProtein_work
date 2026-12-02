#!/usr/bin/env python3
"""Build the CPU frontend and the exact upstream GSL/substitution routines."""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
HASHES = {
    "est-sfs.c": "6daf279855b6ffc6fb3be1783b63658a191fee49d243e52e08f67cf6e88a23de",
    "routine-library.c": "d645cb2b2445db2feee3b93f0c6f787a4895f6455ee0d265f9e3efcb922b98ae",
    "routine-library.h": "20c92a0f3dec09ca184596b4b18d387c1086fd503489737d3c3bb0b54fbf45f6",
}


def between(source, begin, end, replacement, start=0):
    left = source.index(begin, start)
    right = source.index(end, left + len(begin))
    return source[:left] + replacement + source[right:]


# [estsfs_204] supplies the native substitution and simplex routines for [keightley_jackson_2018].
def adapt(source, compression_only):
    """Retain upstream parameter updates, restart selection, optimizer and output headers."""
    source = between(source, "struct data_struct\n", "int n_disagree",
                     '#include "engine.h"\nstruct data_struct *data;\n\n')
    source = source.replace("#define max_n_tree 100", "#define max_n_tree 17")
    source = source.replace('fscanf(fptr, "%s %d"', 'fscanf(fptr, "%99s %d"')
    source = source.replace('fscanf(fptr, "%s %lf"', 'fscanf(fptr, "%99s %lf"')
    source = source.replace('   n_branch = 2*(*n_outgroup) - 1;',
                            '   if (*n_outgroup < 1 || *n_outgroup > 3) '
                            'gabort("Invalid outgroup count", *n_outgroup);\n'
                            '   n_branch = 2*(*n_outgroup) - 1;')
    source = source.replace("void main(int argc", "int main(int argc")
    source = between(source, "   for (i=0; i<max_config;", "//   printf(\x22argc",
                     "   accel_validate_args(argc, argv);\n")
    source = between(source, "   fptr = openforreadsilent(data_file);", "   if (verbose)",
                     "   accel_load(data_file, &nsites, totsites);\n")
    source = source.replace('   fptr = openforreadsilent(data_file);\n   n_config = 0;',
                            '   if (fclose(outfile_ptr)) gabort("SFS write failed", 0);')
    source = between(source, "   sind = 0;", "   writeseed(seedfile);",
                     '   accel_output(outfile_ptr, nsites);\n'
                     '   if (fclose(outfile_ptr)) gabort("Posterior write failed", 0);\n'
                     '   accel_stats();\n')
    source = source.replace("      iter++;", "      iter++;\n      accel_iteration(0);", 1)
    source = source.replace("         iter++;", "         iter++;\n         accel_iteration(1);")
    source = source.replace("   sfs_p = gsl_vector_get(v, 0);",
                            "   accel_eval(1);\n   sfs_p = gsl_vector_get(v, 0);")
    i = source.index("   n_branch = 2*n_outgroup - 1;", source.index(
        "double compute_log_likelihood_wrt_k_kappa_rate6_gsl("))
    source = source[:i] + "   accel_eval(0);\n" + source[i:]
    # Observe the GSL status exactly where upstream exits each loop.
    ending = "while (status == GSL_CONTINUE && iter < nevals);"
    source = source.replace(ending, ending + "\n   accel_stop(0, status == GSL_SUCCESS, "
                            "status == GSL_CONTINUE && iter >= (size_t)nevals);", 1)
    last = source.rindex(ending) + len(ending)
    source = source[:last] + ("\n      accel_stop(1, status == GSL_SUCCESS, "
                             "status == GSL_CONTINUE && iter >= (size_t)nevals);") + source[last:]
    source = source.replace('   printf("Overall ML', '   for (i=0; i<reps_with_random_start; i++) '
                            'if (!isfinite(random_start_ml[i]) || random_start_ml[i] <= infty) '
                            'gabort("Nonfinite likelihood or optimizer penalty boundary at returned restart", i+1);\n'
                            '   printf("Overall ML')
    source = source.replace('   outfile_ptr = openforwritesilent(output_file, "w");',
                            '   for (i=0; i<=n_alleles; i++) if (!isfinite(sfs[i]) || sfs[i] < 0.0) '
                            'gabort("Invalid fitted spectrum at bin", i);\n'
                            '   outfile_ptr = openforwritesilent(output_file, "w");')
    source = source.replace("      sfs_p_est = gsl_vector_get(s->x, 0);",
                            '      if (totsites[ind1] && (!isfinite(s->fval) || s->fval >= -infty)) '
                            'gabort("Invalid SFS objective or penalty boundary in bin", ind1);\n'
                            '      sfs_p_est = gsl_vector_get(s->x, 0);')
    if compression_only:
        return source
    i = source.index("double compute_log_likelihood_wrt_k_kappa_rate6_gsl(")
    source = between(source, "   n_tree = pow(4, n_outgroup - 1);",
                     "   for (i=0; i<n_branch; i++)", 
                     "   tot_log_l = accel_branch(poiss_p, poiss_p_r6, r6_p);\n", i)
    i = source.index("double compute_log_likelihood_wrt_sfs_p_gsl(")
    source = between(source, "   for (i=0; i<2*n_outgroup - 1; i++)",
                     "   return(-log_l);", "   log_l = accel_sfs(ind1, sfs_p, 0);\n", i)
    source = source.replace("   trace_flag = 0;", "   accel_prepare_sfs();\n   trace_flag = 0;")
    i = source.index("// Now recalculate the Ancestral")
    source = between(source, "      for (j=0; j<2*n_outgroup - 1; j++)", "      i--;",
                     "      accel_sfs(ind1, sfs_p_est_vec[ind1], 1);\n", i)
    return source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True, help="unpacked upstream 2.04 directory")
    p.add_argument("--output", type=Path, default=Path("build/est-sfs-accel"))
    p.add_argument("--compression-only", action="store_true", help="I/O ablation, upstream likelihood loops")
    p.add_argument("--no-openmp", action="store_true", help="portable single-threaded build")
    args = p.parse_args()
    for name, digest in HASHES.items():
        path = args.source / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            p.error(f"source checksum mismatch for {name}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cc = shlex.split(os.getenv("CC", "cc"))
    cxx = shlex.split(os.getenv("CXX", "c++"))
    flags = ["-O3", "-fno-fast-math", "-ffp-contract=off", "-I", str(HERE), "-I", str(args.source)]
    flags.extend(shlex.split(os.getenv("CPPFLAGS", "")))
    omp = [] if args.no_openmp else ["-fopenmp"]
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        tmp = Path(tmp)
        main_c = tmp / "driver.c"
        main_c.write_text(adapt((args.source / "est-sfs.c").read_text(), args.compression_only))
        helpers = tmp / "helpers.c"
        helpers.write_text((args.source / "routine-library.c").read_text().replace("exit(0);", "exit(1);")
                           .replace('   fprintf(seedfileptr, "%lu', '   if (!seedfileptr) '
                                    'gabort("seed write failed", 0);\n   fprintf(seedfileptr, "%lu'))
        objects = []
        for src in (main_c, helpers, HERE / "engine.cpp"):
            obj = tmp / (src.stem + ".o")
            cpp = src.suffix == ".cpp"
            compiler = cxx if cpp else cc
            options = ["-std=c++17", *omp] if cpp else ["-std=gnu11"]
            if args.compression_only:
                options.append("-DESTSFS_HASH_ONLY")
            subprocess.run([*compiler, *flags, *options, "-c", src, "-o", obj], check=True)
            objects.append(obj)
        exe = tmp / "binary"
        subprocess.run([*cxx, *objects, *omp, *shlex.split(os.getenv("LDFLAGS", "")),
                        "-lgsl", "-lgslcblas", "-lm", "-ldl", "-o", exe], check=True)
        os.replace(exe, args.output)


if __name__ == "__main__":
    main()
