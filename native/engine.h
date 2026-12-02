/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef ESTSFS_ACCEL_ENGINE_H_
#define ESTSFS_ACCEL_ENGINE_H_
#include <stdio.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { kOutgroups = 3, kTreeSlots = 17, kBranches = 6 };
struct data_struct {
  int n, n_major, b_major, b_minor, b_outgroup[kOutgroups];
  double p_anc_major;
  double ptree[kTreeSlots];  /* upstream uses one-based indexing */
};
extern struct data_struct *data;
extern int n_config, n_outgroup, n_alleles, model;
extern double k_est[kBranches], kappa, r6_parm[6];
double compute_p_for_branch(double [4][6], int, int, int, int, double,
                            double *, double [5][6], double [3][6][6]);
void compute_poisson_vec(double, double [4][6], int);
void compute_r6_probs(int, double *, double [5][6], double *, double [3][6][6]);
void accel_load(const char *path, int *site_count, int *bin_sizes);
double accel_branch(double [4][6], double [5][6], double [3][6][6]);
void accel_prepare_sfs(void);
double accel_sfs(int bin, double prior, int apply_prior);
void accel_output(FILE *out, int nsites);
void accel_validate_args(int argc, char **argv);
void accel_stats(void);
void accel_iteration(int is_sfs);
void accel_eval(int is_sfs);
void accel_stop(int is_sfs, int converged, int capped);
#ifdef __cplusplus
}
#endif
#endif
