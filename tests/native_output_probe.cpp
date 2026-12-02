// SPDX-License-Identifier: GPL-3.0-or-later
// Inject invalid internal values just before site expansion, using the real engine.
#include "engine.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
struct data_struct *data;
int n_config = 0, n_outgroup = 1, n_alleles = 0, model = 0;
double k_est[kBranches] = {}, kappa = 0, r6_parm[6] = {};
// This probe uses only input/output. No substitution calculations are needed.
double compute_p_for_branch(double[4][6], int, int, int, int, double,
                            double*, double[5][6], double[3][6][6]) { std::abort(); }
void compute_poisson_vec(double, double[4][6], int) { std::abort(); }
void compute_r6_probs(int, double*, double[5][6], double*, double[3][6][6]) { std::abort(); }

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  int sites = 0, bins[10001] = {};
  bool signed_zero = std::strcmp(argv[2], "signed-zero") == 0;
  if (signed_zero) n_outgroup = 2;
  accel_load(argv[1], &sites, bins);
  if (signed_zero) {
    if (n_config != 2) return 3;
    for (int i = 0; i < n_config; ++i) {
      data[i].p_anc_major = 0.75;
      data[i].ptree[1] = 1.0;
    }
    data[1].ptree[2] = -0.0;
    accel_output(stdout, sites);
    return 0;
  }
  data[0].p_anc_major = 0.5;
  data[0].ptree[1] = 0.1;
  if (std::strcmp(argv[2], "nonfinite-p") == 0) data[0].p_anc_major = NAN;
  if (std::strcmp(argv[2], "negative-term") == 0) data[0].ptree[1] = -0.1;
  if (std::strcmp(argv[2], "nonfinite-term") == 0) data[0].ptree[1] = INFINITY;
  if (std::strcmp(argv[2], "zero-total") == 0) data[0].ptree[1] = 0;
  if (std::strcmp(argv[2], "invalid-code") == 0) n_config = 0;
  accel_output(stdout, sites);
}
