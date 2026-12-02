#include "phylo_kernel.h"

#include <algorithm>
#include <cfloat>
#include <memory>
#include <new>
#ifdef _OPENMP
#include <omp.h>
#endif

using phylo::Id;

// Reversible CTMC transition via uniformization (Jensen 1953 [jensen_1953]).
// Scale to Poisson mean <= 0.5, sum positive terms, then square. Long-double
// intermediates preserve small rates and short edges. JC69 uses its closed form.
extern "C" void phylo_transition_log(int jc, const double* q, const double* pi,
                                 double time, double* result, double* rare_logs) {
  if (jc || time == 0) {
    const double off = -0.25*std::expm1((-4./3.)*time);  // [jukes_cantor_1969]
    for (int i = 0; i < 16; ++i) {
      result[i] = i%5 == 0 ? 1-3*off : off;
      if (rare_logs && i%5 != 0 && time > 0 && off < DBL_MIN)
        rare_logs[i] = std::log(time)-std::log(3.);  // Error from O(time²) is below binary64 resolution.
    }
    return;
  }
  long double rate = 0, step[16], power[16] = {}, p[16] = {};
  for (int i = 0; i < 4; ++i) rate = std::max(rate, -(long double)q[5*i]);
  int squares = std::max(0, int(std::ceil(std::log2(rate)+std::log2((long double)time)+1)));
  long double mean = std::ldexp(rate, -squares) * time;
  long double mass = std::exp(-mean);
  auto multiply = [](const long double* a, const long double* b, long double* out) {
    long double temp[16] = {};
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j)
        for (int k = 0; k < 4; ++k) temp[4*i+j] += a[4*i+k]*b[4*k+j];
    std::copy_n(temp, 16, out);
  };
  for (int i = 0; i < 16; ++i) {
    step[i] = q[i]/rate + (i%5 == 0);
    if (i%5 == 0) { power[i] = 1; p[i] = mass; }
  }
  for (int n = 1; n <= 32; ++n) {
    multiply(power, step, power);
    mass *= mean/n;
    for (int i = 0; i < 16; ++i) p[i] += mass*power[i];
  }
  for (int i = 0; i < squares; ++i) {
    multiply(p, p, p);
    bool stationary = true;
    for (int r = 0; r < 4; ++r) {
      const long double total = p[4*r] + p[4*r+1] + p[4*r+2] + p[4*r+3];
      for (int c = 0; c < 4; ++c) {
        p[4*r+c] /= total;
        stationary &= std::abs(p[4*r+c] - pi[c]) < 1e-16L*pi[c];
      }
    }
    if (stationary) {
      for (int j = 0; j < 16; ++j) result[j] = pi[j%4];
      return;
    }
  }
  for (int i = 0; i < 16; ++i) {
    result[i] = double(p[i]);
    if (rare_logs && result[i] < DBL_MIN) rare_logs[i] = double(std::log(p[i]));
  }
}

extern "C" const char* phylo_cpu(Id n, Id root, Id tips, Id patterns, Id fields, int threads,
                                 const Id* tree, const phylo::Branch* model, const double* prior,
                                 const Id* slots, const unsigned char* masks, double* out) {
  if (!patterns) return nullptr;
#ifdef _OPENMP
  threads = int(std::min<Id>(threads, patterns));
#else
  threads = 1;
#endif
  if (size_t(n) > SIZE_MAX / sizeof(double) / 12 / threads) return "CPU workspace too large";
  std::unique_ptr<double[]> work(new (std::nothrow) double[size_t(n)*12*threads]);
  if (!work) return "Insufficient memory for CPU tree traversal";
#pragma omp parallel for num_threads(threads) schedule(static)
  for (Id p = 0; p < patterns; ++p) {
    double* buf = work.get();
#ifdef _OPENMP
    buf += 12*n*omp_get_thread_num();
#endif
    phylo::infer(n, root, tree, model, prior, slots, masks+p*tips, 1, out+p*fields, 1,
                 buf, buf+4*n, buf+8*n, 1);
  }
  return nullptr;
}
