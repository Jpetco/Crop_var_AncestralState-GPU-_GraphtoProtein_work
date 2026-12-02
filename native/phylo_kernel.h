// Fixed-tree four-state inference. State-major storage on CUDA coalesces reads
// by adjacent pattern threads. The same arithmetic uses contiguous states on CPU.
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define PHYLO_INLINE __device__ __forceinline__
#else
#define PHYLO_INLINE inline
#endif

namespace phylo {
using Id = int64_t;
struct Branch {
  double transition[16], log_transition[16], leaf[16][4], sparse;
};

// Max-shifted log-sum-exp, Blanchard, Higham & Higham (2021)
// [blanchard_higham_higham_2021]. Softmax below uses the same scaling.
PHYLO_INLINE double logsum(const double v[4]) {
  const double m = fmax(fmax(v[0], v[1]), fmax(v[2], v[3]));
  if (m == -INFINITY) return m;
  return m + log(exp(v[0]-m) + exp(v[1]-m) + exp(v[2]-m) + exp(v[3]-m));
}

PHYLO_INLINE void normalize(double* v, int count) {
  double m = -INFINITY, total = 0;
  for (int i = 0; i < count; ++i) m = fmax(m, v[i]);
  for (int i = 0; i < count; ++i) total += (v[i] = exp(v[i] - m));
  for (int i = 0; i < count; ++i) v[i] /= total;  // All impossible => NaN.
}

// Sum over the child state (inside pass) or the parent state (outside pass).
// Strict log-space handles singular transitions and subnormal probabilities.
template<bool Down>
PHYLO_INLINE void transport(const Branch& b, const double v[4], double* dst, Id stride) {
  const double peak = fmax(fmax(v[0], v[1]), fmax(v[2], v[3]));
  double weight[4];
  if (!b.sparse && peak != -INFINITY)
    for (int j = 0; j < 4; ++j) weight[j] = exp(v[j]-peak);
  for (int i = 0; i < 4; ++i) {
    double terms[4], sum = 0;
    for (int j = 0; j < 4; ++j) {
      const int cell = Down ? 4*j+i : 4*i+j;
      if (b.sparse) terms[j] = v[j] + b.log_transition[cell];
      else if (peak != -INFINITY) sum += weight[j] * b.transition[cell];
    }
    dst[i*stride] = b.sparse ? logsum(terms) : log(sum) + peak;
  }
}

// Felsenstein (1981), eqs. 4–5 [felsenstein_1981]. For a rooted tree, use
// sum-product outside messages [kschischang_frey_loeliger_2001] to obtain
// conditional marginal ancestral states [yang_kumar_nei_1995] and edge joints.
PHYLO_INLINE void infer(Id nodes, Id root, const Id* tree, const Branch* model,
                        const double* prior, const Id* slot, const unsigned char* mask,
                        Id mask_stride, double* output, Id output_stride,
                        double* inside, double* message, double* outside, Id stride) {
  const Id* order = tree;
  const Id* offset = order + nodes;
  const Id* children = offset + nodes + 1;
  const Id* tip = children + nodes - 1;
  bool observed = false;
  for (Id i = 0; i < nodes; ++i) {
    const Id v = order[i], base = 4*v*stride;
    double value[4] = {};
    if (tip[v] >= 0) {
      const int m = mask[tip[v]*mask_stride];
      observed |= m != 0 && m != 15;
      for (int a = 0; a < 4; ++a) {
        value[a] = (!m || (m & (1 << a))) ? 0.0 : -INFINITY;
        message[base+a*stride] = model[v].leaf[m][a];
      }
    } else {
      for (Id k = offset[v]; k < offset[v+1]; ++k)
        for (int a = 0; a < 4; ++a) value[a] += message[(4*children[k]+a)*stride];
      if (v != root) transport<false>(model[v], value, message+base, stride);
    }
    for (int a = 0; a < 4; ++a) inside[base+a*stride] = value[a];
    if (v == root) {
      for (int a = 0; a < 4; ++a) value[a] += prior[a];
      output[0] = observed ? logsum(value) : 0.0;
    }
  }
  for (Id i = nodes; i-- > 0;) {
    const Id v = order[i];
    if (!slot[4*v+3]) continue;
    double prefix[4], suffix[4] = {};
    for (int a = 0; a < 4; ++a)
      prefix[a] = v == root ? prior[a] : outside[(4*v+a)*stride];
    if (slot[4*v] >= 0) {
      double w[4];
      for (int a = 0; a < 4; ++a) w[a] = prefix[a] + inside[(4*v+a)*stride];
      normalize(w, 4);
      for (int a = 0; a < 4; ++a) output[(slot[4*v]+a)*output_stride] = w[a];
    }
    if (slot[4*v+3] == 1) continue;
    for (Id k = offset[v]; k < offset[v+1]; ++k) {
      const Id c = children[k];
      for (int a = 0; a < 4; ++a) {
        if (slot[4*c+3]) outside[(4*c+a)*stride] = prefix[a];
        prefix[a] += message[(4*c+a)*stride];
      }
    }
    for (Id k = offset[v+1]; k-- > offset[v];) {
      const Id c = children[k];
      if (slot[4*c+3]) {
        double excluded[4];
        for (int a = 0; a < 4; ++a) excluded[a] = outside[(4*c+a)*stride] + suffix[a];
        const Id diff = slot[4*c+1], joint = slot[4*c+2];
        if (diff >= 0 || joint >= 0) {
          double w[16], change = 0;
          for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
              w[4*a+b] = excluded[a] + model[c].log_transition[4*a+b] + inside[(4*c+b)*stride];
          normalize(w, 16);
          for (int j = 0; j < 16; ++j) {
            if (j/4 != j%4) change += w[j];
            if (joint >= 0) output[(joint+j)*output_stride] = w[j];
          }
          if (diff >= 0) output[diff*output_stride] = change;
        }
        transport<true>(model[c], excluded, outside+4*c*stride, stride);
      }
      for (int a = 0; a < 4; ++a) suffix[a] += message[(4*c+a)*stride];
    }
  }
}
}  // namespace phylo
