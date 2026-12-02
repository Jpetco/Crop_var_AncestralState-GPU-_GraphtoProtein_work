// SPDX-License-Identifier: GPL-3.0-or-later
// EST-SFS 2.04 acceleration. See docs/native.md for exactness and input contracts.
#include "engine.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
using States = std::array<int, 4>;
using Terms = std::array<double, 16>;
using GpuTerms = int (*)(int, int, const int (*)[4], const double (*)[5][5], double (*)[16]);
struct Profile {
  int major, minor;
  bool fixed;
  double log_prob;
};
struct SiteConfig {
  int profile;
};
std::vector<data_struct> patterns;
std::vector<SiteConfig> configs;
std::vector<States> states;
std::vector<Terms> trees;
std::vector<double> totals;
std::vector<Profile> profiles;
std::vector<std::vector<int>> bins;
std::vector<int> observed_bins;
std::vector<double> bin_sums;
int tree_team = 1, bin_team = 1;
int actual_tree_team = 1, actual_bin_team = 1;
FILE *site_ids = nullptr;
int tree_count, threads = 1;
double load_seconds, branch_seconds, sfs_seconds, output_seconds;
long long calls[2] = {}, iterations[2] = {};
int sites_read = 0, cached_rows = 0;
// For each objective count converged, iteration-limit and error exits.
long long exits[2][3] = {};
bool legacy_multiallelic = false;
GpuTerms gpu_terms = nullptr;

[[noreturn]] void fail(const std::string& message) {
  std::fprintf(stderr, "est-sfs-accel: %s\n", message.c_str());
  std::exit(EXIT_FAILURE);
}

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

class SiteParser {
 public:
  SiteParser(const std::string& row, int number) : row_(row), number_(number) {}

  int counts(std::array<int, 4>* result) {
    spaces();
    int total = 0;
    for (int i = 0; i < 4; ++i) {
      int value;
      auto parsed = std::from_chars(row_.data() + pos_, row_.data() + row_.size(), value);
      if (parsed.ec != std::errc() || value < 0 || value >= 10000) bad("invalid nucleotide count");
      pos_ = parsed.ptr - row_.data();
      if (i < 3 && (pos_ == row_.size() || row_[pos_++] != ',')) bad("expected a comma");
      total += value;
      (*result)[i] = value;
    }
    if (pos_ < row_.size() && !space(row_[pos_])) bad("expected a column separator");
    return total;
  }
  bool done() {
    spaces();
    return pos_ == row_.size();
  }
  [[noreturn]] void bad(const char* message) {
    fail("count file line " + std::to_string(number_) + ": " + message);
  }

 private:
  static bool space(char c) { return c == ' ' || c == '\t' || c == '\r'; }
  void spaces() { while (pos_ < row_.size() && space(row_[pos_])) ++pos_; }
  const std::string& row_;
  size_t pos_ = 0;
  int number_;
};

FILE* open_spool() {
  const char* tmp = std::getenv("TMPDIR");
  std::string name = std::string(tmp && *tmp ? tmp : "/tmp") + "/est-sfs-sites-XXXXXX";
  int fd = mkstemp(name.data());
  if (fd < 0) fail("creating site-index spool: " + std::string(std::strerror(errno)));
  if (unlink(name.data()) < 0) fail("cannot unlink private spool");
  FILE* fp = fdopen(fd, "w+b");
  if (!fp) fail("cannot open site-index spool");
  return fp;
}

int signature(int base, const data_struct& pattern, std::array<int, 500>* lookup) {
  States entry = {base + 1, 0, 0, 0};
  int key = base;
  for (int j = 0; j < n_outgroup; ++j) {
    entry[j + 1] = pattern.b_outgroup[j] + 1;
    key = 5 * key + entry[j + 1];
  }
  int& index = (*lookup)[key];
  if (index == -1) {
    index = static_cast<int>(states.size());
    states.push_back(entry);
  }
  return index;
}

// Equal configurations share the site factor in [keightley_jackson_2018], eqs. 1–3, within each count class.
void index_patterns() {
  std::array<int, 500> lookup;
  lookup.fill(-1);
  bins.resize(n_alleles + 1);
  std::unordered_map<int, int> profile_index;
  for (int i = 0; i < n_config; ++i) {
    const auto& item = data[i];
    int a = signature(item.b_major, item, &lookup);
    int b = signature(item.b_minor, item, &lookup);
    bool fixed = item.n_major == n_alleles;
    int key = (a * 500 + b) * 2 + fixed;
    auto result = profile_index.try_emplace(key, static_cast<int>(profiles.size()));
    if (result.second) profiles.push_back({a, b, fixed, 0.0});
    configs.push_back({result.first->second});
    bins[item.n_major].push_back(i);
  }
  // Match upstream grouping exactly: fixed observations first, then ascending bins.
  if (!bins[n_alleles].empty()) observed_bins.push_back(n_alleles);
  for (int i = 1; i < n_alleles; ++i)
    if (!bins[i].empty()) observed_bins.push_back(i);
  trees.resize(states.size());
  totals.resize(states.size());
  bin_sums.resize(observed_bins.size());
  // A fully typed three-outgroup species has at most 256 root signatures.
  // Forking a team at each simplex callback costs more than these small loops.
  if (tree_count == 16 && states.size() >= 384) tree_team = std::min(threads, 2);
  if (n_config >= 8192 && observed_bins.size() >= 8) bin_team = std::min(threads, 4);
  const char* schedule = std::getenv("ESTSFS_TEAM_POLICY");
  if (schedule && *schedule && std::string_view(schedule) != "adaptive") {
    if (std::string_view(schedule) != "uncapped") fail("invalid ESTSFS_TEAM_POLICY");
    tree_team = tree_count == 16 && states.size() >= 64 ? threads : 1;
    bin_team = 1;
  }
}

void set_up_workers() {
#ifdef _OPENMP
  if (std::getenv("OMP_NUM_THREADS")) threads = omp_get_max_threads();
  omp_set_dynamic(0);
#endif
  const char* library = std::getenv("ESTSFS_CUDA_LIBRARY");
  if (library && *library) {
#ifdef ESTSFS_HASH_ONLY
    fail("CUDA selection is incompatible with the compression-only build");
#endif
    void* handle = dlopen(library, RTLD_NOW | RTLD_LOCAL);
    if (!handle) fail("loading CUDA backend: " + std::string(dlerror()));
    gpu_terms = reinterpret_cast<GpuTerms>(dlsym(handle, "estsfs_cuda_terms"));
    if (!gpu_terms) fail("missing CUDA backend symbol estsfs_cuda_terms");
  }
}

// Sum labeled branch products from [keightley_jackson_2018], eqs. 2–3, using the [estsfs_204] branch routine.
void calculate_trees(double poisson[4][6], double r6_zero[5][6], double rates[3][6][6]) {
  double matrix[5][5][5] = {};
  for (int k = 0; k < 2 * n_outgroup - 1; ++k)
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j)
        matrix[k][i][j] = compute_p_for_branch(poisson, i - 1, j - 1, k, model,
                                               kappa, r6_parm, r6_zero, rates);
  if (gpu_terms) {
    static_assert(sizeof(States) == sizeof(int[4]) && sizeof(Terms) == sizeof(double[16]));
    int status = gpu_terms(n_outgroup, static_cast<int>(states.size()),
                           reinterpret_cast<const int (*)[4]>(states.data()), matrix,
                           reinterpret_cast<double (*)[16]>(trees.data()));
    if (status) fail("CUDA backend returned " + std::to_string(status));
  } else {
    const int count = static_cast<int>(states.size());
    #pragma omp parallel for schedule(static) num_threads(tree_team) if(tree_team > 1)
    for (int i = 0; i < count; ++i) {
#ifdef _OPENMP
      if (i == 0) actual_tree_team = omp_get_num_threads();
#endif
      const auto& s = states[i];
      for (int tree = 0; tree < tree_count; ++tree) {
        const int x = tree % 4 + 1;
        const int y = tree / 4 + 1;
        double p;
        if (n_outgroup == 1) {
          p = matrix[0][s[0]][s[1]];
        } else {
          p = matrix[0][x][s[0]] * matrix[1][x][s[1]];
          if (n_outgroup == 2) {
            p *= matrix[2][x][s[2]];
          } else {
            p *= matrix[2][y][x];
            p *= matrix[3][y][s[2]];
            p *= matrix[4][y][s[3]];
          }
        }
        trees[i][tree] = p;
      }
    }
  }
  for (size_t i = 0; i < states.size(); ++i) {
    double total = 0.0;
    for (int j = 0; j < tree_count; ++j) total += trees[i][j];
    totals[i] = total;
  }
}

// Validate each distinct row on its first occurrence, including unused outgroups.
// The separate numeric key merges equivalent spellings and preserves first-seen IDs.
int intern_row(const std::string& line, std::unordered_map<uint64_t, int>* ids) {
  std::array<int, 4> counts;
  SiteParser parser(line, sites_read + 1);
  int n = parser.counts(&counts);
  if (n <= 0 || n >= 10000) parser.bad("AN must be in [1,9999]");
  if (sites_read && n != n_alleles) parser.bad("AN changed within fit");
  n_alleles = n;
  if (!legacy_multiallelic &&
      std::count_if(counts.begin(), counts.end(), [](int x) { return x != 0; }) > 2)
    parser.bad("more than two observed ingroup alleles");
  int major = std::max_element(counts.begin(), counts.end()) - counts.begin();
  data_struct item = {};
  item.n_major = counts[major];
  counts[major] = -1;
  item.b_major = major;
  item.b_minor = std::max_element(counts.begin(), counts.end()) - counts.begin();
  item.p_anc_major = 1.0;
  uint64_t key = (item.n_major * 4 + major) * 4 + item.b_minor;
  int outgroup = 0;
  while (!parser.done()) {
    if (outgroup == 3) parser.bad("more than three outgroups");
    if (parser.counts(&counts) > 1) parser.bad("outgroup must be one-hot or all zero");
    if (outgroup < n_outgroup) {
      int base = std::find(counts.begin(), counts.end(), 1) - counts.begin();
      if (base == 4) base = -1;
      item.b_outgroup[outgroup] = base;
      key = key * 5 + base + 1;
    }
    ++outgroup;
  }
  if (outgroup < n_outgroup) parser.bad("missing outgroup column");
  auto pair = ids->try_emplace(key, static_cast<int>(patterns.size()));
  if (pair.second) {
    if (patterns.size() == 1000000) parser.bad("upstream limit of one million configurations exceeded");
    patterns.push_back(item);
  }
  return pair.first->second;
}

}  // namespace

void accel_load(const char* path, int* site_count, int* bin_sizes) {
  auto start = Clock::now();
  std::ifstream input(path);
  if (!input) fail("cannot open count input");
  set_up_workers();
  const char* multi = std::getenv("ESTSFS_MULTIALLELIC");
  if (multi && *multi) {
    if (std::string_view(multi) == "legacy") legacy_multiallelic = true;
    else if (std::string_view(multi) != "reject") fail("invalid ESTSFS_MULTIALLELIC");
  }
  site_ids = open_spool();
  std::unordered_map<uint64_t, int> ids;
  std::string line;
  struct CacheEntry {
    std::string row;
    int id = -1;
  };
  std::vector<CacheEntry> cache(4096);
  std::array<int, 32768> pending;
  size_t buffered = 0;
  tree_count = 1 << (2 * (n_outgroup - 1));
  while (std::getline(input, line)) {
    if (sites_read == INT_MAX) fail("signed 32-bit site count exceeded");
    int id;
    // Exact byte comparison makes hash collisions harmless. Bound storage even
    // for valid rows with unusually long runs of whitespace or leading zeros.
    if (line.size() <= 128) {
      auto& slot = cache[std::hash<std::string_view>{}(line) % cache.size()];
      if (slot.id >= 0 && slot.row == line) {
        id = slot.id;
        ++cached_rows;
      } else {
        id = intern_row(line, &ids);
        slot.row = line;
        slot.id = id;
      }
    } else {
      id = intern_row(line, &ids);
    }
    ++bin_sizes[patterns[id].n_major];
    ++patterns[id].n;
    pending[buffered++] = id;
    if (buffered == pending.size()) {
      if (std::fwrite(pending.data(), sizeof(int), buffered, site_ids) != buffered)
        fail("site-index spool full");
      buffered = 0;
    }
    ++sites_read;
  }
  if (buffered && std::fwrite(pending.data(), sizeof(int), buffered, site_ids) != buffered)
    fail("site-index spool full");
  if (!input.eof() || input.bad()) fail("count input read error");
  if (sites_read == 0) fail("empty count input");
  if (std::fflush(site_ids) || std::fseek(site_ids, 0, SEEK_SET)) fail("site-index spool failure");
  *site_count = sites_read;
  n_config = static_cast<int>(patterns.size());
  data = patterns.data();
  index_patterns();
  load_seconds = elapsed(start);
}

// Weight each log site likelihood by its multiplicity in [keightley_jackson_2018], eqs. 1–3.
double accel_branch(double poisson[4][6], double r6_zero[5][6], double rates[3][6][6]) {
  auto start = Clock::now();
  calculate_trees(poisson, r6_zero, rates);
  for (auto& row : profiles) {
    double p = totals[row.major];
    if (!row.fixed) p = 0.5 * (p + totals[row.minor]);
    row.log_prob = std::log(p);
  }
  double value = 0.0;
  if (bin_team == 1) {
    for (int b : observed_bins) {
      double sum = 0.0;
      for (int i : bins[b]) sum += profiles[configs[i].profile].log_prob * data[i].n;
      value += sum;
    }
  } else {
    // Within-bin order and final bin order match the one-thread calculation.
    const int count = static_cast<int>(observed_bins.size());
    #pragma omp parallel for schedule(static) num_threads(bin_team)
    for (int j = 0; j < count; ++j) {
#ifdef _OPENMP
      if (j == 0) actual_bin_team = omp_get_num_threads();
#endif
      double sum = 0.0;
      for (int i : bins[observed_bins[j]]) sum += profiles[configs[i].profile].log_prob * data[i].n;
      bin_sums[j] = sum;
    }
    for (double sum : bin_sums) value += sum;
  }
  branch_seconds += elapsed(start);
  return value;
}

void accel_prepare_sfs() {
  auto start = Clock::now();
  // Legacy tree columns come from the last admissible branch evaluation. The
  // branch estimates selected for the SFS stage can belong to a different start.
  for (int i = 0; i < n_config; ++i) {
    const auto& profile = profiles[configs[i].profile];
    for (int t = 0; t < tree_count; ++t) {
      double p = trees[profile.major][t];
      if (!profile.fixed) p = (p + trees[profile.minor][t]) / 2.0;
      data[i].ptree[t + 1] = p;
    }
  }
  double poisson[4][6] = {}, r6_zero[5][6] = {}, rates[3][6][6] = {};
  int branches = 2 * n_outgroup - 1;
  for (int i = 0; i < branches; ++i) compute_poisson_vec(k_est[i], poisson, i);
  if (model == 2) compute_r6_probs(branches, k_est, r6_zero, r6_parm, rates);
  calculate_trees(poisson, r6_zero, rates);
  sfs_seconds += elapsed(start);
}

// [keightley_jackson_2018], eqs. 17–18, give the mixture and polymorphic posterior. Fixed sites follow [estsfs_204].
double accel_sfs(int bin, double prior, int apply_prior) {
  auto start = Clock::now();
  double result = 0.0;
  for (int i : bins[bin]) {
    const auto& profile = profiles[configs[i].profile];
    double p1 = totals[profile.major];
    double p2 = totals[profile.minor];
    double p;
    if (profile.fixed) {
      p = data[i].b_major == data[i].b_outgroup[0] ? p1 * prior : p2 * (1.0 - prior);
    } else {
      if (apply_prior) {
        p1 *= prior;
        p2 *= 1.0 - prior;
      }
      p = p1 * prior + p2 * (1.0 - prior);
      data[i].p_anc_major = p1 / (p1 + p2);
    }
    result += std::log(p) * data[i].n;
  }
  sfs_seconds += elapsed(start);
  return result;
}

void accel_output(FILE* out, int nsites) {
  auto start = Clock::now();
  // Header already emitted. Format the numerical suffix once per configuration.
  std::vector<std::string> suffix(n_config);
  // The rates and ordered outgroup nucleotides determine these terms. Across
  // allele-count bins, many configurations therefore have bit-identical arrays.
  // Keys view stable storage in data for the duration of output.
  std::unordered_map<std::string_view, std::string> tree_suffixes;
  for (int i = 0; i < n_config; ++i) {
    char buffer[512];  // one decimal in [0,1] per append
    std::snprintf(buffer, sizeof(buffer), " %d %lf ", i, data[i].p_anc_major);
    suffix[i] = buffer;
    if (!std::isfinite(data[i].p_anc_major) || data[i].p_anc_major < 0.0 || data[i].p_anc_major > 1.0)
      fail("invalid major-ancestral probability for configuration " + std::to_string(i));
    std::string_view key(reinterpret_cast<const char*>(data[i].ptree + 1),
                         tree_count * sizeof(double));
    auto pair = tree_suffixes.try_emplace(key);
    std::string& tree_suffix = pair.first->second;
    if (!pair.second) {
      suffix[i] += tree_suffix;
      continue;
    }
    double total = 0.0;
    for (int t = 1; t <= tree_count; ++t) {
      double term = data[i].ptree[t];
      if (!std::isfinite(term) || term < 0.0)
        fail("invalid internal-state weight for configuration " + std::to_string(i));
      total += term;
    }
    if (!std::isfinite(total) || total <= 0.0)
      fail("invalid sum of internal-state weights for configuration " + std::to_string(i));
    for (int t = 1; t <= tree_count; ++t) {
      std::snprintf(buffer, sizeof(buffer), "%lf ", data[i].ptree[t] / total);
      tree_suffix += buffer;
    }
    tree_suffix += '\n';
    suffix[i] += tree_suffix;
  }
  std::array<int, 32768> ids;
  std::array<char, 128 * 1024> block;
  size_t used = 0;
  auto flush_block = [&]() {
    if (std::fwrite(block.data(), 1, used, out) != used) fail("posterior write failed");
    used = 0;
  };
  for (int done = 0; done < nsites;) {
    int n = std::min(static_cast<int>(ids.size()), nsites - done);
    if (std::fread(ids.data(), sizeof(int), n, site_ids) != static_cast<size_t>(n))
      fail("reading site-index spool");
    for (int j = 0; j < n; ++j) {
      if (ids[j] < 0 || ids[j] >= n_config) fail("invalid configuration ID in site-index spool");
      const std::string& body = suffix[ids[j]];
      // At most 16 probabilities in [0,1] and one bounded configuration ID.
      // Reserve 16 extra bytes for the decimal signed-32-bit site number.
      if (block.size() - used < 16 + body.size()) flush_block();
      auto prefix = std::to_chars(block.data() + used, block.data() + used + 16, done + j + 1);
      std::memcpy(prefix.ptr, body.data(), body.size());
      used = static_cast<size_t>(prefix.ptr - block.data()) + body.size();
    }
    done += n;
  }
  if (used) flush_block();
  std::fclose(site_ids);
  output_seconds = elapsed(start);
}

void accel_validate_args(int argc, char** argv) {
  if (argc != 6 && argc != 7) fail("expected CONFIG COUNTS SEED OUTPUT_SFS OUTPUT_SITES [verbose]");
  if (argc == 7 && std::string_view(argv[6]) != "verbose") fail("unknown option");
  for (int i = 1; i <= 5; ++i) {
    if (std::strlen(argv[i]) >= 1000) fail("path exceeds legacy limit of 999 bytes");
    for (int j = 1; j < i; ++j) {
      auto a = std::filesystem::weakly_canonical(argv[i]);
      auto b = std::filesystem::weakly_canonical(argv[j]);
      std::error_code ec;
      if (a == b || std::filesystem::equivalent(a, b, ec)) fail("paths must refer to distinct files");
    }
  }
  std::ifstream seed(argv[3]);
  std::string token, extra;
  unsigned long val;
  if (!(seed >> token) || (seed >> extra)) fail("seed file must contain one unsigned integer");
  auto parsed = std::from_chars(token.data(), token.data() + token.size(), val);
  if (parsed.ec != std::errc() || parsed.ptr != token.data() + token.size()) fail("invalid seed");
  std::ifstream config(argv[1]);
  std::array<const char*, 3> fields = {"n_outgroup", "model", "nrandom"};
  const int minimum[] = {1, 0, 0}, maximum[] = {3, 2, 1000};
  for (int i = 0; i < 3; ++i) {
    std::string key;
    int x;
    if (!(config >> key >> x) || key != fields[i] || x < minimum[i] || x > maximum[i])
      fail("invalid " + std::string(fields[i]) + " in config");
  }
  if (config >> extra) fail("unexpected content after nrandom");
}

void accel_iteration(int sfs) { ++iterations[sfs]; }
void accel_eval(int sfs) { ++calls[sfs]; }
void accel_stop(int sfs, int converged, int capped) {
  ++exits[sfs][converged ? 0 : (capped ? 1 : 2)];
}

void accel_stats() {
  const char* path = std::getenv("ESTSFS_METRICS");
  if (!path || !*path) return;
  FILE* f = std::fopen(path, "w");
  if (!f) fail("cannot open metrics output");
  std::fprintf(f,
    "{\"sites\":%d,\"cached_input_rows\":%d,\"unique_patterns\":%d,\"root_outgroup_signatures\":%zu,"
    "\"substitution_profiles\":%zu,\"spool_bytes\":%llu,\"requested_threads\":%d,"
    "\"actual_tree_threads\":%d,\"actual_bin_threads\":%d,"
    "\"input_and_compression_seconds\":%.9f,\"branch_kernel_seconds\":%.9f,"
    "\"sfs_kernel_seconds\":%.9f,\"site_output_seconds\":%.9f,"
    "\"branch_objective_calls\":%lld,\"sfs_objective_calls\":%lld,"
    "\"branch_simplex_iterations\":%lld,\"sfs_simplex_iterations\":%lld,"
    "\"branch_converged\":%lld,\"branch_capped\":%lld,\"branch_other_stop\":%lld,"
    "\"sfs_converged\":%lld,\"sfs_capped\":%lld,\"sfs_other_stop\":%lld}\n",
    sites_read, cached_rows, n_config, states.size(), profiles.size(), 4ULL * sites_read, threads,
    actual_tree_team, actual_bin_team, load_seconds, branch_seconds, sfs_seconds, output_seconds, calls[0], calls[1],
    iterations[0], iterations[1], exits[0][0], exits[0][1], exits[0][2],
    exits[1][0], exits[1][1], exits[1][2]);
  if (std::fclose(f)) fail("cannot flush metrics");
}
