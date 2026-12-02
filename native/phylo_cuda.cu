// Whole-tree traversal with one thread per distinct pattern and coalesced states.
#include "phylo_kernel.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <new>

using phylo::Id;
struct DeviceTree {
  int device = 0;
  Id nodes, root, tips;
  Id* tree = nullptr;
  Id* slots = nullptr;
  phylo::Branch* model = nullptr;
  double* prior = nullptr;
  unsigned char* masks = nullptr;
  double* work = nullptr;
  size_t mask_capacity = 0, work_capacity = 0;
  cudaStream_t stream = nullptr;
};

extern "C" void phylo_cuda_free(DeviceTree* d) {
  if (!d) return;
  if (d->stream) {
    cudaSetDevice(d->device);
    cudaStreamSynchronize(d->stream);
    cudaFree(d->tree);
    cudaFree(d->slots);
    cudaFree(d->model);
    cudaFree(d->prior);
    cudaFree(d->masks);
    cudaFree(d->work);
    cudaStreamDestroy(d->stream);
  }
  delete d;
}

extern "C" const char* phylo_cuda_create(DeviceTree** target, Id n, Id root, Id tips,
                                         const Id* tree, const phylo::Branch* model, const double* prior) {
  DeviceTree* d = new (std::nothrow) DeviceTree;
  if (!d) return "Insufficient host memory for CUDA context";
  *target = d;  // The caller also frees partially constructed contexts on error.
  d->nodes = n; d->root = root; d->tips = tips;
  cudaError_t status = cudaGetDevice(&d->device);
  if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking);
  auto upload = [&](auto** dst, const auto* src, size_t size) {
    if (status == cudaSuccess) status = cudaMalloc(reinterpret_cast<void**>(dst), size);
    if (status == cudaSuccess && src) status = cudaMemcpyAsync(*dst, src, size, cudaMemcpyHostToDevice, d->stream);
  };
  upload(&d->tree, tree, 4*n*sizeof(Id));
  upload(&d->model, model, n*sizeof(*model));
  upload(&d->prior, prior, 4*sizeof(double));
  upload(&d->slots, static_cast<const Id*>(nullptr), 4*n*sizeof(Id));
  if (status == cudaSuccess) status = cudaStreamSynchronize(d->stream);
  return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

__global__ void traverse(Id n, Id root, const Id* tree, const phylo::Branch* model,
                         const double* prior, const Id* slots, Id patterns,
                         const unsigned char* masks, double* work, double* result) {
  for (Id p = Id(blockIdx.x)*blockDim.x + threadIdx.x; p < patterns; p += Id(gridDim.x)*blockDim.x) {
    const Id cells = 4*n*patterns;
    phylo::infer(n, root, tree, model, prior, slots, masks+p, patterns, result+p, patterns,
                 work+p, work+cells+p, work+2*cells+p, patterns);
  }
}

extern "C" const char* phylo_cuda_run(DeviceTree* d, Id patterns, Id fields, int upload_slots, const Id* slots,
                                      const unsigned char* masks, double* out) {
  if (!patterns) return nullptr;
  cudaError_t status = cudaSetDevice(d->device);
  const size_t per_pattern = 12*size_t(d->nodes) + size_t(fields);
  if (size_t(patterns) > SIZE_MAX / sizeof(double) / per_pattern) return "CUDA workspace too large";
  const size_t bytes = per_pattern * sizeof(double) * patterns;
  const size_t mask_bytes = size_t(patterns)*d->tips;
  auto reserve = [&](auto** ptr, size_t& capacity, size_t need) {
    if (status != cudaSuccess || capacity >= need) return;
    status = cudaFree(*ptr);
    if (status != cudaSuccess) return;
    capacity = 0;
    *ptr = nullptr;
    status = cudaMalloc(reinterpret_cast<void**>(ptr), need);
    if (status == cudaSuccess) capacity = need;
  };
  reserve(&d->masks, d->mask_capacity, mask_bytes);
  reserve(&d->work, d->work_capacity, bytes);
  if (status == cudaSuccess)
    status = cudaMemcpyAsync(d->masks, masks, mask_bytes, cudaMemcpyHostToDevice, d->stream);
  if (status == cudaSuccess && upload_slots)
    status = cudaMemcpyAsync(d->slots, slots, 4*d->nodes*sizeof(Id), cudaMemcpyHostToDevice, d->stream);
  if (status == cudaSuccess) {
    double* result = d->work + 12*d->nodes*patterns;
    const int blocks = int(std::min<Id>((patterns+127)/128, 65535));
    traverse<<<blocks,128,0,d->stream>>>(d->nodes, d->root, d->tree, d->model, d->prior,
                                         d->slots, patterns, d->masks, d->work, result);
    status = cudaGetLastError();
    if (status == cudaSuccess)
      status = cudaMemcpyAsync(out, result, fields*patterns*sizeof(double), cudaMemcpyDeviceToHost, d->stream);
  }
  const auto sync = cudaStreamSynchronize(d->stream);
  if (status == cudaSuccess) status = sync;
  return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
