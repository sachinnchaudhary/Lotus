// Token log-probabilities through the lm_head, without the [N, V] logits:
//   logp[n] = l[n, t_n] / T - logsumexp_v(l[n, v] / T),   l = H @ W^T
// and its backward (W is frozen: dH only):
//   dH[n] = dlogp[n] / T * (W[t_n] - sum_v p[n, v] W[v]),   p = softmax(l / T)
//
// The vocabulary (V = 151936) is processed in column chunks sized so a chunk
// of fp32 logits stays within a fixed budget. Per chunk:
//   forward:  cuBLAS GEMM (bf16 in, fp32 out)  ->  lse_chunk_kernel: online
//             (max, sum-exp) merged into each row's running pair, target logit
//             picked up when it falls in the chunk
//   backward: the same GEMM (recompute)  ->  probs_kernel: P = -dlogp/T * p as
//             bf16, written straight into the next GEMM's input  ->  cuBLAS
//             GEMM accumulating dH (fp32) += P @ W_chunk
// then one small kernel finishes each pass (logp / lse; dH + target term -> bf16).
//
// The GEMMs are ~95% of the work and run on tensor cores through cuBLAS; the
// kernels here fuse everything around them, so the only extra traffic is one
// write + one read of each fp32 logits chunk.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include "cublas_util.h"
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

constexpr int T = 256;                          // threads per row-block
constexpr int64_t LOGITS_BUDGET = 512ll << 20;  // bytes of fp32 logits per chunk

struct alignas(8) BF4 {
  bf162 a, b;
};

// ---- online logsumexp: (m, s) = running max, sum of exp(x - m)

struct MS {
  float m, s;
};

__device__ __forceinline__ MS merge(MS a, MS b) {
  if (a.m < b.m) {  // a: the larger max (same order on both sides of a shuffle)
    const MS t = a;
    a = b;
    b = t;
  }
  if (b.m == -INFINITY) return a;
  return {a.m, a.s + b.s * __expf(b.m - a.m)};
}

// four values per step: one rescale per four elements, not one per element
__device__ __forceinline__ void add4(MS& v, float a, float b, float c, float d) {
  const float mx = fmaxf(fmaxf(a, b), fmaxf(c, d));
  if (mx > v.m) {
    v.s *= __expf(v.m - mx);  // (v.m = -inf at first: s = 0 * 0)
    v.m = mx;
  }
  v.s += __expf(a - v.m) + __expf(b - v.m) + __expf(c - v.m) + __expf(d - v.m);
}

__device__ __forceinline__ void add1(MS& v, float a) {
  if (a > v.m) {
    v.s *= __expf(v.m - a);
    v.m = a;
  }
  v.s += __expf(a - v.m);
}

__device__ __forceinline__ MS warp_merge(MS v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = merge(v, MS{__shfl_xor_sync(0xffffffffu, v.m, o), __shfl_xor_sync(0xffffffffu, v.s, o)});
  return v;
}

// the block's merged (m, s), valid in thread 0
__device__ __forceinline__ MS block_merge(MS v) {
  __shared__ float sm[T / 32], ss[T / 32];
  v = warp_merge(v);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) {
    sm[warp] = v.m;
    ss[warp] = v.s;
  }
  __syncthreads();
  if (warp == 0) {
    v = lane < T / 32 ? MS{sm[lane], ss[lane]} : MS{-INFINITY, 0.f};
    v = warp_merge(v);
  }
  return v;
}

// ---- forward

// One block per row of the chunk's logits [rows, cw] (fp32, compact): merge
// the chunk's (max, sum-exp) of l / T into the row's running pair; pick up the
// target's l / T if it is in [c0, c0 + cw).
__global__ void __launch_bounds__(T) lse_chunk_kernel(const float* __restrict__ logits, int cw, int64_t c0,
                                                      const int64_t* __restrict__ targets, float inv_t,
                                                      float* __restrict__ run_m, float* __restrict__ run_s,
                                                      float* __restrict__ tgt) {
  const int64_t r = blockIdx.x;
  const float* row = logits + r * cw;
  MS v{-INFINITY, 0.f};
  if ((cw & 3) == 0) {  // rows 16-byte aligned: float4, streamed (read once)
    const float4* r4 = reinterpret_cast<const float4*>(row);
    const int n4 = cw >> 2;
#pragma unroll 4
    for (int i = threadIdx.x; i < n4; i += T) {
      const float4 q = __ldcs(r4 + i);
      add4(v, q.x * inv_t, q.y * inv_t, q.z * inv_t, q.w * inv_t);
    }
  } else {
    for (int i = threadIdx.x; i < cw; i += T) add1(v, __ldcs(row + i) * inv_t);
  }
  v = block_merge(v);
  if (threadIdx.x == 0) {
    const MS g = merge(MS{run_m[r], run_s[r]}, v);
    run_m[r] = g.m;
    run_s[r] = g.s;
    const int64_t t = targets[r] - c0;
    if (t >= 0 && t < cw) tgt[r] = row[t] * inv_t;
  }
}

__global__ void finish_fwd_kernel(const float* __restrict__ run_m, const float* __restrict__ run_s,
                                  const float* __restrict__ tgt, float* __restrict__ logp, float* __restrict__ lse,
                                  int64_t n) {
  const int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n) return;
  const float l = run_m[r] + logf(run_s[r]);
  lse[r] = l;
  logp[r] = tgt[r] - l;  // tgt stays NaN if a target was outside the vocabulary
}

// ---- backward

// One block per row: P[r, c] = -dlogp[r] / T * exp(l[r, c] / T - lse[r]), bf16,
// written compact [rows, cw] as the next GEMM's input.
__global__ void __launch_bounds__(T) probs_kernel(const float* __restrict__ logits, int cw,
                                                  const float* __restrict__ lse, const float* __restrict__ dlogp,
                                                  float inv_t, bf16* __restrict__ P) {
  const int64_t r = blockIdx.x;
  const float coef = -dlogp[r] * inv_t, l = lse[r];
  const float* row = logits + r * cw;
  bf16* prow = P + r * cw;
  if ((cw & 3) == 0) {  // logits rows 16 B, P rows 8 B aligned
    const float4* r4 = reinterpret_cast<const float4*>(row);
    BF4* p4 = reinterpret_cast<BF4*>(prow);
    const int n4 = cw >> 2;
#pragma unroll 4
    for (int i = threadIdx.x; i < n4; i += T) {
      const float4 q = __ldcs(r4 + i);
      BF4 o;
      o.a = __floats2bfloat162_rn(coef * __expf(fmaf(q.x, inv_t, -l)), coef * __expf(fmaf(q.y, inv_t, -l)));
      o.b = __floats2bfloat162_rn(coef * __expf(fmaf(q.z, inv_t, -l)), coef * __expf(fmaf(q.w, inv_t, -l)));
      p4[i] = o;
    }
  } else {
    for (int i = threadIdx.x; i < cw; i += T) prow[i] = __float2bfloat16(coef * __expf(fmaf(__ldcs(row + i), inv_t, -l)));
  }
}

// One block per row: dH = bf16(dH32 + dlogp / T * W[t])  (the target's term)
__global__ void __launch_bounds__(T) finish_bwd_kernel(const float* __restrict__ dh32, const bf16* __restrict__ w,
                                                       const int64_t* __restrict__ targets,
                                                       const float* __restrict__ dlogp, float inv_t,
                                                       bf16* __restrict__ dh, int d) {
  const int64_t r = blockIdx.x;
  const float c = dlogp[r] * inv_t;
  const float* a = dh32 + r * d;
  const bf16* wt = w + targets[r] * d;
  bf16* o = dh + r * d;
  if ((d & 3) == 0) {
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const BF4* w4 = reinterpret_cast<const BF4*>(wt);
    BF4* o4 = reinterpret_cast<BF4*>(o);
    for (int i = threadIdx.x; i < (d >> 2); i += T) {
      const float4 x = __ldcs(a4 + i);
      const BF4 wv = w4[i];
      const float2 w01 = __bfloat1622float2(wv.a), w23 = __bfloat1622float2(wv.b);
      BF4 y;
      y.a = __floats2bfloat162_rn(fmaf(c, w01.x, x.x), fmaf(c, w01.y, x.y));
      y.b = __floats2bfloat162_rn(fmaf(c, w23.x, x.z), fmaf(c, w23.y, x.w));
      o4[i] = y;
    }
  } else {
    for (int i = threadIdx.x; i < d; i += T) o[i] = __float2bfloat16(fmaf(c, __bfloat162float(wt[i]), a[i]));
  }
}

// ---- cuBLAS (column-major): row-major X[a, b] is column-major X^T[b, a]

// L[n, cw] = H[n, d] @ Wc[cw, d]^T   (fp32 out)
void gemm_logits(cublasHandle_t handle, const bf16* wc, const bf16* h, float* l, int cw, int n, int d) {
  const float one = 1.f, zero = 0.f;
  CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, cw, n, d, &one, wc, CUDA_R_16BF, d, h, CUDA_R_16BF, d,
                            &zero, l, CUDA_R_32F, cw, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

// dH32[n, d] += P[n, cw] @ Wc[cw, d]
void gemm_accumulate(cublasHandle_t handle, const bf16* wc, const bf16* p, float* dh32, int cw, int n, int d) {
  const float one = 1.f;
  CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, d, n, cw, &one, wc, CUDA_R_16BF, d, p, CUDA_R_16BF, cw,
                            &one, dh32, CUDA_R_32F, d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

#define CHECK_BF16(t) \
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kBFloat16, \
              #t " must be a contiguous bf16 CUDA tensor")
#define CHECK_F32(t) \
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kFloat32, \
              #t " must be a contiguous fp32 CUDA tensor")

const bf16* in(const torch::Tensor& t) { return reinterpret_cast<const bf16*>(t.data_ptr<at::BFloat16>()); }
bf16* out(torch::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr<at::BFloat16>()); }

// vocab columns per chunk: the chunk's fp32 logits within LOGITS_BUDGET;
// a multiple of 128 (tensor-core tiles, 16-byte rows); `force` > 0: that
// (tests: many chunks, ragged tails)
int64_t chunk_cols(int64_t n, int64_t vocab, int64_t force) {
  if (force > 0) return std::min(force, vocab);
  const int64_t cw = std::max<int64_t>(1024, LOGITS_BUDGET / (n * 4) / 128 * 128);
  return std::min(cw, vocab);
}

void check_args(const torch::Tensor& h, const torch::Tensor& w, const torch::Tensor& targets) {
  CHECK_BF16(h);
  CHECK_BF16(w);
  TORCH_CHECK(h.dim() == 2 && w.dim() == 2 && h.size(1) == w.size(1), "h [n, d] and w [V, d] expected");
  TORCH_CHECK(targets.is_cuda() && targets.is_contiguous() && targets.scalar_type() == torch::kInt64 &&
                  targets.numel() == h.size(0),
              "targets: n contiguous int64 CUDA values");
}

}  // namespace

// -> (logp [n] fp32, lse [n] fp32: of l / T, for backward)
std::vector<torch::Tensor> logprob_fwd(torch::Tensor h, torch::Tensor w, torch::Tensor targets, double inv_temp,
                                       int64_t force_chunk) {
  check_args(h, w, targets);
  const int64_t n = h.size(0), d = h.size(1), vocab = w.size(0);
  const auto f32 = h.options().dtype(torch::kFloat32);
  auto logp = torch::empty({n}, f32), lse = torch::empty({n}, f32);
  if (n == 0) return {logp, lse};
  auto run_m = torch::full({n}, -INFINITY, f32), run_s = torch::zeros({n}, f32);
  auto tgt = torch::full({n}, NAN, f32);
  const int64_t cw_max = chunk_cols(n, vocab, force_chunk);
  auto logits = torch::empty({n * cw_max}, f32);
  auto stream = at::cuda::getCurrentCUDAStream();
  cublasHandle_t handle = own_handle(stream);
  const float inv_t = (float)inv_temp;
  for (int64_t c0 = 0; c0 < vocab; c0 += cw_max) {
    const int cw = (int)std::min(cw_max, vocab - c0);
    gemm_logits(handle, in(w) + c0 * d, in(h), logits.data_ptr<float>(), cw, (int)n, (int)d);
    lse_chunk_kernel<<<n, T, 0, stream>>>(logits.data_ptr<float>(), cw, c0, targets.data_ptr<int64_t>(), inv_t,
                                          run_m.data_ptr<float>(), run_s.data_ptr<float>(), tgt.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  finish_fwd_kernel<<<(n + 255) / 256, 256, 0, stream>>>(run_m.data_ptr<float>(), run_s.data_ptr<float>(),
                                                         tgt.data_ptr<float>(), logp.data_ptr<float>(),
                                                         lse.data_ptr<float>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {logp, lse};
}

// -> dH [n, d] bf16
torch::Tensor logprob_bwd(torch::Tensor dlogp, torch::Tensor h, torch::Tensor w, torch::Tensor targets,
                          torch::Tensor lse, double inv_temp, int64_t force_chunk) {
  check_args(h, w, targets);
  CHECK_F32(dlogp);
  CHECK_F32(lse);
  const int64_t n = h.size(0), d = h.size(1), vocab = w.size(0);
  TORCH_CHECK(dlogp.numel() == n && lse.numel() == n, "dlogp and lse: one value per row");
  auto dh = torch::empty_like(h);
  if (n == 0) return dh;
  const auto f32 = h.options().dtype(torch::kFloat32);
  auto dh32 = torch::zeros({n, d}, f32);
  const int64_t cw_max = chunk_cols(n, vocab, force_chunk);
  auto logits = torch::empty({n * cw_max}, f32);
  auto probs = torch::empty({n * cw_max}, h.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  cublasHandle_t handle = own_handle(stream);
  const float inv_t = (float)inv_temp;
  for (int64_t c0 = 0; c0 < vocab; c0 += cw_max) {
    const int cw = (int)std::min(cw_max, vocab - c0);
    const bf16* wc = in(w) + c0 * d;
    gemm_logits(handle, wc, in(h), logits.data_ptr<float>(), cw, (int)n, (int)d);
    probs_kernel<<<n, T, 0, stream>>>(logits.data_ptr<float>(), cw, lse.data_ptr<float>(), dlogp.data_ptr<float>(),
                                      inv_t, out(probs));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    gemm_accumulate(handle, wc, in(probs), dh32.data_ptr<float>(), cw, (int)n, (int)d);
  }
  finish_bwd_kernel<<<n, T, 0, stream>>>(dh32.data_ptr<float>(), in(w), targets.data_ptr<int64_t>(),
                                         dlogp.data_ptr<float>(), inv_t, out(dh), (int)d);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dh;
}
