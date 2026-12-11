// SwiGLU for Qwen3's MLP: h = bf16(silu(g)) * u, bf16 in/out, fp32 math.
// Elementwise over g and u (the gate_proj and up_proj outputs, same shape).
// Backward needs only g and u: du = dh * silu(g),
//   dg = dh * u * s * (1 + g * (1 - s)),  s = sigmoid(g).
//
// Purely memory-bound (forward: 2 reads + 1 write per element; backward:
// 3 reads + 2 writes), so the kernel is about bytes in flight: 16-byte loads,
// UNROLL independent Vec8s per thread (all loads issued before any math, to
// hide HBM latency), and a full grid (see blocks_for).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>

namespace {

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

struct alignas(16) Vec8 {
  bf162 v[4];
};

constexpr int THREADS = 256;
constexpr int UNROLL = 2;  // Vec8s per thread per iteration: 32 B in flight per input

__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16(v)); }

// as HF: act_fn(gate) rounds to bf16, then the bf16 multiply (rounded by the caller)
__device__ __forceinline__ float fwd1(float g, float u) { return round_bf16(g / (1.f + __expf(-g))) * u; }

__device__ __forceinline__ void bwd1(float dh, float g, float u, float& dg, float& du) {
  const float s = 1.f / (1.f + __expf(-g));
  du = dh * g * s;
  dg = dh * u * s * (1.f + g * (1.f - s));
}

// read-only, not reused: load through the non-coherent path, don't keep in L1
__device__ __forceinline__ Vec8 load(const Vec8* p) {
  const int4 r = __ldcs(reinterpret_cast<const int4*>(p));
  return *reinterpret_cast<const Vec8*>(&r);
}
__device__ __forceinline__ void store(Vec8* p, const Vec8& v) {
  __stcs(reinterpret_cast<int4*>(p), *reinterpret_cast<const int4*>(&v));
}

__device__ __forceinline__ Vec8 fwd8(const Vec8& a, const Vec8& b) {
  Vec8 c;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 gf = __bfloat1622float2(a.v[j]), uf = __bfloat1622float2(b.v[j]);
    c.v[j] = __float22bfloat162_rn(make_float2(fwd1(gf.x, uf.x), fwd1(gf.y, uf.y)));
  }
  return c;
}

__device__ __forceinline__ void bwd8(const Vec8& d, const Vec8& g, const Vec8& u, Vec8& og, Vec8& ou) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 df = __bfloat1622float2(d.v[j]), gf = __bfloat1622float2(g.v[j]), uf = __bfloat1622float2(u.v[j]);
    float g0, u0, g1, u1;
    bwd1(df.x, gf.x, uf.x, g0, u0);
    bwd1(df.y, gf.y, uf.y, g1, u1);
    og.v[j] = __float22bfloat162_rn(make_float2(g0, g1));
    ou.v[j] = __float22bfloat162_rn(make_float2(u0, u1));
  }
}

// Vec8 body (UNROLL per thread per step) when every pointer is 16-byte
// aligned, then a scalar tail; VEC = false: scalar only
template <bool VEC>
__global__ void __launch_bounds__(THREADS) swiglu_fwd_kernel(const bf16* __restrict__ g, const bf16* __restrict__ u,
                                                            bf16* __restrict__ h, int64_t n) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  const int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t done = 0;
  if constexpr (VEC) {
    const int64_t nv = n >> 3;
    const Vec8* gv = reinterpret_cast<const Vec8*>(g);
    const Vec8* uv = reinterpret_cast<const Vec8*>(u);
    Vec8* hv = reinterpret_cast<Vec8*>(h);
    for (int64_t base = t; base < nv; base += stride * UNROLL) {
      Vec8 a[UNROLL], b[UNROLL];
#pragma unroll
      for (int k = 0; k < UNROLL; ++k) {  // all loads first
        const int64_t i = base + k * stride;
        if (i < nv) {
          a[k] = load(gv + i);
          b[k] = load(uv + i);
        }
      }
#pragma unroll
      for (int k = 0; k < UNROLL; ++k) {
        const int64_t i = base + k * stride;
        if (i < nv) store(hv + i, fwd8(a[k], b[k]));
      }
    }
    done = nv << 3;
  }
  for (int64_t i = done + t; i < n; i += stride)
    h[i] = __float2bfloat16(fwd1(__bfloat162float(g[i]), __bfloat162float(u[i])));
}

template <bool VEC>
__global__ void __launch_bounds__(THREADS) swiglu_bwd_kernel(const bf16* __restrict__ dh, const bf16* __restrict__ g,
                                                            const bf16* __restrict__ u, bf16* __restrict__ dg,
                                                            bf16* __restrict__ du, int64_t n) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  const int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t done = 0;
  if constexpr (VEC) {
    const int64_t nv = n >> 3;
    const Vec8* dhv = reinterpret_cast<const Vec8*>(dh);
    const Vec8* gv = reinterpret_cast<const Vec8*>(g);
    const Vec8* uv = reinterpret_cast<const Vec8*>(u);
    Vec8* dgv = reinterpret_cast<Vec8*>(dg);
    Vec8* duv = reinterpret_cast<Vec8*>(du);
    for (int64_t base = t; base < nv; base += stride * UNROLL) {
      Vec8 a[UNROLL], b[UNROLL], c[UNROLL];
#pragma unroll
      for (int k = 0; k < UNROLL; ++k) {
        const int64_t i = base + k * stride;
        if (i < nv) {
          a[k] = load(dhv + i);
          b[k] = load(gv + i);
          c[k] = load(uv + i);
        }
      }
#pragma unroll
      for (int k = 0; k < UNROLL; ++k) {
        const int64_t i = base + k * stride;
        if (i < nv) {
          Vec8 og, ou;
          bwd8(a[k], b[k], c[k], og, ou);
          store(dgv + i, og);
          store(duv + i, ou);
        }
      }
    }
    done = nv << 3;
  }
  for (int64_t i = done + t; i < n; i += stride) {
    float a, b;
    bwd1(__bfloat162float(dh[i]), __bfloat162float(g[i]), __bfloat162float(u[i]), a, b);
    dg[i] = __float2bfloat16(a);
    du[i] = __float2bfloat16(b);
  }
}

// ---- fused layout: gu [N, 2I] = the gate|up projection's output (gate in
// columns [0, I), up in [I, 2I)); h [N, I]; backward writes dgu [N, 2I] in the
// same layout -- no slicing copies, no zero-filled gradient for autograd to
// add slices into. One Vec8 of h per unit; I % 8 == 0, 16-byte aligned.

__global__ void __launch_bounds__(THREADS) swiglu_gu_fwd_kernel(const bf16* __restrict__ gu, bf16* __restrict__ h,
                                                               int64_t rows, int64_t inter) {
  const int64_t per_row = inter >> 3, units = rows * per_row;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t base = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; base < units; base += stride * UNROLL) {
    Vec8 a[UNROLL], b[UNROLL];
    int64_t at[UNROLL];
#pragma unroll
    for (int k = 0; k < UNROLL; ++k) {
      const int64_t i = base + k * stride;
      if (i < units) {
        const int64_t r = i / per_row, c = i - r * per_row;
        at[k] = r * per_row + c;  // h's Vec8 index
        const Vec8* row = reinterpret_cast<const Vec8*>(gu) + r * 2 * per_row;
        a[k] = load(row + c);
        b[k] = load(row + per_row + c);
      }
    }
#pragma unroll
    for (int k = 0; k < UNROLL; ++k)
      if (base + k * stride < units) store(reinterpret_cast<Vec8*>(h) + at[k], fwd8(a[k], b[k]));
  }
}

__global__ void __launch_bounds__(THREADS) swiglu_gu_bwd_kernel(const bf16* __restrict__ dh, const bf16* __restrict__ gu,
                                                               bf16* __restrict__ dgu, int64_t rows, int64_t inter) {
  const int64_t per_row = inter >> 3, units = rows * per_row;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t base = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; base < units; base += stride * UNROLL) {
    Vec8 d[UNROLL], a[UNROLL], b[UNROLL];
    int64_t at[UNROLL];
#pragma unroll
    for (int k = 0; k < UNROLL; ++k) {
      const int64_t i = base + k * stride;
      if (i < units) {
        const int64_t r = i / per_row, c = i - r * per_row;
        at[k] = r * 2 * per_row + c;  // gate's Vec8 index in gu / dgu (up: + per_row)
        d[k] = load(reinterpret_cast<const Vec8*>(dh) + i);
        a[k] = load(reinterpret_cast<const Vec8*>(gu) + at[k]);
        b[k] = load(reinterpret_cast<const Vec8*>(gu) + at[k] + per_row);
      }
    }
#pragma unroll
    for (int k = 0; k < UNROLL; ++k) {
      if (base + k * stride < units) {
        Vec8 og, ou;
        bwd8(d[k], a[k], b[k], og, ou);
        store(reinterpret_cast<Vec8*>(dgu) + at[k], og);
        store(reinterpret_cast<Vec8*>(dgu) + at[k] + per_row, ou);
      }
    }
  }
}

#define CHECK_BF16(t) \
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kBFloat16, \
              #t " must be a contiguous bf16 CUDA tensor")

const bf16* in(const torch::Tensor& t) { return reinterpret_cast<const bf16*>(t.data_ptr<at::BFloat16>()); }
bf16* out(torch::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr<at::BFloat16>()); }
bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

// a full grid: every thread does one UNROLL batch of Vec8s and exits. (A
// grid capped at a few blocks per SM with a grid-stride loop measured ~30x
// slower on A10G -- 15 GB/s vs ~490 GB/s -- for the same output.)
int64_t blocks_for(int64_t work_per_thread_units) {
  return std::max<int64_t>(1, (work_per_thread_units + THREADS - 1) / THREADS);
}

}  // namespace

torch::Tensor swiglu_fwd(torch::Tensor g, torch::Tensor u) {
  CHECK_BF16(g);
  CHECK_BF16(u);
  TORCH_CHECK(g.sizes() == u.sizes(), "gate and up must have the same shape");
  auto h = torch::empty_like(g);
  const int64_t n = g.numel();
  if (n == 0) return h;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (aligned16(g.data_ptr()) && aligned16(u.data_ptr()) && aligned16(h.data_ptr()))
    swiglu_fwd_kernel<true><<<blocks_for(n / (8 * UNROLL) + 1), THREADS, 0, stream>>>(in(g), in(u), out(h), n);
  else
    swiglu_fwd_kernel<false><<<blocks_for(n), THREADS, 0, stream>>>(in(g), in(u), out(h), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return h;
}

std::vector<torch::Tensor> swiglu_bwd(torch::Tensor dh, torch::Tensor g, torch::Tensor u) {
  CHECK_BF16(dh);
  CHECK_BF16(g);
  CHECK_BF16(u);
  TORCH_CHECK(dh.sizes() == g.sizes() && g.sizes() == u.sizes(), "dh, gate and up must have the same shape");
  auto dg = torch::empty_like(g);
  auto du = torch::empty_like(u);
  const int64_t n = g.numel();
  if (n == 0) return {dg, du};
  auto stream = at::cuda::getCurrentCUDAStream();
  if (aligned16(dh.data_ptr()) && aligned16(g.data_ptr()) && aligned16(u.data_ptr()) &&
      aligned16(dg.data_ptr()) && aligned16(du.data_ptr()))
    swiglu_bwd_kernel<true><<<blocks_for(n / (8 * UNROLL) + 1), THREADS, 0, stream>>>(in(dh), in(g), in(u), out(dg),
                                                                                      out(du), n);
  else
    swiglu_bwd_kernel<false><<<blocks_for(n), THREADS, 0, stream>>>(in(dh), in(g), in(u), out(dg), out(du), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dg, du};
}

// gu [N, 2I] (gate | up) -> h [N, I]
torch::Tensor swiglu_gu_fwd(torch::Tensor gu) {
  CHECK_BF16(gu);
  TORCH_CHECK(gu.dim() == 2 && gu.size(1) % 16 == 0 && aligned16(gu.data_ptr()),
              "gu: [N, 2I], I % 8 == 0, 16-byte aligned");
  const int64_t rows = gu.size(0), inter = gu.size(1) / 2;
  auto h = torch::empty({rows, inter}, gu.options());
  if (rows == 0) return h;
  swiglu_gu_fwd_kernel<<<blocks_for(rows * inter / (8 * UNROLL) + 1), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      in(gu), out(h), rows, inter);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return h;
}

// dh [N, I], gu [N, 2I] -> dgu [N, 2I]
torch::Tensor swiglu_gu_bwd(torch::Tensor dh, torch::Tensor gu) {
  CHECK_BF16(dh);
  CHECK_BF16(gu);
  TORCH_CHECK(gu.dim() == 2 && gu.size(1) % 16 == 0 && aligned16(gu.data_ptr()) && aligned16(dh.data_ptr()),
              "gu: [N, 2I], I % 8 == 0, 16-byte aligned");
  const int64_t rows = gu.size(0), inter = gu.size(1) / 2;
  TORCH_CHECK(dh.dim() == 2 && dh.size(0) == rows && dh.size(1) == inter, "dh must be [N, I]");
  auto dgu = torch::empty_like(gu);
  if (rows == 0) return dgu;
  swiglu_gu_bwd_kernel<<<blocks_for(rows * inter / (8 * UNROLL) + 1), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      in(dh), in(gu), out(dgu), rows, inter);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dgu;
}
