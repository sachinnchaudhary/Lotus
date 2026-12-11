// H100-Optimized RMSNorm over the last dim, bf16 in/out, fp32 math.
// Targets d = 2560 (hidden) or d = 128 (qk-norm), plus general fallback.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cstdint>

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

// Helper union for 128-bit vectorized load/store (8 x bf16 = 4 x bf162 = 16 bytes)
struct alignas(16) Vec8 {
  bf162 v[4];
};

// Warp-level sum reduction
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

// Block-level sum reduction
template <int T>
__device__ __forceinline__ float block_sum(float v) {
  v = warp_sum(v);
  if constexpr (T == 32) {
    return v;
  } else {
    __shared__ float part[T / 32];
    __shared__ float total;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (warp == 0) {
      v = (lane < T / 32) ? part[lane] : 0.f;
      v = warp_sum(v);
      if (lane == 0) total = v;
    }
    __syncthreads();
    return total;
  }
}


// 1. MULTI-WARP QK-NORM KERNELS (d <= 256, d % 8 == 0, 16-byte aligned)
// Packs 8 warps (8 rows) per block to avoid the 32-blocks/SM occupancy cap.
// Each warp (32 threads) processes 1 row; each thread holds up to 1 Vec8 (8 elems).

template <int WARPS_PER_BLOCK>
__global__ void rmsnorm_fwd_qknorm_vec8(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                        bf16* __restrict__ y, float* __restrict__ rstd,
                                        int64_t rows, int d, float eps) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = (int64_t)blockIdx.x * WARPS_PER_BLOCK + warp_id;
  if (row >= rows) return;

  const int d_vec = d >> 3;  // d / 8
  const Vec8* x_row = reinterpret_cast<const Vec8*>(x + row * d);
  const Vec8* w_vec = reinterpret_cast<const Vec8*>(w);
  Vec8* y_row = reinterpret_cast<Vec8*>(y + row * d);

  Vec8 x_reg;
  float ss = 0.f;

  // For d = 128, d_vec = 16 -> lanes 0..15 active, lanes 16..31 idle (1 register pack)
  if (lane < d_vec) {
    x_reg = x_row[lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(x_reg.v[j]);
      ss += f.x * f.x + f.y * f.y;
    }
  }

  const float r = rsqrtf(warp_sum(ss) / d + eps);
  if (lane == 0) rstd[row] = r;

  if (lane < d_vec) {
    Vec8 w_reg = w_vec[lane];
    Vec8 y_reg;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 xf = __bfloat1622float2(x_reg.v[j]);
      // Match HF Qwen3RMSNorm rounding: bf16(x * rstd) * w
      bf162 n = __float22bfloat162_rn(make_float2(xf.x * r, xf.y * r));
      float2 nf = __bfloat1622float2(n);
      float2 wf = __bfloat1622float2(w_reg.v[j]);
      y_reg.v[j] = __float22bfloat162_rn(make_float2(nf.x * wf.x, nf.y * wf.y));
    }
    y_row[lane] = y_reg;
  }
}

template <int WARPS_PER_BLOCK>
__global__ void rmsnorm_bwd_qknorm_vec8(const bf16* __restrict__ dy, const bf16* __restrict__ x,
                                        const bf16* __restrict__ w, const float* __restrict__ rstd,
                                        bf16* __restrict__ dx, int64_t rows, int d) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = (int64_t)blockIdx.x * WARPS_PER_BLOCK + warp_id;
  if (row >= rows) return;

  const int d_vec = d >> 3;
  const Vec8* dy_row = reinterpret_cast<const Vec8*>(dy + row * d);
  const Vec8* x_row = reinterpret_cast<const Vec8*>(x + row * d);
  const Vec8* w_vec = reinterpret_cast<const Vec8*>(w);
  Vec8* dx_row = reinterpret_cast<Vec8*>(dx + row * d);

  const float r = rstd[row];
  Vec8 x_reg, g_reg_packed;
  float g_fp32[8];
  float dot = 0.f;

  if (lane < d_vec) {
    Vec8 dy_reg = dy_row[lane];
    x_reg = x_row[lane];
    Vec8 w_reg = w_vec[lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 dyf = __bfloat1622float2(dy_reg.v[j]);
      float2 wf = __bfloat1622float2(w_reg.v[j]);
      float2 xf = __bfloat1622float2(x_reg.v[j]);
      float gx = dyf.x * wf.x;
      float gy = dyf.y * wf.y;
      g_fp32[2 * j] = gx;
      g_fp32[2 * j + 1] = gy;
      dot += gx * xf.x + gy * xf.y;
    }
  }

  const float c = (warp_sum(dot) / d) * r * r * r;

  if (lane < d_vec) {
    Vec8 dx_reg;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 xf = __bfloat1622float2(x_reg.v[j]);
      float out_x = g_fp32[2 * j] * r - xf.x * c;
      float out_y = g_fp32[2 * j + 1] * r - xf.y * c;
      dx_reg.v[j] = __float22bfloat162_rn(make_float2(out_x, out_y));
    }
    dx_row[lane] = dx_reg;
  }
}


// 2. HIDDEN-DIM VECTORIZED KERNELS (d > 256, d % 8 == 0, 16-byte aligned)
// 1 block (T threads) per row. The first CACHE Vec8s of each thread stay in
// registers between the two passes: the loops over k are fully unrolled, so
// x_cache[k] has a compile-time index (a runtime index, e.g. x_cache[n++],
// would put the array in local memory). For d = 2560, T = 256: d_vec = 320,
// at most 2 Vec8s per thread -> one HBM read of x per pass, all cached.
// Columns past CACHE * T Vec8s (d > 4096 with CACHE = 2) are streamed again.

template <int T, int CACHE>
__global__ void rmsnorm_fwd_vec8(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                 bf16* __restrict__ y, float* __restrict__ rstd, int d, float eps) {
  const int d_vec = d >> 3;
  const size_t off = (size_t)blockIdx.x * d_vec;
  const Vec8* x_row = reinterpret_cast<const Vec8*>(x) + off;
  const Vec8* w_vec = reinterpret_cast<const Vec8*>(w);
  Vec8* y_row = reinterpret_cast<Vec8*>(y) + off;

  auto sumsq = [](const Vec8& v) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(v.v[j]);
      s += f.x * f.x + f.y * f.y;
    }
    return s;
  };
  auto store = [&](int i, const Vec8& xv, float r) {
    Vec8 wv = w_vec[i], yv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 xf = __bfloat1622float2(xv.v[j]);
      // as HF Qwen3RMSNorm: bf16(x * rstd), then * w
      float2 nf = __bfloat1622float2(__float22bfloat162_rn(make_float2(xf.x * r, xf.y * r)));
      float2 wf = __bfloat1622float2(wv.v[j]);
      yv.v[j] = __float22bfloat162_rn(make_float2(nf.x * wf.x, nf.y * wf.y));
    }
    y_row[i] = yv;
  };

  Vec8 x_cache[CACHE];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < CACHE; ++k) {
    const int i = threadIdx.x + k * T;
    if (i < d_vec) {
      x_cache[k] = x_row[i];
      ss += sumsq(x_cache[k]);
    }
  }
  for (int i = threadIdx.x + CACHE * T; i < d_vec; i += T) ss += sumsq(x_row[i]);

  const float r = rsqrtf(block_sum<T>(ss) / d + eps);
  if (threadIdx.x == 0) rstd[blockIdx.x] = r;

#pragma unroll
  for (int k = 0; k < CACHE; ++k) {
    const int i = threadIdx.x + k * T;
    if (i < d_vec) store(i, x_cache[k], r);
  }
  for (int i = threadIdx.x + CACHE * T; i < d_vec; i += T) store(i, x_row[i], r);
}

// g = dy * w;  dx = r * g - x * r^3 * mean(g * x)
template <int T, int CACHE>
__global__ void rmsnorm_bwd_vec8(const bf16* __restrict__ dy, const bf16* __restrict__ x,
                                 const bf16* __restrict__ w, const float* __restrict__ rstd,
                                 bf16* __restrict__ dx, int d) {
  const int d_vec = d >> 3;
  const size_t off = (size_t)blockIdx.x * d_vec;
  const Vec8* dy_row = reinterpret_cast<const Vec8*>(dy) + off;
  const Vec8* x_row = reinterpret_cast<const Vec8*>(x) + off;
  const Vec8* w_vec = reinterpret_cast<const Vec8*>(w);
  Vec8* dx_row = reinterpret_cast<Vec8*>(dx) + off;
  const float r = rstd[blockIdx.x];

  auto dot8 = [](const Vec8& dyv, const Vec8& xv, const Vec8& wv) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 dyf = __bfloat1622float2(dyv.v[j]);
      float2 xf = __bfloat1622float2(xv.v[j]);
      float2 wf = __bfloat1622float2(wv.v[j]);
      s += (dyf.x * wf.x) * xf.x + (dyf.y * wf.y) * xf.y;
    }
    return s;
  };
  auto store = [&](int i, const Vec8& dyv, const Vec8& xv, const Vec8& wv, float c) {
    Vec8 dxv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 dyf = __bfloat1622float2(dyv.v[j]);
      float2 xf = __bfloat1622float2(xv.v[j]);
      float2 wf = __bfloat1622float2(wv.v[j]);
      dxv.v[j] = __float22bfloat162_rn(
          make_float2((dyf.x * wf.x) * r - xf.x * c, (dyf.y * wf.y) * r - xf.y * c));
    }
    dx_row[i] = dxv;
  };

  Vec8 dy_cache[CACHE], x_cache[CACHE];  // w is shared by every row: L2-resident, not cached
  float dot = 0.f;
#pragma unroll
  for (int k = 0; k < CACHE; ++k) {
    const int i = threadIdx.x + k * T;
    if (i < d_vec) {
      dy_cache[k] = dy_row[i];
      x_cache[k] = x_row[i];
      dot += dot8(dy_cache[k], x_cache[k], w_vec[i]);
    }
  }
  for (int i = threadIdx.x + CACHE * T; i < d_vec; i += T) dot += dot8(dy_row[i], x_row[i], w_vec[i]);

  const float c = (block_sum<T>(dot) / d) * r * r * r;

#pragma unroll
  for (int k = 0; k < CACHE; ++k) {
    const int i = threadIdx.x + k * T;
    if (i < d_vec) store(i, dy_cache[k], x_cache[k], w_vec[i], c);
  }
  for (int i = threadIdx.x + CACHE * T; i < d_vec; i += T) store(i, dy_row[i], x_row[i], w_vec[i], c);
}

// 3. SCALAR FALLBACK KERNELS (d % 8 != 0 or pointers not 16-byte aligned)

template <int T>
__global__ void rmsnorm_fwd_scalar(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                   bf16* __restrict__ y, float* __restrict__ rstd, int d, float eps) {
  const size_t off = (size_t)blockIdx.x * d;
  x += off;
  y += off;
  float ss = 0.f;
  for (int i = threadIdx.x; i < d; i += T) {
    const float v = __bfloat162float(x[i]);
    ss += v * v;
  }
  const float r = rsqrtf(block_sum<T>(ss) / d + eps);
  if (threadIdx.x == 0) rstd[blockIdx.x] = r;
  for (int i = threadIdx.x; i < d; i += T) {
    const float n = __bfloat162float(__float2bfloat16(__bfloat162float(x[i]) * r));
    y[i] = __float2bfloat16(n * __bfloat162float(w[i]));
  }
}

template <int T>
__global__ void rmsnorm_bwd_scalar(const bf16* __restrict__ dy, const bf16* __restrict__ x,
                                   const bf16* __restrict__ w, const float* __restrict__ rstd,
                                   bf16* __restrict__ dx, int d) {
  const size_t off = (size_t)blockIdx.x * d;
  dy += off;
  x += off;
  dx += off;
  const float r = rstd[blockIdx.x];
  float dot = 0.f;
  for (int i = threadIdx.x; i < d; i += T)
    dot += __bfloat162float(dy[i]) * __bfloat162float(w[i]) * __bfloat162float(x[i]);
  const float c = block_sum<T>(dot) / d * r * r * r;
  for (int i = threadIdx.x; i < d; i += T) {
    const float g = __bfloat162float(dy[i]) * __bfloat162float(w[i]);
    dx[i] = __float2bfloat16(g * r - __bfloat162float(x[i]) * c);
  }
}

// 4. HOST LAUNCHERS

#define CHECK_BF16(t) \
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kBFloat16, \
              #t " must be a contiguous bf16 CUDA tensor")

static const bf16* in(const torch::Tensor& t) { return reinterpret_cast<const bf16*>(t.data_ptr<at::BFloat16>()); }
static bf16* out(torch::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr<at::BFloat16>()); }
static bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

constexpr int QK_WARPS = 8;   // rows per block for d <= 256
constexpr int HID_T = 256;    // threads per row for d > 256
constexpr int HID_CACHE = 2;  // Vec8s per thread kept in registers (d <= 4096)

std::vector<torch::Tensor> rmsnorm_fwd(torch::Tensor x, torch::Tensor w, double eps) {
  CHECK_BF16(x);
  CHECK_BF16(w);
  const int d = w.numel();
  TORCH_CHECK(d > 0 && x.size(-1) == d, "last dim of x must equal the weight's size");
  const int64_t rows = x.numel() / d;
  auto y = torch::empty_like(x);
  auto rstd = torch::empty({rows}, x.options().dtype(torch::kFloat32));
  if (rows == 0) return {y, rstd};
  auto stream = at::cuda::getCurrentCUDAStream();
  // rows start 16-byte aligned when the base is and d % 8 == 0
  const bool vec = d % 8 == 0 && aligned16(x.data_ptr()) && aligned16(w.data_ptr()) && aligned16(y.data_ptr());
  if (vec && d <= 256) {
    const int64_t blocks = (rows + QK_WARPS - 1) / QK_WARPS;
    rmsnorm_fwd_qknorm_vec8<QK_WARPS><<<blocks, QK_WARPS * 32, 0, stream>>>(
        in(x), in(w), out(y), rstd.data_ptr<float>(), rows, d, (float)eps);
  } else if (vec) {
    rmsnorm_fwd_vec8<HID_T, HID_CACHE><<<rows, HID_T, 0, stream>>>(in(x), in(w), out(y), rstd.data_ptr<float>(), d, (float)eps);
  } else if (d <= 256) {
    rmsnorm_fwd_scalar<32><<<rows, 32, 0, stream>>>(in(x), in(w), out(y), rstd.data_ptr<float>(), d, (float)eps);
  } else {
    rmsnorm_fwd_scalar<256><<<rows, 256, 0, stream>>>(in(x), in(w), out(y), rstd.data_ptr<float>(), d, (float)eps);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, rstd};
}

torch::Tensor rmsnorm_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor w, torch::Tensor rstd) {
  CHECK_BF16(dy);
  CHECK_BF16(x);
  CHECK_BF16(w);
  TORCH_CHECK(rstd.is_cuda() && rstd.is_contiguous() && rstd.scalar_type() == torch::kFloat32,
              "rstd must be a contiguous fp32 CUDA tensor");
  TORCH_CHECK(dy.sizes() == x.sizes(), "dy and x must have the same shape");
  const int d = w.numel();
  const int64_t rows = x.numel() / d;
  TORCH_CHECK(rstd.numel() == rows, "rstd must have one value per row");
  auto dx = torch::empty_like(x);
  if (rows == 0) return dx;
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool vec = d % 8 == 0 && aligned16(dy.data_ptr()) && aligned16(x.data_ptr()) &&
                   aligned16(w.data_ptr()) && aligned16(dx.data_ptr());
  if (vec && d <= 256) {
    const int64_t blocks = (rows + QK_WARPS - 1) / QK_WARPS;
    rmsnorm_bwd_qknorm_vec8<QK_WARPS><<<blocks, QK_WARPS * 32, 0, stream>>>(
        in(dy), in(x), in(w), rstd.data_ptr<float>(), out(dx), rows, d);
  } else if (vec) {
    rmsnorm_bwd_vec8<HID_T, HID_CACHE><<<rows, HID_T, 0, stream>>>(in(dy), in(x), in(w), rstd.data_ptr<float>(), out(dx), d);
  } else if (d <= 256) {
    rmsnorm_bwd_scalar<32><<<rows, 32, 0, stream>>>(in(dy), in(x), in(w), rstd.data_ptr<float>(), out(dx), d);
  } else {
    rmsnorm_bwd_scalar<256><<<rows, 256, 0, stream>>>(in(dy), in(x), in(w), rstd.data_ptr<float>(), out(dx), d);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dx;
}
