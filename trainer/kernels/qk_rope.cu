// Qwen3 attention's q / k prologue, fused: per head-row (head_dim = 128)
//   n = bf16(w * bf16(x * rstd))                      (q_norm / k_norm, RMSNorm)
//   y = bf16(bf16(n * cos) + bf16(rotate_half(n) * sin))   (RoPE, NeoX halves)
// exactly HF's roundings (Qwen3RMSNorm, apply_rotary_pos_emb with bf16
// cos / sin). One read of x, one write of y; HF does this in ~10 kernels.
//
// Layout: x [tokens, heads, 128] with any token stride (it can be the q or k
// columns of the fused q|k|v projection output), cos / sin
// [tokens, 64] bf16 (one row per token's position: packed varlen sequences
// just restart their positions). Half a warp per head-row: 16 lanes x 8
// elements, 16-byte I/O; element i's RoPE partner i +- 64 sits 8 lanes away,
// so it arrives by one shuffle (xor 8) -- no shared memory. 16 rows / block.
//
// Backward (weight frozen): dn = R^T dy (the inverse rotation, same shuffle),
//   g = dn * w,  dx = rstd * g - x * rstd^3 * mean(g * x).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

constexpr int D = 128;                       // head_dim
constexpr int LANES = 16;                    // lanes per row: 16 x 8 elements
constexpr int ROWS = 16;                     // rows per block
constexpr int THREADS = LANES * ROWS;        // 256
constexpr int PARTNER = D / 2 / 8;           // lanes between i and i + 64: 8

struct alignas(16) Vec8 {
  bf162 v[4];
};

__device__ __forceinline__ float rb(float v) { return __bfloat162float(__float2bfloat16(v)); }

__device__ __forceinline__ void unpack(const Vec8& p, float (&f)[8]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 t = __bfloat1622float2(p.v[j]);
    f[2 * j] = t.x;
    f[2 * j + 1] = t.y;
  }
}

__device__ __forceinline__ Vec8 pack(const float (&f)[8]) {
  Vec8 p;
#pragma unroll
  for (int j = 0; j < 4; ++j) p.v[j] = __floats2bfloat162_rn(f[2 * j], f[2 * j + 1]);
  return p;
}

// sum over this row's 16 lanes (the half-warp `mask`)
__device__ __forceinline__ float half_warp_sum(float v, unsigned mask) {
#pragma unroll
  for (int o = LANES / 2; o > 0; o >>= 1) v += __shfl_xor_sync(mask, v, o);
  return v;
}

__global__ void __launch_bounds__(THREADS) qk_rope_fwd_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                                             const bf16* __restrict__ cos_t,
                                                             const bf16* __restrict__ sin_t, bf16* __restrict__ y,
                                                             float* __restrict__ rstd, int64_t rows, int heads,
                                                             int64_t ld_x, float eps) {
  const int lane = threadIdx.x & (LANES - 1);
  const int64_t row = (int64_t)blockIdx.x * ROWS + (threadIdx.x / LANES);
  if (row >= rows) return;  // the whole half-warp leaves together
  const unsigned mask = 0xFFFFu << (16 * ((threadIdx.x >> 4) & 1));
  const int64_t token = row / heads, head = row - token * heads;
  const bool first = lane < PARTNER;  // elements 0..63 (else 64..127)

  float xf[8], wf[8], c[8], s[8];
  unpack(reinterpret_cast<const Vec8*>(x + token * ld_x + head * D)[lane], xf);
  unpack(reinterpret_cast<const Vec8*>(w)[lane], wf);
  // this lane's 8 positions within the half: (lane % 8) * 8 ...
  unpack(reinterpret_cast<const Vec8*>(cos_t + token * (D / 2))[lane & (PARTNER - 1)], c);
  unpack(reinterpret_cast<const Vec8*>(sin_t + token * (D / 2))[lane & (PARTNER - 1)], s);

  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) ss += xf[k] * xf[k];
  const float r = rsqrtf(half_warp_sum(ss, mask) / D + eps);
  if (lane == 0) rstd[row] = r;

  float n[8], out[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) n[k] = rb(rb(xf[k] * r) * wf[k]);  // as Qwen3RMSNorm
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float p = __shfl_xor_sync(mask, n[k], PARTNER);  // element i -+ 64
    const float rot = first ? -p : p;                        // rotate_half: cat(-x2, x1)
    out[k] = rb(n[k] * c[k]) + rb(rot * s[k]);
  }
  reinterpret_cast<Vec8*>(y + row * D)[lane] = pack(out);
}

__global__ void __launch_bounds__(THREADS) qk_rope_bwd_kernel(const bf16* __restrict__ dy, const bf16* __restrict__ x,
                                                             const bf16* __restrict__ w,
                                                             const bf16* __restrict__ cos_t,
                                                             const bf16* __restrict__ sin_t,
                                                             const float* __restrict__ rstd, bf16* __restrict__ dx,
                                                             int64_t rows, int heads, int64_t ld_x, int64_t ld_dx) {
  const int lane = threadIdx.x & (LANES - 1);
  const int64_t row = (int64_t)blockIdx.x * ROWS + (threadIdx.x / LANES);
  if (row >= rows) return;
  const unsigned mask = 0xFFFFu << (16 * ((threadIdx.x >> 4) & 1));
  const int64_t token = row / heads, head = row - token * heads;
  const bool first = lane < PARTNER;

  float dyf[8], xf[8], wf[8], c[8], s[8];
  unpack(reinterpret_cast<const Vec8*>(dy + row * D)[lane], dyf);
  unpack(reinterpret_cast<const Vec8*>(x + token * ld_x + head * D)[lane], xf);
  unpack(reinterpret_cast<const Vec8*>(w)[lane], wf);
  unpack(reinterpret_cast<const Vec8*>(cos_t + token * (D / 2))[lane & (PARTNER - 1)], c);
  unpack(reinterpret_cast<const Vec8*>(sin_t + token * (D / 2))[lane & (PARTNER - 1)], s);
  const float r = rstd[row];

  // inverse rotation: dn_i = dy_i c + dy_{i+64} s;  dn_{i+64} = dy_{i+64} c - dy_i s
  float g[8], dot = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float p = __shfl_xor_sync(mask, dyf[k], PARTNER);
    const float dn = first ? fmaf(dyf[k], c[k], p * s[k]) : fmaf(dyf[k], c[k], -p * s[k]);
    g[k] = dn * wf[k];
    dot += g[k] * xf[k];
  }
  const float c3 = half_warp_sum(dot, mask) / D * r * r * r;
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = g[k] * r - xf[k] * c3;
  reinterpret_cast<Vec8*>(dx + token * ld_dx + head * D)[lane] = pack(o);
}

#define CHECK_BF16(t) \
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kBFloat16, \
              #t " must be a contiguous bf16 CUDA tensor")

const bf16* in(const torch::Tensor& t) { return reinterpret_cast<const bf16*>(t.data_ptr<at::BFloat16>()); }
bf16* out(torch::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr<at::BFloat16>()); }
bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

// x [tokens, heads, 128], heads and elements contiguous, any token stride
// (16-byte aligned); w [128]; cos / sin [tokens, 64] -> rows = tokens * heads
void check_strided(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.dim() == 3 && t.size(2) == D &&
                  t.stride(2) == 1 && t.stride(1) == D && t.stride(0) % 8 == 0 && aligned16(t.data_ptr()),
              name, ": bf16 CUDA [tokens, heads, 128] with contiguous heads, 16-byte aligned rows");
}

int64_t check_args(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& cos_t,
                   const torch::Tensor& sin_t) {
  check_strided(x, "x");
  CHECK_BF16(w);
  CHECK_BF16(cos_t);
  CHECK_BF16(sin_t);
  TORCH_CHECK(w.numel() == D, "w [128] expected");
  TORCH_CHECK(cos_t.dim() == 2 && cos_t.size(0) == x.size(0) && cos_t.size(1) == D / 2 &&
                  sin_t.sizes() == cos_t.sizes(),
              "cos / sin [tokens, 64] expected");
  TORCH_CHECK(aligned16(w.data_ptr()) && aligned16(cos_t.data_ptr()) && aligned16(sin_t.data_ptr()),
              "qk_rope: tensors must be 16-byte aligned");
  return x.size(0) * x.size(1);
}

}  // namespace

// -> (y [tokens, heads, 128] bf16 contiguous, rstd [rows] fp32)
std::vector<torch::Tensor> qk_rope_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor cos_t, torch::Tensor sin_t,
                                       double eps) {
  const int64_t rows = check_args(x, w, cos_t, sin_t);
  auto y = torch::empty({x.size(0), x.size(1), D}, x.options());
  auto rstd = torch::empty({rows}, x.options().dtype(torch::kFloat32));
  if (rows == 0) return {y, rstd};
  qk_rope_fwd_kernel<<<(rows + ROWS - 1) / ROWS, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      in(x), in(w), in(cos_t), in(sin_t), out(y), rstd.data_ptr<float>(), rows, (int)x.size(1), x.stride(0),
      (float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, rstd};
}

// writes dx (x's shape, any token stride: e.g. the q or k columns of the
// fused q|k|v gradient)
void qk_rope_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor w, torch::Tensor cos_t, torch::Tensor sin_t,
                 torch::Tensor rstd, torch::Tensor dx) {
  const int64_t rows = check_args(x, w, cos_t, sin_t);
  CHECK_BF16(dy);
  check_strided(dx, "dx");
  TORCH_CHECK(dy.sizes() == x.sizes() && dx.sizes() == x.sizes() && aligned16(dy.data_ptr()),
              "dy and dx: x's shape (dy contiguous, 16-byte aligned)");
  TORCH_CHECK(rstd.is_cuda() && rstd.is_contiguous() && rstd.scalar_type() == torch::kFloat32 && rstd.numel() == rows,
              "rstd: one fp32 per row");
  if (rows == 0) return;
  qk_rope_bwd_kernel<<<(rows + ROWS - 1) / ROWS, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      in(dy), in(x), in(w), in(cos_t), in(sin_t), rstd.data_ptr<float>(), out(dx), rows, (int)x.size(1), x.stride(0),
      dx.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
