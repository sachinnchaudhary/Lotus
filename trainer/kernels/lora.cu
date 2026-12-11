// A group of LoRA projections sharing one input, fused (Qwen3: q|k|v and
// gate|up; o and down are groups of one):
//   y[:, slice_i] = x @ W_i^T + s * (x @ A_i^T) @ B_i^T
// with the frozen base weights concatenated, W = [W_1; W_2; ...] [Out, in],
// and the adapters' A concatenated, A = [A_1; A_2; ...] [R = members * r, in].
//
// Forward, 2 + members GEMMs:
//   y  = x @ W^T                       one GEMM over every member (x read once)
//   xa = x @ A^T                       one GEMM over every member's A
//   y[:, slice_i] += s * xa_i @ B_i^T  accumulated in place (beta = 1, strided C)
// Backward (dy [N, Out]), 3 + 2 * members GEMMs:
//   dx   = dy @ W                      one GEMM, K = Out
//   dyb_i = dy[:, slice_i] @ B_i       [N, r] each, into one [N, R] buffer
//   dx  += s * dyb @ A                 accumulated in place, K = R
//   dB_i = s * dy[:, slice_i]^T @ xa_i fp32
//   dA   = s * dyb^T @ x               fp32, every member at once
//
// Compute in bf16 (tensor cores), fp32 accumulation; the adapters' fp32
// master weights get fp32 gradients straight from cuBLAS. No activation is
// ever cast to fp32 (PEFT with fp32 adapters casts every input).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "cublas_util.h"
#include <vector>

namespace {

#define CHECK_2D(t, dt)                                                                     \
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.dim() == 2 && t.scalar_type() == dt, \
              #t " must be a contiguous 2-D CUDA tensor of the expected dtype")

struct Group {
  int64_t n, in, out_total, r, members;
  std::vector<int64_t> offset;  // each member's first output column
};

Group check_group(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& a,
                  const std::vector<torch::Tensor>& bs) {
  CHECK_2D(x, torch::kBFloat16);
  CHECK_2D(w, torch::kBFloat16);
  CHECK_2D(a, torch::kBFloat16);
  TORCH_CHECK(!bs.empty(), "a LoRA group needs at least one member");
  Group g{x.size(0), x.size(1), w.size(0), bs[0].size(1), (int64_t)bs.size(), {}};
  TORCH_CHECK(w.size(1) == g.in && a.size(1) == g.in, "W and A must have x's input width");
  TORCH_CHECK(a.size(0) == g.members * g.r, "A must stack every member's rank-r A");
  int64_t off = 0;
  for (const auto& b : bs) {
    CHECK_2D(b, torch::kBFloat16);
    TORCH_CHECK(b.size(1) == g.r, "every member's B must have the same rank");
    g.offset.push_back(off);
    off += b.size(0);
  }
  TORCH_CHECK(off == g.out_total, "the members' B rows must add up to W's rows");
  return g;
}

}  // namespace

// -> (y [N, Out] bf16, xa [N, R] bf16: saved for backward)
std::vector<torch::Tensor> lora_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor a, std::vector<torch::Tensor> bs,
                                    double scale) {
  const Group g = check_group(x, w, a, bs);
  auto y = torch::empty({g.n, g.out_total}, x.options());
  auto xa = torch::empty({g.n, g.members * g.r}, x.options());
  if (g.n == 0) return {y, xa};
  auto h = own_handle(at::cuda::getCurrentCUDAStream());
  const int N = (int)g.n, IN = (int)g.in, OUT = (int)g.out_total, R = (int)(g.members * g.r), r = (int)g.r;
  // y = x @ W^T
  gemm_rm(h, false, true, N, OUT, IN, 1.f, x.data_ptr(), CUDA_R_16BF, IN, w.data_ptr(), CUDA_R_16BF, IN, 0.f,
          y.data_ptr(), CUDA_R_16BF, OUT);
  // xa = x @ A^T
  gemm_rm(h, false, true, N, R, IN, 1.f, x.data_ptr(), CUDA_R_16BF, IN, a.data_ptr(), CUDA_R_16BF, IN, 0.f,
          xa.data_ptr(), CUDA_R_16BF, R);
  // y[:, slice_i] += s * xa_i @ B_i^T
  auto* y_p = static_cast<at::BFloat16*>(y.data_ptr());
  auto* xa_p = static_cast<at::BFloat16*>(xa.data_ptr());
  for (int64_t i = 0; i < g.members; ++i) {
    gemm_rm(h, false, true, N, (int)bs[i].size(0), r, (float)scale, xa_p + i * r, CUDA_R_16BF, R, bs[i].data_ptr(),
            CUDA_R_16BF, r, 1.f, y_p + g.offset[i], CUDA_R_16BF, OUT);
  }
  return {y, xa};
}

// -> [dx [N, in] bf16, dA [R, in] fp32, dB_1 [out_1, r] fp32, ...]
std::vector<torch::Tensor> lora_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor w, torch::Tensor a,
                                    std::vector<torch::Tensor> bs, torch::Tensor xa, double scale) {
  const Group g = check_group(x, w, a, bs);
  CHECK_2D(dy, torch::kBFloat16);
  CHECK_2D(xa, torch::kBFloat16);
  TORCH_CHECK(dy.size(0) == g.n && dy.size(1) == g.out_total, "dy must be [N, Out]");
  TORCH_CHECK(xa.size(0) == g.n && xa.size(1) == g.members * g.r, "xa must be [N, R]");
  const int N = (int)g.n, IN = (int)g.in, OUT = (int)g.out_total, R = (int)(g.members * g.r), r = (int)g.r;
  const auto f32 = x.options().dtype(torch::kFloat32);
  auto dx = torch::empty_like(x);
  auto da = torch::empty({R, IN}, f32);  // (written with beta = 0)
  std::vector<torch::Tensor> out{dx, da};
  for (const auto& b : bs) out.push_back(torch::empty({b.size(0), r}, f32));
  if (g.n == 0) {  // no rows: every gradient is 0
    for (auto& t : out) t.zero_();
    return out;
  }
  auto h = own_handle(at::cuda::getCurrentCUDAStream());
  auto dyb = torch::empty({g.n, R}, x.options());
  auto* dy_p = static_cast<at::BFloat16*>(dy.data_ptr());
  auto* xa_p = static_cast<at::BFloat16*>(xa.data_ptr());
  auto* dyb_p = static_cast<at::BFloat16*>(dyb.data_ptr());
  const float s = (float)scale;

  // dx = dy @ W
  gemm_rm(h, false, false, N, IN, OUT, 1.f, dy.data_ptr(), CUDA_R_16BF, OUT, w.data_ptr(), CUDA_R_16BF, IN, 0.f,
          dx.data_ptr(), CUDA_R_16BF, IN);
  for (int64_t i = 0; i < g.members; ++i) {
    const int out_i = (int)bs[i].size(0);
    // dyb_i = dy[:, slice_i] @ B_i
    gemm_rm(h, false, false, N, r, out_i, 1.f, dy_p + g.offset[i], CUDA_R_16BF, OUT, bs[i].data_ptr(), CUDA_R_16BF,
            r, 0.f, dyb_p + i * r, CUDA_R_16BF, R);
    // dB_i = s * dy[:, slice_i]^T @ xa_i   (fp32)
    gemm_rm(h, true, false, out_i, r, N, s, dy_p + g.offset[i], CUDA_R_16BF, OUT, xa_p + i * r, CUDA_R_16BF, R, 0.f,
            out[2 + i].data_ptr(), CUDA_R_32F, r);
  }
  // dx += s * dyb @ A
  gemm_rm(h, false, false, N, IN, R, s, dyb.data_ptr(), CUDA_R_16BF, R, a.data_ptr(), CUDA_R_16BF, IN, 1.f,
          dx.data_ptr(), CUDA_R_16BF, IN);
  // dA = s * dyb^T @ x   (fp32)
  gemm_rm(h, true, false, R, IN, N, s, dyb.data_ptr(), CUDA_R_16BF, R, x.data_ptr(), CUDA_R_16BF, IN, 0.f,
          da.data_ptr(), CUDA_R_32F, IN);
  return out;
}
