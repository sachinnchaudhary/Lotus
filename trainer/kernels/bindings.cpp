// Every Lotus trainer kernel, registered as one PyTorch extension.
#include <torch/extension.h>

std::vector<torch::Tensor> rmsnorm_fwd(torch::Tensor x, torch::Tensor w, double eps);
torch::Tensor rmsnorm_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor w, torch::Tensor rstd);
torch::Tensor swiglu_fwd(torch::Tensor g, torch::Tensor u);
std::vector<torch::Tensor> swiglu_bwd(torch::Tensor dh, torch::Tensor g, torch::Tensor u);
std::vector<torch::Tensor> logprob_fwd(torch::Tensor h, torch::Tensor w, torch::Tensor targets, double inv_temp,
                                       int64_t force_chunk);
torch::Tensor logprob_bwd(torch::Tensor dlogp, torch::Tensor h, torch::Tensor w, torch::Tensor targets,
                          torch::Tensor lse, double inv_temp, int64_t force_chunk);
std::vector<torch::Tensor> qk_rope_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor cos_t, torch::Tensor sin_t,
                                       double eps);
void qk_rope_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor w, torch::Tensor cos_t, torch::Tensor sin_t,
                 torch::Tensor rstd, torch::Tensor dx);
torch::Tensor swiglu_gu_fwd(torch::Tensor gu);
torch::Tensor swiglu_gu_bwd(torch::Tensor dh, torch::Tensor gu);
std::vector<torch::Tensor> lora_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor a, std::vector<torch::Tensor> bs,
                                    double scale);
std::vector<torch::Tensor> lora_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor w, torch::Tensor a,
                                    std::vector<torch::Tensor> bs, torch::Tensor xa, double scale);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rmsnorm_fwd", &rmsnorm_fwd, "RMSNorm forward -> (y, rstd)");
  m.def("rmsnorm_bwd", &rmsnorm_bwd, "RMSNorm backward -> dx (weight frozen)");
  m.def("swiglu_fwd", &swiglu_fwd, "SwiGLU forward: bf16(silu(g)) * u");
  m.def("swiglu_bwd", &swiglu_bwd, "SwiGLU backward -> (dg, du)");
  m.def("logprob_fwd", &logprob_fwd, "token log-probs through the lm_head -> (logp, lse)");
  m.def("logprob_bwd", &logprob_bwd, "token log-probs backward -> dh (lm_head frozen)");
  m.def("qk_rope_fwd", &qk_rope_fwd, "q/k RMSNorm + RoPE -> (y, rstd)");
  m.def("qk_rope_bwd", &qk_rope_bwd, "q/k RMSNorm + RoPE backward into dx (may be token-strided; weight frozen)");
  m.def("swiglu_gu_fwd", &swiglu_gu_fwd, "SwiGLU on the fused gate|up output [N, 2I] -> h [N, I]");
  m.def("swiglu_gu_bwd", &swiglu_gu_bwd, "fused-layout SwiGLU backward -> dgu [N, 2I]");
  m.def("lora_fwd", &lora_fwd, "fused LoRA projection group -> (y, xa)");
  m.def("lora_bwd", &lora_bwd, "fused LoRA projection group backward -> [dx, dA, dB...]");
}
