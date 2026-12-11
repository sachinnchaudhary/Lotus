// cuBLAS for the Lotus trainer kernels: our own handle, and a row-major GEMM.
#pragma once
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cublas_v2.h>

#define CUBLAS_CHECK(x)                                                           \
  do {                                                                            \
    const cublasStatus_t st_ = (x);                                               \
    TORCH_CHECK(st_ == CUBLAS_STATUS_SUCCESS, "cuBLAS error ", (int)st_, ": " #x); \
  } while (0)

// Our own handle, from the cuBLAS this extension links: PyTorch's handle
// (at::cuda::getCurrentCUDABlasHandle) belongs to the cuBLAS inside the torch
// wheel, which can be a different library than ours -- a handle from one is
// invalid in the other (CUBLAS_STATUS_NOT_INITIALIZED). One per device and
// thread (inline: one instance across every .cu); bound to PyTorch's current
// stream on every call, so ordering with PyTorch's own work is unchanged.
inline cublasHandle_t own_handle(cudaStream_t stream) {
  static thread_local cublasHandle_t handle = nullptr;
  static thread_local int device = -1;
  int cur = 0;
  C10_CUDA_CHECK(cudaGetDevice(&cur));
  if (handle == nullptr || device != cur) {
    if (handle != nullptr) cublasDestroy(handle);
    handle = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));
    device = cur;
  }
  CUBLAS_CHECK(cublasSetStream(handle, stream));
  return handle;
}

// Row-major C[M, N] = alpha * op(A)[M, K] @ op(B)[K, N] + beta * C, fp32
// accumulation. lda / ldb / ldc: row strides as stored (A is stored [M, K],
// or [K, M] when ta; B is stored [K, N], or [N, K] when tb). A row-major
// matrix is its column-major transpose, so this is cuBLAS's C^T = op(B)^T op(A)^T.
inline void gemm_rm(cublasHandle_t h, bool ta, bool tb, int M, int N, int K, float alpha, const void* A,
                    cudaDataType_t at, int lda, const void* B, cudaDataType_t bt, int ldb, float beta, void* C,
                    cudaDataType_t ct, int ldc) {
  if (M == 0 || N == 0) return;
  CUBLAS_CHECK(cublasGemmEx(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B, bt,
                            ldb, A, at, lda, &beta, C, ct, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
