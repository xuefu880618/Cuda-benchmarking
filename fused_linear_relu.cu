#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>

// CUDA ReLU kernel
__global__ void relu_kernel(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = data[idx];
        data[idx] = val > 0.0f ? val : 0.0f;
    }
}

// Wrapper to launch relu kernel
void relu_cuda(float* data, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    relu_kernel<<<blocks, threads>>>(data, size);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA kernel error: %s\n", cudaGetErrorString(err));
    }
}

// Three layer Linear + ReLU forward
void fused_linear_relu_forward_three_layers(
    torch::Tensor input,        // [M, K1]
    torch::Tensor weight1,      // [K1, N1]
    torch::Tensor weight2,      // [N1, N2]
    torch::Tensor weight3,      // [N2, N3]
    torch::Tensor output        // [M, N3]
) {
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(weight1.is_contiguous(), "weight1 must be contiguous");
    TORCH_CHECK(weight2.is_contiguous(), "weight2 must be contiguous");
    TORCH_CHECK(weight3.is_contiguous(), "weight3 must be contiguous");
    TORCH_CHECK(output.is_contiguous(), "output must be contiguous");

    int M = input.size(0);
    int K1 = input.size(1);
    int N1 = weight1.size(1);
    int N2 = weight2.size(1);
    int N3 = weight3.size(1);

    TORCH_CHECK(weight1.size(0) == K1, "weight1 size mismatch");
    TORCH_CHECK(weight2.size(0) == N1, "weight2 size mismatch");
    TORCH_CHECK(weight3.size(0) == N2, "weight3 size mismatch");
    TORCH_CHECK(output.size(0) == M && output.size(1) == N3, "output size mismatch");

    auto options = input.options();
    torch::Tensor out1 = torch::empty({M, N1}, options);
    torch::Tensor out2 = torch::empty({M, N2}, options);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    static cublasHandle_t handle = nullptr;
    if (handle == nullptr) {
        cublasCreate(&handle);
    }



    // Layer 1: out1 = input × weight1
    cublasSgemm(handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N1, M, K1,
        &alpha,
        weight1.data_ptr<float>(), N1,
        input.data_ptr<float>(), K1,
        &beta,
        out1.data_ptr<float>(), N1);
    relu_cuda(out1.data_ptr<float>(), M * N1);

    // Layer 2: out2 = out1 × weight2
    cublasSgemm(handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N2, M, N1,
        &alpha,
        weight2.data_ptr<float>(), N2,
        out1.data_ptr<float>(), N1,
        &beta,
        out2.data_ptr<float>(), N2);
    relu_cuda(out2.data_ptr<float>(), M * N2);

    // Layer 3: output = out2 × weight3
    cublasSgemm(handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N3, M, N2,
        &alpha,
        weight3.data_ptr<float>(), N3,
        out2.data_ptr<float>(), N2,
        &beta,
        output.data_ptr<float>(), N3);
    relu_cuda(output.data_ptr<float>(), M * N3);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_three_layers", &fused_linear_relu_forward_three_layers,
        "Fused 3-Layer Linear + ReLU (cuBLAS + ReLU)");
}
