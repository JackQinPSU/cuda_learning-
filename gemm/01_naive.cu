#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>


#define CUDA_CHECK(call) do {\
    cudaError_t err = call; \
    if (err != cudaSuccess) {   \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",    \
            __FILE__, __LINE__, cudaGetErrorString(err) \
        ); \
        exit(EXIT_FAILURE); \
    }   \
} while (0)

// C = alpha * A * B + beta * C
// row-major;  A: M x K,  B: K x N,  C: M x N
// one thread computes one element of C
__global__ void gemmNaive(int M, int N, int K, float alpha,
                          const float* A, const float* B,
                          float beta, float* C) {
    // TODO 1: global column (x) and row (y) of this thread
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // TODO 2: return if this thread is outside of C
    if (row >= M || col >= N) {
        return ;
    }
    
    // TODO 3: dot product of A's row and B's column (loop over k)
    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        sum += A[row * K + k] * B[k * N + col];
    }
    // TODO 4: write C = alpha * sum + beta * C  (do not read C when beta == 0)
    int idx = row * N + col;
    if (beta == 0.0f) {
        C[idx] = alpha * sum;
    } else {
        C[idx] = alpha * sum + beta * C[idx];
    }
}

// CPU reference
void gemmCPU(int M, int N, int K, float alpha,
             const float* A, const float* B, float beta, float* C) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = (beta == 0.0f) ? alpha * sum
                                          : alpha * sum + beta * C[i * N + j];
        }
    }
}

// compare with the CPU result, report the first wrong element
bool verify(int M, int N, const float* got, const float* expected) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float g = got[i * N + j], e = expected[i * N + j];
            float err = fabsf(g - e) / fmaxf(1.0f, fabsf(e));
            if (!(err <= 1e-4f)) {      // written this way so NaN also fails
                printf("  first mismatch at C[%d][%d]: got %f, expected %f\n", i, j, g, e);
                return false;
            }
        }
    }
    return true;
}

bool runTest(int M, int N, int K, float alpha, float beta) {
    size_t bytesA = (size_t)M * K * sizeof(float);
    size_t bytesB = (size_t)K * N * sizeof(float);
    size_t bytesC = (size_t)M * N * sizeof(float);

    float* h_a = (float*)malloc(bytesA);
    float* h_b = (float*)malloc(bytesB);
    float* h_c = (float*)malloc(bytesC);    // GPU result
    float* ref = (float*)malloc(bytesC);    // CPU result

    for (int i = 0; i < M * K; i++) h_a[i] = (float)rand() / RAND_MAX;
    for (int i = 0; i < K * N; i++) h_b[i] = (float)rand() / RAND_MAX;
    for (int i = 0; i < M * N; i++) {
        // beta == 0: C starts as NaN, so reading it (or skipping an element) fails
        h_c[i] = ref[i] = (beta == 0.0f) ? NAN : (float)rand() / RAND_MAX;
    }

    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytesA));
    CUDA_CHECK(cudaMalloc(&d_b, bytesB));
    CUDA_CHECK(cudaMalloc(&d_c, bytesC));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytesB, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c, bytesC, cudaMemcpyHostToDevice));



    // TODO 5: 2D block and grid (dim3), round up
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    // TODO 6: launch gemmNaive, check cudaGetLastError, then cudaDeviceSynchronize
    gemmNaive<<<grid, block>>>(M, N, K, alpha, d_a, d_b, beta, d_c);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());


  

    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytesC, cudaMemcpyDeviceToHost));
    gemmCPU(M, N, K, alpha, h_a, h_b, beta, ref);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    int reps = 10;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        gemmNaive<<<grid, block>>>(M, N, K, alpha, d_a, d_b, beta, d_c);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    ms /= reps;
    double gflops = 2.0 * M * N * K / (ms * 1e6);

    // run cuBLAS on the same inputs
    cublasHandle_t handle;
    cublasCreate(&handle);

    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, 
                &alpha, d_b, N, d_a, K, &beta, d_c, N);     // warmup

    cudaEventRecord(start);
    for (int i = 0; i < reps; i++) 
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                    &alpha, d_b, N, d_a, K, &beta, d_c, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float msCublas;
    cudaEventElapsedTime(&msCublas, start, stop);
    msCublas /= reps;
    double gflopsCublas = 2.0 * M * N * K / (msCublas * 1e6);

    cublasDestroy(handle);



    cudaEventDestroy(start);
    cudaEventDestroy(stop);



    bool ok = verify(M, N, h_c, ref);

    printf("[%s] M=%d N=%d K=%d, mine %.1f GFLOPS, cuBLAS %.1f GFLOPS (%.0f%%)\n",
       ok ? "PASS" : "FAIL", M, N, K, gflops, gflopsCublas,
       100.0 * gflops / gflopsCublas);
    printf("[%s] M=%d N=%d K=%d alpha=%.1f beta=%.1f, GPU %.3f ms, %.1f GFLOPS\n",
           ok ? "PASS" : "FAIL", M, N, K, alpha, beta, ms, gflops);




    free(h_a); free(h_b); free(h_c); free(ref);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    return ok;
}

int main() {
    bool ok = true;
    ok &= runTest(2, 2, 3, 1.0f, 0.0f);         // tiny, easy to debug
    ok &= runTest(37, 53, 71, 1.0f, 0.0f);      // not square, not a multiple of 16
    ok &= runTest(100, 7, 300, 2.0f, 0.5f);     // alpha and beta
    ok &= runTest(512, 512, 512, 1.0f, 0.0f);   // larger, for timing
    ok &= runTest(2048, 2048, 2048, 1.0f, 0.0f);
    printf(ok ? "all tests passed\n" : "some tests failed\n");
    return ok ? 0 : 1;
}
