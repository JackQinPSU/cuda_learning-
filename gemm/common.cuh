// Shared test + benchmark harness for every GEMM version.
//
// A version file only needs:
//   1. its kernel
//   2. a launch function with the GemmFn signature below (sets grid/block, launches)
//   3. int main() { return runAll("02_tiled", launchTiled); }
//
// runAll then
//   - checks small, awkward sizes against a CPU reference
//   - sweeps square sizes, checks each against cuBLAS, times both
//   - prints a table and saves results/<name>.csv (+ results/cublas.csv)
#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/stat.h>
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

// cuBLAS returns its own error type, so it needs its own check
#define CUBLAS_CHECK(call) do {\
    cublasStatus_t st = call; \
    if (st != CUBLAS_STATUS_SUCCESS) {   \
        fprintf(stderr, "cuBLAS error at %s:%d: status %d\n",    \
            __FILE__, __LINE__, (int)st \
        ); \
        exit(EXIT_FAILURE); \
    }   \
} while (0)

// Every version provides a function like this. It only launches the kernel:
// no copies, no synchronize. A, B and C are GPU pointers.
typedef void (*GemmFn)(int M, int N, int K, float alpha,
                       const float* A, const float* B, float beta, float* C);

// ---------------------------------------------------------------- cuBLAS

static cublasHandle_t g_cublas;

// cuBLAS is column-major. Row-major C = A * B is the same memory as
// column-major C^T = B^T * A^T, so swap A/B and M/N.
static void gemmCublas(int M, int N, int K, float alpha,
                       const float* A, const float* B, float beta, float* C) {
    CUBLAS_CHECK(cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K,
                             &alpha, B, N,
                                     A, K,
                             &beta,  C, N));
}

// ---------------------------------------------------------------- helpers

// CPU reference (slow, only used for the small correctness tests)
static void gemmCPU(int M, int N, int K, float alpha,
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

static void fillRandom(float* x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = (float)rand() / RAND_MAX;
}

// compare two M x N results, report the first wrong element
static bool verify(int M, int N, const float* got, const float* expected, float tol) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float g = got[(size_t)i * N + j], e = expected[(size_t)i * N + j];
            float err = fabsf(g - e) / fmaxf(1.0f, fabsf(e));
            if (!(err <= tol)) {      // written this way so NaN also fails
                printf("  first mismatch at C[%d][%d]: got %f, expected %f\n", i, j, g, e);
                return false;
            }
        }
    }
    return true;
}

// average milliseconds for one call, timed with CUDA events
static float timeMs(GemmFn gemm, int M, int N, int K, float alpha,
                    const float* A, const float* B, float beta, float* C) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // warm-up, also used to pick how many times to repeat
    CUDA_CHECK(cudaEventRecord(start));
    gemm(M, N, K, alpha, A, B, beta, C);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    float once;
    CUDA_CHECK(cudaEventElapsedTime(&once, start, stop));

    // repeat for about 200 ms in total: many runs for fast sizes, few for slow ones
    int reps = (int)(200.0f / fmaxf(once, 1e-3f));
    if (reps < 5)    reps = 5;
    if (reps > 1000) reps = 1000;

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < reps; i++)
        gemm(M, N, K, alpha, A, B, beta, C);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float total;
    CUDA_CHECK(cudaEventElapsedTime(&total, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return total / reps;
}

static double gflopsOf(int M, int N, int K, float ms) {
    return 2.0 * M * N * K / (ms * 1e6);
}

// ---------------------------------------------------------------- correctness

// small, awkward sizes against the CPU: tiny, not multiples of 16/32/64, alpha/beta
static bool checkSmall(GemmFn gemm, int M, int N, int K, float alpha, float beta) {
    size_t nA = (size_t)M * K, nB = (size_t)K * N, nC = (size_t)M * N;
    float* h_a = (float*)malloc(nA * sizeof(float));
    float* h_b = (float*)malloc(nB * sizeof(float));
    float* h_c = (float*)malloc(nC * sizeof(float));
    float* ref = (float*)malloc(nC * sizeof(float));
    fillRandom(h_a, nA);
    fillRandom(h_b, nB);
    for (size_t i = 0; i < nC; i++) {
        // beta == 0: C starts as NaN, so reading it (or skipping an element) fails
        h_c[i] = ref[i] = (beta == 0.0f) ? NAN : (float)rand() / RAND_MAX;
    }

    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, nA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, nB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, nC * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, nA * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, nB * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c, nC * sizeof(float), cudaMemcpyHostToDevice));

    gemm(M, N, K, alpha, d_a, d_b, beta, d_c);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_c, d_c, nC * sizeof(float), cudaMemcpyDeviceToHost));

    gemmCPU(M, N, K, alpha, h_a, h_b, beta, ref);
    bool ok = verify(M, N, h_c, ref, 1e-4f);
    printf("  [%s] M=%d N=%d K=%d alpha=%.1f beta=%.1f\n",
           ok ? "PASS" : "FAIL", M, N, K, alpha, beta);

    free(h_a); free(h_b); free(h_c); free(ref);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    return ok;
}

// ---------------------------------------------------------------- benchmark

// one square size: check against cuBLAS, then time both
static bool benchSize(const char* name, GemmFn gemm, int n, FILE* csvMine, FILE* csvCublas) {
    size_t count = (size_t)n * n;
    size_t bytes = count * sizeof(float);
    float alpha = 1.0f, beta = 0.0f;

    float* h_a   = (float*)malloc(bytes);
    float* h_b   = (float*)malloc(bytes);
    float* h_c   = (float*)malloc(bytes);
    float* h_ref = (float*)malloc(bytes);
    fillRandom(h_a, count);
    fillRandom(h_b, count);
    for (size_t i = 0; i < count; i++) h_c[i] = NAN;   // catches skipped elements

    float *d_a, *d_b, *d_c, *d_ref;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMalloc(&d_ref, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c, bytes, cudaMemcpyHostToDevice));

    // correctness: compare with cuBLAS (the CPU would take minutes at 4096)
    gemm(n, n, n, alpha, d_a, d_b, beta, d_c);
    CUDA_CHECK(cudaGetLastError());
    gemmCublas(n, n, n, alpha, d_a, d_b, beta, d_ref);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref, d_ref, bytes, cudaMemcpyDeviceToHost));
    bool ok = verify(n, n, h_c, h_ref, 1e-3f);

    if (ok) {
        float msMine   = timeMs(gemm,       n, n, n, alpha, d_a, d_b, beta, d_c);
        float msCublas = timeMs(gemmCublas, n, n, n, alpha, d_a, d_b, beta, d_ref);
        double gMine   = gflopsOf(n, n, n, msMine);
        double gCublas = gflopsOf(n, n, n, msCublas);

        printf("  %5d  %10.3f  %9.1f  %10.3f  %9.1f  %5.1f%%\n",
               n, msMine, gMine, msCublas, gCublas, 100.0 * gMine / gCublas);
        if (csvMine)   fprintf(csvMine,   "%s,%d,%.6f,%.3f\n", name,     n, msMine,   gMine);
        if (csvCublas) fprintf(csvCublas, "%s,%d,%.6f,%.3f\n", "cublas", n, msCublas, gCublas);
    } else {
        printf("  %5d  FAIL: result differs from cuBLAS\n", n);
    }

    free(h_a); free(h_b); free(h_c); free(h_ref);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c); cudaFree(d_ref);
    return ok;
}

// ---------------------------------------------------------------- entry point

static int runAll(const char* name, GemmFn gemm) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    CUBLAS_CHECK(cublasCreate(&g_cublas));
    printf("%s on %s\n\n", name, prop.name);

    printf("correctness (vs CPU):\n");
    bool ok = true;
    ok &= checkSmall(gemm, 2, 2, 3, 1.0f, 0.0f);          // tiny, easy to debug
    ok &= checkSmall(gemm, 37, 53, 71, 1.0f, 0.0f);       // not square, not a multiple of 16
    ok &= checkSmall(gemm, 100, 7, 300, 2.0f, 0.5f);      // alpha and beta
    ok &= checkSmall(gemm, 257, 383, 129, 1.5f, 0.5f);    // bigger than one tile, ragged edges
    if (!ok) {
        printf("\ncorrectness failed, skipping the benchmark\n");
        cublasDestroy(g_cublas);
        return 1;
    }

    mkdir("results", 0755);   // fine if it already exists
    char path[256];
    snprintf(path, sizeof(path), "results/%s.csv", name);
    FILE* csvMine   = fopen(path, "w");
    FILE* csvCublas = fopen("results/cublas.csv", "w");
    if (!csvMine || !csvCublas) printf("(could not write results/, run from the repo root)\n");
    if (csvMine)   fprintf(csvMine,   "kernel,size,ms,gflops\n");
    if (csvCublas) fprintf(csvCublas, "kernel,size,ms,gflops\n");

    printf("\nbenchmark (square, alpha=1, beta=0, checked vs cuBLAS):\n");
    printf("  %5s  %10s  %9s  %10s  %9s  %6s\n",
           "size", "mine ms", "GFLOPS", "cuBLAS ms", "GFLOPS", "%");
    const int sizes[] = {128, 256, 512, 1024, 1536, 2048, 3072, 4096};
    for (int n : sizes) {
        ok &= benchSize(name, gemm, n, csvMine, csvCublas);
    }

    if (csvMine)   fclose(csvMine);
    if (csvCublas) fclose(csvCublas);
    cublasDestroy(g_cublas);
    if (csvMine) printf("\nsaved %s\n", path);
    return ok ? 0 : 1;
}
