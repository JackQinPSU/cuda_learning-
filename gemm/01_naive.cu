#include "common.cuh"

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

// TODO 5 + 6: one 16 x 16 block per 16 x 16 tile of C, rounded up
void launchNaive(int M, int N, int K, float alpha,
                 const float* A, const float* B, float beta, float* C) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    gemmNaive<<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
}

int main() {
    return runAll("01_naive", launchNaive);
}
