#include "common.cuh"

const int BM = 128;
const int BK = 8;
const int BN = 128;

// dim of C tiles
const int TM = 8;
const int TN = 8;

// threads per block, every thread in C takes TM * TN (2d)
const int thread_num = (BM / TM) * (BN / TN);

__global__ void sgemm_padding(int M, int N, int K, float alpha,
                              const float* A, const float* B,
                              float beta, float* C) {
    // input tiles the entire block uses, every pair moves in every BK turns
    // padded so threads of one warp hit different banks:
    // A: +1 per row, B: +1 every 32 floats
    __shared__ float As[BM][BK + 1];
    __shared__ float Bs[BK][BN + BN / 32];

    int tid = threadIdx.x;

    // Find the areas in C the current thread is responsible for 
    int thread_row = (tid / (BN / TN)) * TM;
    int thread_col = (tid % (BN / TN)) * TN;
    int thread_col_pad = thread_col + thread_col / 32;  // TN tile never crosses a multiple of 32

    // Register storage. The current threads data
    float a_frag[TM];
    float b_frag[TN];
    float c_frag[TM][TN] = {0.0f};

    int by = blockIdx.y;
    int bx = blockIdx.x;

    

    // Change input tiles along K
    for (int bk = 0; bk < K; bk += BK) {
        // load A, B to shared memory
        for (int idx = tid; idx < BM * BK; idx += blockDim.x) {
            int tile_row = idx / BK;
            int tile_col = idx % BK;

            int r = by * BM + tile_row ;    // tile starting row + tile_row
            int c = bk + tile_col;

            As[tile_row][tile_col] = (r < M && c < K) 
                                     ? A[r * K + c] : 0.0f;
        }

        for (int idx = tid; idx < BK * BN; idx += blockDim.x) {
            int tile_row = idx / BN;
            int tile_col = idx % BN;

            int r = bk + tile_row;
            int c = bx * BN + tile_col;

            Bs[tile_row][tile_col + tile_col / 32] = (r < K && c < N)
                                     ? B[r * N + c] : 0.0f;
        }

        __syncthreads();


        // outer product accumulation
        // set k, get A's col and B's row
        for (int k = 0; k < BK; k ++) {
            // load from SM to register
            for (int i = 0; i < TM; i++) {
                a_frag[i] = As[thread_row + i][k];
            }
            for (int j = 0; j < TN; j++) {
                b_frag[j] = Bs[k][thread_col_pad + j];
            }

            // do the outer product on register
            for (int i = 0; i < TM; i++) {
                for (int j = 0; j < TN; j++) {
                    c_frag[i][j] += a_frag[i] * b_frag[j];
                }
            }
        }
        __syncthreads();
    }
    // Write back to global memory
    for (int i = 0; i < TM; i++) {
        for (int j = 0; j < TN; j++) {
            int r = by * BM + thread_row + i;
            int c = bx * BN + thread_col + j;
            if (r < M && c < N) {
                int idx = r * N + c;
                if (beta == 0.0f) C[idx] = alpha * c_frag[i][j];
                else              C[idx] = alpha * c_frag[i][j] + beta * C[idx];
            }
        }
    }
}

// 1D block of thread_num threads, grid rounded up
void launchPadding(int M, int N, int K, float alpha,
                   const float* A, const float* B, float beta, float* C) {
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    sgemm_padding<<<grid, thread_num>>>(M, N, K, alpha, A, B, beta, C);
}

int main() {
    return runAll("05_padding", launchPadding);
}
