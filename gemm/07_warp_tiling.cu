#include "common.cuh"

const int BM = 128;
const int BK = 8;
const int BN = 128;

// Dimention of C tiles 
const int TM = 8;
const int TN = 8;

// Threads per block 
const int thread_num = (BM / TM) * (BN / TN);

// area of C one warp covers. 4 * 8 threads
const int WM = 32;
const int WN = 64;
static_assert((WM / TM) * (WN / TN) == 32, "One warp has 32 threads");

__global__ void sgemm_warptiling(int M, int N, int K, float alpha, 
                                 const float* A, const float* B, 
                                 float beta, float* C) {
    __shared__ __align__(16) float As[BK][BM];
    __shared__ __align__(16) float Bs[BK][BN + BN / 32 * 4];

    int tid = threadIdx.x;

    int warp = tid / 32;    // which warp in the block
    int lane = tid % 32;    // which thread in the warp

    // every row is warp's starting point + threads position within the warp
    int thread_row = (warp / (BN / WN)) * WM + (lane / (WN / TN)) * TM;
    int thread_col = (warp % (BN / WN)) * WN + (lane % (WN / TN)) * TN;
    int thread_col_pad = thread_col + thread_col / 32 * 4;  // TN tile never crosses a multiple of 32

    // register storage for the current thread's data
    float __align__(16) a_frag[TM];
    float __align__(16) b_frag[TN];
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

            As[tile_col][tile_row] = (r < M && c < K) 
                                     ? A[r * K + c] : 0.0f;
        }

        for (int idx = tid; idx < BK * BN; idx += blockDim.x) {
            int tile_row = idx / BN;
            int tile_col = idx % BN;

            int r = bk + tile_row;
            int c = bx * BN + tile_col;

            Bs[tile_row][tile_col + tile_col / 32 * 4] = (r < K && c < N)
                                     ? B[r * N + c] : 0.0f;
        }

        __syncthreads();


        // outer product accumulation
        // set k, get A's col and B's row
        for (int k = 0; k < BK; k ++) {
            // load from SM to register
            for (int i = 0; i < TM; i+=4) {
                *(float4*)&a_frag[i] = *(float4*)&As[k][thread_row + i];
            }
            for (int j = 0; j < TN; j+=4) {
                *(float4*)&b_frag[j] = *(float4*)&Bs[k][thread_col_pad + j];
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
void launchWarpTiling(int M, int N, int K, float alpha,
                   const float* A, const float* B, float beta, float* C) {
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    sgemm_warptiling<<<grid, thread_num>>>(M, N, K, alpha, A, B, beta, C);
}

int main() {
    return runAll("07_warp_tiling", launchWarpTiling);
}
