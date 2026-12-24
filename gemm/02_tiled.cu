#include "common.cuh"

// C = alpha * A * B + beta * C, row-major
// A: M x K, B: K x N, C: M x N
// one block = one TILE x TILE tile of C; walk along K, one tile of A and B at a time

// tile size
const int TILE = 32;

__global__ void gemmTiled(int M, int N, int K, float alpha,
                          const float* A, const float* B,
                          float beta, float* C) {
    // shared tiles
    __shared__ float tile_A[TILE][TILE];
    __shared__ float tile_B[TILE][TILE];

    // tx, ty (in tile), row, col (in C)
    int ty = threadIdx.y;
    int tx = threadIdx.x;

    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float sum = 0;

    // loop over K tiles (round up)
    for (int t = 0; t < (K + TILE - 1) / TILE; t++) {
        // copy one A and one B element into the tiles, 0 if out of bounds
        //   A[row][t*TILE + tx] -> tile_A[ty][tx]
        //   B[t*TILE + ty][col] -> tile_B[ty][tx]
        int aCol = t * TILE + tx;
        int bRow = t * TILE + ty;

        tile_A[ty][tx] = (row < M && aCol < K) ? A[row * K + (t * TILE +tx)] : 0.0f;
        tile_B[ty][tx] = (col < N && bRow < K) ? B[(t*TILE + ty) * N + col] : 0.0f;


        // don't read the tiles before everyone has finished loading them
        __syncthreads();

        // sum += tile_A row ty . tile_B col tx
        for (int k = 0; k < TILE; k++)
            sum += tile_A[ty][k] * tile_B[k][tx];


        // don't overwrite the tiles before everyone has finished using them
        __syncthreads();
    }

    // if in bounds, C = alpha * sum (+ beta * C if beta != 0)
    //   no early return: every thread must hit every __syncthreads
    if (row < M && col < N) {
        int idx = row * N + col;
        if (beta == 0.0f) C[idx] = alpha * sum;
        else              C[idx] = alpha * sum + beta * C[idx];
    }
}

// block TILE x TILE, grid rounded up
void launchTiled(int M, int N, int K, float alpha,
                 const float* A, const float* B, float beta, float* C) {
                    dim3 block(TILE, TILE);
                    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
                    gemmTiled<<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
}

int main() {
    return runAll("02_tiled", launchTiled);
}
