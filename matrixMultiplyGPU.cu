#include <matrixMultiplyGPU.cuh>
#define STUDENTID 48829678 //DO NOT REMOVE
/**
* @brief Implements an NxN matrix multiply C=A*B
* 			 			  	 	   	  	 			 	      
* @param[in] N : dimension of square matrix (NxN)
* @param[in] A : pointer to input NxN matrix
* @param[in] B : pointer to input NxN matrix
* @param[out] C : pointer to output NxN matrix
* @param[in] flags : pointer to array of integers which can be used for debugging and performance tweaks. Optional. If unused, set to zero
* @param[in] flagCount : the length of the flags array
* @return : your student ID
* 			 			  	 	   	  	 			 	      
* */
// Rows of C that one block computes
#define TILE_ROWS 128
// Columns of C that one block computes
#define TILE_COL 64
// How many k values we load into shared memory at a time
#define TILE_DEPTH 16
// Threads in each block
#define THREADS_PER_BLOCK 256
// Threads going down the block (16)
#define THREADS_ACROSS_X (THREADS_PER_BLOCK / 16)
// Threads going across the block (16)
#define THREADS_ACROSS_Y (THREADS_PER_BLOCK / 16)
// Rows of C each thread computes (8)
#define ROWS_PER_THREAD (TILE_ROWS / THREADS_ACROSS_X)
// Columns of C each thread computes (8)
#define COL_PER_THREAD (TILE_COL / THREADS_ACROSS_Y)
__host__ int matrixMultiply_GPU(int N, const floatTypeCUDA* A, const floatTypeCUDA* B, floatTypeCUDA* C, int* flags, int flagCount){ 			 			  	 	   	  	 			 	      
if (N<=0) { return STUDENTID;}//Your code must be able to deal with N=0 scenario without crashing. 			 			  	 	   	  	 			 	      

//WRITE YOUR CODE HERE
    // -------------COMMENTS FOR MARKER -------------
    //----------------INTERNET & AI USAGE-----------------
    // 
    // 
    
    // I read this blog and took inspiration
    // https://siboehm.com/articles/22/CUDA-MMM
    // This is my own code, I only used AI the +1 in the __shared__ variables
    // 
    // 
    // 
    // 

    //----------------INTERNET & AI USAGE----------------- 
    // -------------COMMENTS FOR MARKER -------------



    // 256 threads in each block
    // the dim3 is just cuda's way of holding some sizes
    dim3 threads_per_block(THREADS_PER_BLOCK);

    // only taking into account sizes that divide evenly by 128 (e.g. 2048)
    int block_x = N / TILE_ROWS;
    int block_y = N / TILE_COL;
    dim3 block_in_grid(block_x, block_y);

    // Launch the kernel on the GPU
    matrixMultiplyKernel_GPU<<<block_in_grid, threads_per_block>>>(N, A, B, C, 0, 0, 0);

return STUDENTID; 			 			  	 	   	  	 			 	      

} 			 			  	 	   	  	 			 	      

//The kernel (device code) parameters have been setup almost the same as the host code, except the flags are passed in individually rather than as a pointer. This is done just so you don't have to copy the parameters to GPU memory first, you'll be able to pass in up to 3 on the function call.
__global__ void matrixMultiplyKernel_GPU(int N, const floatTypeCUDA* A, const floatTypeCUDA* B, floatTypeCUDA* C, int flag0, int flag1, int flag2){

    // Tile of A in shared memory, indexed [row][k] (+1 avoids bank conflicts)
    __shared__ floatTypeCUDA As[TILE_ROWS][TILE_DEPTH + 1];
    // Tile of B in shared memory, indexed [k][col] (+1 avoids bank conflicts)
    __shared__ floatTypeCUDA Bs[TILE_DEPTH][TILE_COL + 1];

    // This thread's number in the block - 0 to 255
    int tid = threadIdx.x;
    // This thread's row slot - 0 to 15
    int tx = tid % THREADS_ACROSS_X;
    // This thread's column slot - 0 to 15
    int ty = tid / THREADS_ACROSS_X;

    // First row of this block's tile
    int rowBase = blockIdx.x * TILE_ROWS;
    // First column of this block's tile
    int colBase = blockIdx.y * TILE_COL;

    // Complex zero, used for cells past the edge
    floatTypeCUDA zero = {0, 0};
    // This thread's 8x8 results, all starting at zero
    floatTypeCUDA acc[ROWS_PER_THREAD][COL_PER_THREAD] = {};

    for (int k0 = 0; k0 < N; k0 += TILE_DEPTH) {

        // 1. All threads load a tile of A and B into shared memory (zero past the edge)
        for (int idx = tid; idx < TILE_ROWS * TILE_DEPTH; idx += THREADS_PER_BLOCK) {
            int row = idx % TILE_ROWS;
            int k = idx / TILE_ROWS;

            int i = rowBase + row;
            int gk = k0 + k;
            As[row][k] = (i < N && gk < N) ? A[i + (size_t)gk * N] : zero;
        }
        for (int idx = tid; idx < TILE_DEPTH * TILE_COL; idx += THREADS_PER_BLOCK) {
            int k = idx % TILE_DEPTH;
            int col = idx / TILE_DEPTH;

            int gk = k0 + k;
            int j = colBase + col;
            Bs[k][col] = (gk < N && j < N) ? B[gk + (size_t)j * N] : zero;
        }

        // Wait until the tiles are fully loaded
        __syncthreads();

        // 2. Each thread multiplies its part of the tiles into its 8x8 results
        // #pragma unroll 
        // -  i dont need this aparantly
        for (int k = 0; k < TILE_DEPTH; ++k) {

            // Grab this thread's 8 values of B for this k
            floatTypeCUDA b[COL_PER_THREAD];
            #pragma unroll
            for (int n = 0; n < COL_PER_THREAD; ++n) {
                b[n] = Bs[k][ty + n * THREADS_ACROSS_Y];
            }

            // #pragma unroll
            for (int m = 0; m < ROWS_PER_THREAD; ++m) {

                // Grab this thread's A value for row m
                floatTypeCUDA a = As[tx + m * THREADS_ACROSS_X][k];

                // #pragma unroll
                for (int n = 0; n < COL_PER_THREAD; ++n) {
                    // real part
                    acc[m][n].x += a.x * b[n].x - a.y * b[n].y;
                    // imaginary part
                    acc[m][n].y += a.x * b[n].y + a.y * b[n].x;
                }
            }
        }

        // Wait before the tiles get overwritten by the next load
        __syncthreads();
    }

    // 3. Write back  thread's results to C
    for (int n = 0; n < COL_PER_THREAD; ++n) {
        int j = colBase + ty + n * THREADS_ACROSS_Y;
        for (int m = 0; m < ROWS_PER_THREAD; ++m) {
            int i = rowBase + tx + m * THREADS_ACROSS_X;
            if (i < N && j < N) {
                C[i + (size_t)j * N] = acc[m][n];
            }
        }
    }
} 			 			  	 	   	  	 			 	      