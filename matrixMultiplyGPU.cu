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
#define BM 128                       // rows of C per block
#define BN 64                        // cols of C per block
#define BK 16                        // depth of each k-tile
#define TX 16                        // threads along rows in a block
#define TY 16                        // threads along cols in a block
#define NTHREADS (TX * TY)           // 256 threads per block
#define TM (BM / TX)                 // 8 rows of C per thread
#define TN (BN / TY)                 // 4 cols of C per t
__host__ int matrixMultiply_GPU(int N, const floatTypeCUDA* A, const floatTypeCUDA* B, floatTypeCUDA* C, int* flags, int flagCount){ 			 			  	 	   	  	 			 	      
if (N<=0) { return STUDENTID;}//Your code must be able to deal with N=0 scenario without crashing. 			 			  	 	   	  	 			 	      

//WRITE YOUR CODE HERE
    dim3 block(NTHREADS);
    dim3 grid((N + BM - 1) / BM, (N + BN - 1) / BN);
    matrixMultiplyKernel_GPU<<<grid, block>>>(N, A, B, C, 0, 0, 0);

return STUDENTID; 			 			  	 	   	  	 			 	      

} 			 			  	 	   	  	 			 	      

//The kernel (device code) parameters have been setup almost the same as the host code, except the flags are passed in individually rather than as a pointer. This is done just so you don't have to copy the parameters to GPU memory first, you'll be able to pass in up to 3 on the function call.
__global__ void matrixMultiplyKernel_GPU(int N, const floatTypeCUDA* A, const floatTypeCUDA* B, floatTypeCUDA* C, int flag0, int flag1, int flag2){

    __shared__ floatTypeCUDA As[BK][BM];       // tile of A
    __shared__ floatTypeCUDA Bs[BK][BN + 1];   // tile of B (+1 avoids bank conflicts)

    int tid = threadIdx.x;
    int tx = tid % TX;                         // this thread's row slot
    int ty = tid / TX;                         // this thread's column slot
    int rowBase = blockIdx.x * BM;             // first row of this block's tile
    int colBase = blockIdx.y * BN;             // first column of this block's tile

    floatTypeCUDA zero = {0, 0};
    floatTypeCUDA acc[TM][TN] = {};            // this thread's 8x4 results, all zero

    for (int k0 = 0; k0 < N; k0 += BK) {

        // 1. All threads load a tile of A and B into shared memory (zero past the edge)
        for (int idx = tid; idx < BM * BK; idx += NTHREADS) {
            int i = rowBase + idx % BM, k = k0 + idx / BM;
            As[idx / BM][idx % BM] = (i < N && k < N) ? A[i + (size_t)k * N] : zero;
        }
        for (int idx = tid; idx < BK * BN; idx += NTHREADS) {
            int k = k0 + idx % BK, j = colBase + idx / BK;
            Bs[idx % BK][idx / BK] = (k < N && j < N) ? B[k + (size_t)j * N] : zero;
        }
        __syncthreads();

        // 2. Each thread multiplies its part of the tiles into its 8x4 results
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            floatTypeCUDA b[TN];
            #pragma unroll
            for (int n = 0; n < TN; ++n) b[n] = Bs[k][ty + n * TY];

            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                floatTypeCUDA a = As[k][tx + m * TX];
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    acc[m][n].x += a.x * b[n].x - a.y * b[n].y;   // real part
                    acc[m][n].y += a.x * b[n].y + a.y * b[n].x;   // imaginary part
                }
            }
        }
        __syncthreads();
    }

    // 3. Write this thread's results to C
    for (int n = 0; n < TN; ++n) {
        int j = colBase + ty + n * TY;
        for (int m = 0; m < TM; ++m) {
            int i = rowBase + tx + m * TX;
            if (i < N && j < N) C[i + (size_t)j * N] = acc[m][n];
        }
    }
} 			 			  	 	   	  	 			 	      