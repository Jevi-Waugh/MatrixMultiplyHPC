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

    using T = floatTypeCUDA;
    using S = decltype(T{}.x);                // float for cuComplex, double for cuDoubleComplex

    const T* __restrict__ Ag = A;
    const T* __restrict__ Bg = B;
    T* __restrict__ Cg = C;

    __shared__ T As[BK][BM];                  // As[k][i]: i contiguous (matches column-major A)
    __shared__ T Bs[BK][BN + 1];              // +1 pad: avoids bank conflicts when storing

    const int tid = threadIdx.x;
    const int tx = tid % TX;                  // row slot within block
    const int ty = tid / TX;                  // col slot within block
    const int rowBase = blockIdx.x * BM;
    const int colBase = blockIdx.y * BN;

    T zero; zero.x = S(0); zero.y = S(0);

    // Accumulators live in registers (separate real/imag arrays)
    S accRe[TM][TN];
    S accIm[TM][TN];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        #pragma unroll
        for (int n = 0; n < TN; ++n) { accRe[m][n] = S(0); accIm[m][n] = S(0); }
    }

    for (int k0 = 0; k0 < N; k0 += BK) {

        // ---- Load BM x BK tile of A. Consecutive threads read consecutive rows: coalesced.
        #pragma unroll
        for (int l = 0; l < (BM * BK) / NTHREADS; ++l) {
            const int idx = tid + l * NTHREADS;
            const int ii = idx % BM;
            const int kk = idx / BM;
            const int gi = rowBase + ii;
            const int gk = k0 + kk;
            As[kk][ii] = (gi < N && gk < N) ? Ag[gi + (size_t)gk * N] : zero;
        }

        // ---- Load BK x BN tile of B. Consecutive threads read consecutive k (contiguous in a column).
        #pragma unroll
        for (int l = 0; l < (BK * BN) / NTHREADS; ++l) {
            const int idx = tid + l * NTHREADS;
            const int kk = idx % BK;
            const int jj = idx / BK;
            const int gk = k0 + kk;
            const int gj = colBase + jj;
            Bs[kk][jj] = (gk < N && gj < N) ? Bg[gk + (size_t)gj * N] : zero;
        }

        __syncthreads();

        // ---- Compute: outer product of a TM column of A and a TN row of B, per k.
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            T a[TM];
            T b[TN];
            #pragma unroll
            for (int m = 0; m < TM; ++m) a[m] = As[kk][tx + m * TX];
            #pragma unroll
            for (int n = 0; n < TN; ++n) b[n] = Bs[kk][ty + n * TY];

            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    // (ar + i ai)(br + i bi) = (ar*br - ai*bi) + i(ar*bi + ai*br)
                    accRe[m][n] = fma( a[m].x, b[n].x, accRe[m][n]);
                    accRe[m][n] = fma(-a[m].y, b[n].y, accRe[m][n]);
                    accIm[m][n] = fma( a[m].x, b[n].y, accIm[m][n]);
                    accIm[m][n] = fma( a[m].y, b[n].x, accIm[m][n]);
                }
            }
        }

        __syncthreads();   // don't overwrite tiles while other threads still read them
    }

    // ---- Write results. Consecutive tx -> consecutive rows: coalesced stores.
    #pragma unroll
    for (int n = 0; n < TN; ++n) {
        const int gj = colBase + ty + n * TY;
        if (gj >= N) continue;
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gi = rowBase + tx + m * TX;
            if (gi < N) {
                T out; out.x = accRe[m][n]; out.y = accIm[m][n];
                Cg[gi + (size_t)gj * N] = out;
            }
        }
    }
}	 			  	 	   	  	 			 	      
