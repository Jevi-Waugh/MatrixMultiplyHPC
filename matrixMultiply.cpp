#include <matrixMultiply.h>
#define STUDENTID 48829678 //DO NOT REMOVE
/**
* @brief Implements an NxN matrix multiply C=A*B
* 			 			  	 	   	  	 			 	      
* @param[in] N : dimension of square matrix (NxN)
* @param[in] A : pointer to input NxN matrix
* @param[in] B : pointer to input NxN matrix
* @param[out] C : pointer to output NxN matrix
* @param[in] args : pointer to array of integers which can be used for debugging and performance tweaks. Optional. If unused, set to zero
* @param[in] argCount : the length of the flags array
* @return : your student ID
* 			 			  	 	   	  	 			 	      
* */
int matrixMultiply(int N, const floatType* A, const floatType* B, floatType* C, int* args, int argCount){ 			 			  	 	   	  	 			 	      
if (N<=0) { return STUDENTID;}//Your code must be able to deal with N=0 scenario without crashing. 			 			  	 	   	  	 			 	      

//WRITE YOUR CODE HERE
// Write a simple for loop fiorst

// int i,j;

// for (i = 0; i < N; i++)
// {
//     for (j = 0; j < N; j++)
//     {
//         float sum = 0.0f;
//         for (int k = 0; k < N; k++)
//             {
                
//                 // WE WANT COLUMN MAJOR
//                 // so row last then col *N
//                 // A[i, 0] * B[0, j] + 
//                 // A[i, 1] * B[1, j] and so on
//                 // the numbers will be k
//                 sum += A[i + k*N] * B[k + j*N];
//             }
//         C[i + j*N] = sum;
//     }
// }

// now for complex numbers
// Z = a + bi
// hence for 2 floats 32 bits each
// we have  i guess
// { x, y} where x is real and y is imaginary for a unitray matrix
// (a.x + a.y (i)) * (b.x + b.y (i))
// === a.x * b.x -> real
// === a.x * b.y (i) -> complex
// === a.y (i)  * b.x -> complex
// === a.y (i)  * b.y (i) -> real negative since i^2 = -1
// then we sum just like a quad eq
// real + negative and sum complex ones

int i,j,k;

// for (i = 0; i < N; i++)
// {
//     for (j = 0; j < N; j++)
//     {
//         // floatType total(0.0f, 0.0f);
//         // why???? :((
//         float total_x = 0.0f, total_y = 0.0f;

//         for (k = 0; k < N; k++)
//             {
//                 floatType a = A[i + k*N];
//                 floatType b = B[k + j*N];
//                 // a.x * b.x   - (a.y (i)  * b.y (i))
//                 // from previous code
//                 // sum += A[i + k*N] * B[k + j*N];
//                 // total.x += A[i + k*N].x * B[k + j*N].x - A[i + k*N].y * B[k + j*N].y;
//                 total_x += a.real() * b.real() - a.imag() * b.imag();
//                 // === a.x * b.y (i) -> complex
//                 // === a.y (i)  * b.x -> complex
//                 // sum these
//                 // total.y += (A[i + k*N].x * B[k + j*N].y) + (A[i + k*N].y * B[k + j*N].x);
//                 total_y += a.real() * b.imag() + a.imag() * b.real();
                

//             }
//         C[i + j*N] = floatType(total_x, total_y);
//     }
// }
// no operator on these aliases :((
// #pragma omp parallel for
// for (int j = 0; j < N; j++)
// {
//     for (int i = 0; i < N; i++)                     
//         C[i + j*N] = floatType(0.0f, 0.0f);

//     for (int k = 0; k < N; k++)
//     {
//         float b_real = B[k + j*N].real();
//         float b_imag = B[k + j*N].imag();
        
//         for (int i = 0; i < N; i++)
//         {
//             floatType a = A[i + k*N];

//             float cr = C[i + j*N].real() + (a.real() * b_real - a.imag() * b_imag);
//             float ci = C[i + j*N].imag() + (a.real() * b_imag + a.imag() * b_real);
//             C[i + j*N] = floatType(cr, ci);
//         }
//     }
// }

const float* Af = reinterpret_cast<const float*>(A);
const float* Bf = reinterpret_cast<const float*>(B);
float*       Cf = reinterpret_cast<float*>(C);

const int iVec = N - (N % 4);   // rows covered by the vector tiles
const int jVec = N - (N % 4);   // cols covered by the vector tiles

#pragma omp parallel for
    for (int jb = 0; jb < jVec; jb += 4)
    {
        for (int ib = 0; ib < iVec; ib += 4)
        {
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            for (int k = 0; k < N; k++)
            {
                // 4 complex from column k of A, rows ib..ib+3
                const __m256 a  = _mm256_loadu_ps(Af + 2*(ib + k*N));
                // same 4, with real/imag swapped within each pair
                const __m256 as = _mm256_permute_ps(a, 0xB1);

                const float* b0 = Bf + 2*(k + (jb+0)*N);
                const float* b1 = Bf + 2*(k + (jb+1)*N);
                const float* b2 = Bf + 2*(k + (jb+2)*N);
                const float* b3 = Bf + 2*(k + (jb+3)*N);

                // addsub: even lanes subtract, odd lanes add, which is exactly
                //   real = ar*br - ai*bi
                //   imag = ai*br + ar*bi
                acc0 = _mm256_add_ps(acc0, _mm256_addsub_ps(
                           _mm256_mul_ps(a,  _mm256_set1_ps(b0[0])),
                           _mm256_mul_ps(as, _mm256_set1_ps(b0[1]))));
                acc1 = _mm256_add_ps(acc1, _mm256_addsub_ps(
                           _mm256_mul_ps(a,  _mm256_set1_ps(b1[0])),
                           _mm256_mul_ps(as, _mm256_set1_ps(b1[1]))));
                acc2 = _mm256_add_ps(acc2, _mm256_addsub_ps(
                           _mm256_mul_ps(a,  _mm256_set1_ps(b2[0])),
                           _mm256_mul_ps(as, _mm256_set1_ps(b2[1]))));
                acc3 = _mm256_add_ps(acc3, _mm256_addsub_ps(
                           _mm256_mul_ps(a,  _mm256_set1_ps(b3[0])),
                           _mm256_mul_ps(as, _mm256_set1_ps(b3[1]))));
            }

            _mm256_storeu_ps(Cf + 2*(ib + (jb+0)*N), acc0);
            _mm256_storeu_ps(Cf + 2*(ib + (jb+1)*N), acc1);
            _mm256_storeu_ps(Cf + 2*(ib + (jb+2)*N), acc2);
            _mm256_storeu_ps(Cf + 2*(ib + (jb+3)*N), acc3);
        }
    }

    // Leftovers when N is not a multiple of 4. Covers rows i >= iVec for the
    // tiled columns, and every row for columns j >= jVec. Runs zero times at
    // N = 512 or N = 2048, so it costs nothing there — it is correctness
    // insurance for odd N (and for the N=0 / tiny-N cases).
    for (int j = 0; j < N; j++)
        for (int i = (j < jVec ? iVec : 0); i < N; i++)
        {
            float tr = 0.0f, ti = 0.0f;
            for (int k = 0; k < N; k++)
            {
                const float ar = Af[2*(i + k*N)], ai = Af[2*(i + k*N) + 1];
                const float br = Bf[2*(k + j*N)], bi = Bf[2*(k + j*N) + 1];
                tr += ar*br - ai*bi;
                ti += ar*bi + ai*br;
            }
            Cf[2*(i + j*N)]     = tr;
            Cf[2*(i + j*N) + 1] = ti;
        }






return STUDENTID; 			 			  	 	   	  	 			 	      

}
 			 			  	 	   	  	 			 	      
