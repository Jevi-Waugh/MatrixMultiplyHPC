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

// AVX requires ptr hence we are typecasting them
const float* Aptr = (const float*)A;
const float* Bptr = (const float*)B;
float* Cptr = (float*)C;

// __m256 = 8 floats ->32 bits each hence 256 bits
// 4 COMPLEX NUMBERS EACH
// [[A], [B]] -> A.real(), A.imag()
// [[Ar], [Ai], [Br], [Bi]]
// so we iterate a multiple of 8.
const int left_overN = N - (N % 8);

// AVX = 16 REGISTERS
// 8 rows + 4 columns 
#pragma omp parallel for // split across 4 cores
for(int j = 0; j < N; j++)
{

    for (int i = 0; i < left_overN; i += 8)
    {
        // B[k + j*N]
        
        float* cr = &Cptr[2*(i + j*N)];
        // do avx stuff and replace load with set
        __m256 c_r1 = _mm256_setzero_ps();
        __m256 c_r2 = _mm256_setzero_ps();
        
        // iterate for 8 rows
        // swapped loops around so some comments may be wrong and refers to previous logic
        for (int k = 0; k < N; k++)
        {
            const float* a_again_real = &Aptr[2*(i + k*N)];

            const float br = Bptr[2*(k + j*N)];
            const float bi = Bptr[2*(k + j*N) + 1];

            const __m256 avx_br = _mm256_set1_ps(br);
            const __m256 avx_bi = _mm256_set1_ps(bi);
            // now we load 
        
            // we wanna use 2 registers - > can only fit 4C in a 256 since its 32 x 8
            // 8 being 8 floats hence -> 4 complex numbers
            // remember this is row 0-3
            const __m256 a_again_8_float_max_r1 = _mm256_loadu_ps(a_again_real);
            // then row 4-7
            const __m256 a_again_8_float_max_r2 = _mm256_loadu_ps(a_again_real + 8);

            // 8 rows so 8 complex numbers
            // we have A[ar, ai]
            // total_x += a.real() * b.real() - a.imag() * b.imag();
            // total_y += a.real() * b.imag() + a.imag() * b.real();
            //  |
            //  |
            //  |
            // new real = ar·br − ai·bi
            // new imag = ai·br + ar·bi  
            // we need A[ar, ai] x [br, br] = A[ar*br, ai*br] <<<this is good
            // and A[ar, ai] x [bi, bi] = A[ar*bi, ai*bi] <<<fuck
            
            // permute A
            // |B3||B2|B1|B0|
            // reverse
            // |2|3|0|1| in binary, it only does for 4 bits each
            // const __m256 a_permuted_r1 = _mm256_permute_ps(a_again_8_float_max_r1, 10110001)
            const __m256 a_permuted_r1 = _mm256_permute_ps(a_again_8_float_max_r1, 0xB1);
            // now permute second register
            // const __m256 a_permuted_r2 = _mm256_permute_ps(a_again_8_float_max_r2, 10110001)
            const __m256 a_permuted_r2 = _mm256_permute_ps(a_again_8_float_max_r2, 0xB1);
            // and A[ai, ar] x [bi, bi] = A[ai*bi, ar*bi]  << fair dinkum

            // we need to subract real and add imag
            // and they are already in those indices -> even odd
            // -----------------------------------A[ar, ai] x [br, br] = A[ar*br, ai*br]----------A[ai, ar] x [bi, bi] = A[ai*bi, ar*bi]
            // const __m256 final_r1 = _mm256_addsub_ps(_mm256_mul_ps(a_again_8_float_max_r1, avx_br), _mm256_mul_ps(a_permuted_r1, avx_bi));
            // // for the second register -> other 4 C numbers
            // const __m256 final_r2 = _mm256_addsub_ps(_mm256_mul_ps(a_again_8_float_max_r2, avx_br), _mm256_mul_ps(a_permuted_r2, avx_bi));

            // accumulate
            c_r1 = _mm256_add_ps(c_r1, _mm256_addsub_ps(_mm256_mul_ps(a_again_8_float_max_r1, avx_br), _mm256_mul_ps(a_permuted_r1, avx_bi)));
            c_r2 = _mm256_add_ps(c_r2, _mm256_addsub_ps(_mm256_mul_ps(a_again_8_float_max_r2, avx_br), _mm256_mul_ps(a_permuted_r2, avx_bi)));
            
        }
        // load c matrix
        // add running total
        _mm256_storeu_ps(cr, c_r1);
        _mm256_storeu_ps(cr + 8, c_r2);
        // leftover in case niot divisble peroperly
    }
    // leftover rows, one at a time, each with its own full k sum
    for (int i = left_overN; i < N; i++)
    {
        float tr = 0.0f, ti = 0.0f;
        for (int k = 0; k < N; k++)
        {
            const float ar = Aptr[2*(i + k*N)];
            const float ai = Aptr[2*(i + k*N) + 1];
            const float br = Bptr[2*(k + j*N)];
            const float bi = Bptr[2*(k + j*N) + 1];
            tr += ar*br - ai*bi;
            ti += ar*bi + ai*br;
        }
        Cptr[2*(i + j*N)]     = tr;
        Cptr[2*(i + j*N) + 1] = ti;
    }
}
// 10 registers out of 16 used so far
// include 8 accumulators instead of 2





return STUDENTID; 			 			  	 	   	  	 			 	      

}
 			 			  	 	   	  	 			 	      
