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

const int iVec = N - (N % 8);   // rows handled by the vector tiles
const int jVec = N - (N % 4);   // cols handled by the vector tiles

const int Ib = 256;
const int Jb = 64;
const int Kb = 128;

#pragma omp parallel for
for (int j = 0; j < N; j++)
{
    float* cc = Cf + 2*(j*N);
    for (int t = 0; t < 2*N; t++) cc[t] = 0.0f;
}

for (int k0 = 0; k0 < N; k0 += Kb)
{
    const int kEnd = (k0 + Kb < N) ? (k0 + Kb) : N;

#pragma omp parallel for
    for (int j0 = 0; j0 < jVec; j0 += Jb)
    {
        const int jEnd = (j0 + Jb < jVec) ? (j0 + Jb) : jVec;

        for (int i0 = 0; i0 < iVec; i0 += Ib)
        {
            const int iEnd = (i0 + Ib < iVec) ? (i0 + Ib) : iVec;

            for (int jb = j0; jb < jEnd; jb += 4)
            {
                float* c0 = Cf + 2*((jb+0)*N);
                float* c1 = Cf + 2*((jb+1)*N);
                float* c2 = Cf + 2*((jb+2)*N);
                float* c3 = Cf + 2*((jb+3)*N);

                for (int ib = i0; ib < iEnd; ib += 8)
                {
                    // partial sums from earlier k blocks
                    __m256 acc0lo = _mm256_loadu_ps(c0 + 2*ib);
                    __m256 acc0hi = _mm256_loadu_ps(c0 + 2*ib + 8);
                    __m256 acc1lo = _mm256_loadu_ps(c1 + 2*ib);
                    __m256 acc1hi = _mm256_loadu_ps(c1 + 2*ib + 8);
                    __m256 acc2lo = _mm256_loadu_ps(c2 + 2*ib);
                    __m256 acc2hi = _mm256_loadu_ps(c2 + 2*ib + 8);
                    __m256 acc3lo = _mm256_loadu_ps(c3 + 2*ib);
                    __m256 acc3hi = _mm256_loadu_ps(c3 + 2*ib + 8);

                    for (int k = k0; k < kEnd; k++)
                    {
                        const float* aCol = Af + 2*(ib + k*N);

                        const __m256 a_lo  = _mm256_loadu_ps(aCol);
                        const __m256 a_hi  = _mm256_loadu_ps(aCol + 8);
                        const __m256 as_lo = _mm256_permute_ps(a_lo, 0xB1);
                        const __m256 as_hi = _mm256_permute_ps(a_hi, 0xB1);

                        const float* b0 = Bf + 2*(k + (jb+0)*N);
                        const float* b1 = Bf + 2*(k + (jb+1)*N);
                        const float* b2 = Bf + 2*(k + (jb+2)*N);
                        const float* b3 = Bf + 2*(k + (jb+3)*N);

                        __m256 vbr = _mm256_set1_ps(b0[0]);
                        __m256 vbi = _mm256_set1_ps(b0[1]);
                        acc0lo = _mm256_add_ps(acc0lo, _mm256_addsub_ps(
                                     _mm256_mul_ps(a_lo, vbr), _mm256_mul_ps(as_lo, vbi)));
                        acc0hi = _mm256_add_ps(acc0hi, _mm256_addsub_ps(
                                     _mm256_mul_ps(a_hi, vbr), _mm256_mul_ps(as_hi, vbi)));

                        vbr = _mm256_set1_ps(b1[0]);
                        vbi = _mm256_set1_ps(b1[1]);
                        acc1lo = _mm256_add_ps(acc1lo, _mm256_addsub_ps(
                                     _mm256_mul_ps(a_lo, vbr), _mm256_mul_ps(as_lo, vbi)));
                        acc1hi = _mm256_add_ps(acc1hi, _mm256_addsub_ps(
                                     _mm256_mul_ps(a_hi, vbr), _mm256_mul_ps(as_hi, vbi)));

                        vbr = _mm256_set1_ps(b2[0]);
                        vbi = _mm256_set1_ps(b2[1]);
                        acc2lo = _mm256_add_ps(acc2lo, _mm256_addsub_ps(
                                     _mm256_mul_ps(a_lo, vbr), _mm256_mul_ps(as_lo, vbi)));
                        acc2hi = _mm256_add_ps(acc2hi, _mm256_addsub_ps(
                                     _mm256_mul_ps(a_hi, vbr), _mm256_mul_ps(as_hi, vbi)));

                        vbr = _mm256_set1_ps(b3[0]);
                        vbi = _mm256_set1_ps(b3[1]);
                        acc3lo = _mm256_add_ps(acc3lo, _mm256_addsub_ps(
                                     _mm256_mul_ps(a_lo, vbr), _mm256_mul_ps(as_lo, vbi)));
                        acc3hi = _mm256_add_ps(acc3hi, _mm256_addsub_ps(
                                     _mm256_mul_ps(a_hi, vbr), _mm256_mul_ps(as_hi, vbi)));
                    }

                    _mm256_storeu_ps(c0 + 2*ib,     acc0lo);
                    _mm256_storeu_ps(c0 + 2*ib + 8, acc0hi);
                    _mm256_storeu_ps(c1 + 2*ib,     acc1lo);
                    _mm256_storeu_ps(c1 + 2*ib + 8, acc1hi);
                    _mm256_storeu_ps(c2 + 2*ib,     acc2lo);
                    _mm256_storeu_ps(c2 + 2*ib + 8, acc2hi);
                    _mm256_storeu_ps(c3 + 2*ib,     acc3lo);
                    _mm256_storeu_ps(c3 + 2*ib + 8, acc3hi);
                }
            }
        }
    }
}

// Leftovers: rows i >= iVec for the tiled columns, and every row for columns
// j >= jVec. Assigns, so it overwrites the zero-fill. Runs zero times when N
// is a multiple of 8 (512, 2048).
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
 			 			  	 	   	  	 			 	      
