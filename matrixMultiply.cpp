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

const int iVec = N - (N % 4);          

#pragma omp parallel for
for (int j = 0; j < N; j++)
{
    float* cCol = Cf + 2*(j*N);     

    for (int idx = 0; idx < 2*N; idx++) cCol[idx] = 0.0f;

    for (int k = 0; k < N; k++)
    {
        const float b_real = Bf[2*(k + j*N)];
        const float b_imag = Bf[2*(k + j*N) + 1];

        const __m256 vbr = _mm256_set1_ps(b_real);
        const __m256 vbi = _mm256_set1_ps(b_imag);

        const float* aCol = Af + 2*(k*N);  

        int i = 0;
        for (; i < iVec; i += 4)            
        {
            __m256 a  = _mm256_loadu_ps(aCol + 2*i);
            __m256 t1 = _mm256_mul_ps(a, vbr);
            __m256 as = _mm256_permute_ps(a, 0xB1);
            __m256 t2 = _mm256_mul_ps(as, vbi);
            __m256 p  = _mm256_addsub_ps(t1, t2);

            __m256 c  = _mm256_loadu_ps(cCol + 2*i);
            _mm256_storeu_ps(cCol + 2*i, _mm256_add_ps(c, p));
        }

        for (; i < N; i++)                
        {
            const float ar = aCol[2*i];
            const float ai = aCol[2*i + 1];
            cCol[2*i]     += ar*b_real - ai*b_imag;
            cCol[2*i + 1] += ar*b_imag + ai*b_real;
        }
    }
}





return STUDENTID; 			 			  	 	   	  	 			 	      

}
 			 			  	 	   	  	 			 	      
