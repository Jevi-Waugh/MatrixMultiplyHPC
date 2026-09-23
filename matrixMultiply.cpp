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
// ---------------------START OF VERSION ONE-------------------------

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
// ---------------------END OF VERSION ONE-------------------------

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

// ---------------------START OF VERSION TWO-------------------------
// int i,j,k;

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
// ---------------------END OF VERSION TWO-------------------------

// ---------------------START OF VERSION THREE-------------------------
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
// ---------------------END OF VERSION THREE-------------------------

// ---------------------START OF VERSION FOUR-------------------------
// AVX requires ptr hence we are typecasting them
// const float* Aptr = (const float*)A;
// const float* Bptr = (const float*)B;
// float* Cptr = (float*)C;

// __m256 = 8 floats ->32 bits each hence 256 bits
// 4 COMPLEX NUMBERS EACH
// [[A], [B]] -> A.real(), A.imag()
// [[Ar], [Ai], [Br], [Bi]]
// so we iterate a multiple of 8.
// const int left_overN = N - (N % 8);

// // AVX = 16 REGISTERS
// // 8 rows + 4 columns 
// #pragma omp parallel for // split across 4 cores
// for(int j = 0; j < N; j++)
// {

//     for (int i = 0; i < left_overN; i += 8)
//     {
//         // B[k + j*N]
        
//         float* cr = &Cptr[2*(i + j*N)];
//         // do avx stuff and replace load with set
//         __m256 c_r1 = _mm256_setzero_ps();
//         __m256 c_r2 = _mm256_setzero_ps();
        
//         // iterate for 8 rows
//         // swapped loops around so some comments may be wrong and refers to previous logic
//         for (int k = 0; k < N; k++)
//         {
//             const float* a_again_real = &Aptr[2*(i + k*N)];

//             const float br = Bptr[2*(k + j*N)];
//             const float bi = Bptr[2*(k + j*N) + 1];

//             const __m256 avx_br = _mm256_set1_ps(br);
//             const __m256 avx_bi = _mm256_set1_ps(bi);
//             // now we load 
        
//             // we wanna use 2 registers - > can only fit 4C in a 256 since its 32 x 8
//             // 8 being 8 floats hence -> 4 complex numbers
//             // remember this is row 0-3
//             const __m256 a_again_8_float_max_r1 = _mm256_loadu_ps(a_again_real);
//             // then row 4-7
//             const __m256 a_again_8_float_max_r2 = _mm256_loadu_ps(a_again_real + 8);

//             // 8 rows so 8 complex numbers
//             // we have A[ar, ai]
//             // total_x += a.real() * b.real() - a.imag() * b.imag();
//             // total_y += a.real() * b.imag() + a.imag() * b.real();
//             //  |
//             //  |
//             //  |
//             // new real = ar·br − ai·bi
//             // new imag = ai·br + ar·bi  
//             // we need A[ar, ai] x [br, br] = A[ar*br, ai*br] <<<this is good
//             // and A[ar, ai] x [bi, bi] = A[ar*bi, ai*bi] <<<fuck
            
//             // permute A
//             // |B3||B2|B1|B0|
//             // reverse
//             // |2|3|0|1| in binary, it only does for 4 bits each
//             // const __m256 a_permuted_r1 = _mm256_permute_ps(a_again_8_float_max_r1, 10110001)
//             const __m256 a_permuted_r1 = _mm256_permute_ps(a_again_8_float_max_r1, 0xB1);
//             // now permute second register
//             // const __m256 a_permuted_r2 = _mm256_permute_ps(a_again_8_float_max_r2, 10110001)
//             const __m256 a_permuted_r2 = _mm256_permute_ps(a_again_8_float_max_r2, 0xB1);
//             // and A[ai, ar] x [bi, bi] = A[ai*bi, ar*bi]  << fair dinkum

//             // we need to subract real and add imag
//             // and they are already in those indices -> even odd
//             // -----------------------------------A[ar, ai] x [br, br] = A[ar*br, ai*br]----------A[ai, ar] x [bi, bi] = A[ai*bi, ar*bi]
//             const __m256 final_r1 = _mm256_addsub_ps(_mm256_mul_ps(a_again_8_float_max_r1, avx_br), _mm256_mul_ps(a_permuted_r1, avx_bi));
//             // for the second register -> other 4 C numbers
//             const __m256 final_r2 = _mm256_addsub_ps(_mm256_mul_ps(a_again_8_float_max_r2, avx_br), _mm256_mul_ps(a_permuted_r2, avx_bi));

//             // accumulate
//             c_r1 = _mm256_add_ps(c_r1, final_r1);
//             c_r2 = _mm256_add_ps(c_r2, final_r2);

//         }
//         // load c matrix
//         // add running total
//         _mm256_storeu_ps(cr, c_r1);
//         _mm256_storeu_ps(cr + 8, c_r2);
//         // leftover in case niot divisble peroperly
//     }
//     // leftover rows, one at a time, each with its own full k sum
//     for (int i = left_overN; i < N; i++)
//     {
    //         float tr = 0.0f, ti = 0.0f;
    //         for (int k = 0; k < N; k++)
    //         {
        //             const float ar = Aptr[2*(i + k*N)];
        //             const float ai = Aptr[2*(i + k*N) + 1];
        //             const float br = Bptr[2*(k + j*N)];Hi Fred,
        //             const float bi = Bptr[2*(k + j*N) + 1];
//             tr += ar*br - ai*bi;
//             ti += ar*bi + ai*br;
//         }
//         Cptr[2*(i + j*N)]     = tr;
//         Cptr[2*(i + j*N) + 1] = ti;
//     }
// }
// // 10-12 registers out of 16 used so far
// // include 8 accumulators instead of 2: 4 complex numbers total instead of just 1 complex number
// do 4 columns at a time?? -> 8 floats
// max 2048 x 8 bytes
// ~16k
// (base) s4882967@login0:~$ lscpu | grep -i cache
// L1d cache:           32K
// L1i cache:           32K
// L2 cache:            512K
// L3 cache:            16384K
// this is on login node but good reference
// ---------------------END OF VERSION FOUR-------------------------



// ---------------------START OF VERSION FIVE - FINAL-------------------------
// 
// I had to, i just couldn't otherwise :(
#define LOAD _mm256_loadu_ps
#define VECTORISE_SINGULAR_VAL _mm256_set1_ps
#define ADD _mm256_add_ps
#define MUL _mm256_mul_ps
#define WRITE_OUT _mm256_storeu_ps
#define PERMUTE _mm256_permute_ps

// AVX requires ptr as param so we be typecasting them
const float* Aptr = (const float*)A;
const float* Bptr = (const float*)B;
float* Cptr = (float*)C;

// round down to a multiple of 8 / 4 -> how much the vector tiles can cover
// no semicolon at the end of a #define, otherwise it gets pasted into the code
#define ROUND_DOWN_8(n) ((n) - (n) % 8)
#define ROUND_DOWN_4(n) ((n) - (n) % 4)

// rows covered by the 8-row tiles --- columns covered by the 4-column tiles.
// anything past these is handled by the plain leftover loop at the bottom
const int rows_for_avx = ROUND_DOWN_8(N);
const int cols_for_avx = ROUND_DOWN_4(N);

// cache block sizes. these decide how big a piece of the matrices we work on
// at once, so that piece stays in cache instead of being re-read from RAM.
// picked by measuring - try other values if you have time.
//---A slice: 256 rows x 128 k x 8 bytes = 256KB
//---B slice: 128 k    x 64 cols x 8 bytes = 64KB
//---C block: 256 rows x 64 cols x 8 bytes = 128KB
//   ~448KB total, roughly the 512KB L2 on the EPYC
const int i_cache = 256;
const int j_cache = 64;
// 2048 x 8 bytes = 16k per column, x 128 columns = 2048kb = 2MB
const int k_cache = 128;

// zero the whole of C first 
// needed because each k block ADDS onto what the previous k block left behind,
// and the very first block loads C before adding. so C must start clean.
#pragma omp parallel for
for (int j = 0; j < N; j++)
{
    // start of column j
    float* c_vec = Cptr + 2*(j*N);     

    // 2*N floats = N complex numbers
    for (int t = 0; t < 2*N; t++)           
        c_vec[t] = 0.0f;
}

// k blocks (outermost so a slice of A stays in cache)
for (int k_block = 0; k_block < N; k_block += k_cache)
{
    // don't run past the end of the matrix on the last block
    const int k_end = (k_block + k_cache < N) ? (k_block + k_cache) : N;

    // splitting the column blocks across the 4 cores.
    #pragma omp parallel for
    for (int j_block = 0; j_block < cols_for_avx; j_block += j_cache)
    {
        // clamp to cols_for_avx, NOT to N - the leftover columns are done later
        const int j_end = (j_block + j_cache < cols_for_avx) ? (j_block + j_cache) : cols_for_avx;

        for (int i_block = 0; i_block < rows_for_avx; i_block += i_cache)
        {
            // same here
            const int i_end = (i_block + i_cache < rows_for_avx) ? (i_block + i_cache) : rows_for_avx;

            // ---- 4 columns at a time ----
            // one A  gets used by all 4 columns down
            for (int jb = j_block; jb < j_end; jb += 4)
            {
                // REMEMBER address for avx function not itself directly
                float * c_col0 = &Cptr[2*((jb+0)*N)];
                float * c_col1 = &Cptr[2*((jb+1)*N)];
                float * c_col2 = &Cptr[2*((jb+2)*N)];
                float * c_col3 = &Cptr[2*((jb+3)*N)];

                // ---- 8 rows at a time ----
                // 8 rows are neighbours in memory so AVX can do them together
                for (int ib = i_block; ib < i_end; ib += 8)
                {
                    
                    // this is the accumulators for matrix C. The maths worked out to have 4 max.
                    __m256 acc_c0_r1 = LOAD(c_col0 + 2*ib);     
                    __m256 acc_c0_r2 = LOAD(c_col0 + 2*ib + 8);  
                    __m256 acc_c1_r1 = LOAD(c_col1 + 2*ib);
                    __m256 acc_c1_r2 = LOAD(c_col1 + 2*ib + 8);
                    __m256 acc_c2_r1 = LOAD(c_col2 + 2*ib);
                    __m256 acc_c2_r2 = LOAD(c_col2 + 2*ib + 8);
                    __m256 acc_c3_r1 = LOAD(c_col3 + 2*ib);
                    __m256 acc_c3_r2 = LOAD(c_col3 + 2*ib + 8);

                    // ---- the sum, but only over THIS k block ----
                    for (int k = k_block; k < k_end; k++)
                    {
                        // A(ib,k) onwards. 2* because each complex is 2 floats
                        const float* a_again_real = &Aptr[2*(ib + k*N)];

                        // 8 rows of A, loaded ONCE, shared by all 4 columns below
                        const __m256 a_again_8_float_max_r1 = LOAD(a_again_real);
                        const __m256 a_again_8_float_max_r2 = LOAD(a_again_real + 8);

                        // permute A: swap each [real, imag] pair -> [imag, real]
                        // we have A[ar, ai]
                        // new real = ar*br - ai*bi
                        // new imag = ai*br + ar*bi
                        // A[ar, ai] x [br, br] = A[ar*br, ai*br] 
                        // A[ai, ar] x [bi, bi] = A[ai*bi, ar*bi] 
                        // 0xB1 = 10110001 in binary
                        const __m256 a_permuted_r1 = PERMUTE(a_again_8_float_max_r1, 0xB1);
                        const __m256 a_permuted_r2 = PERMUTE(a_again_8_float_max_r2, 0xB1);

                        // 4 col max since maths worked out to maximise 16 registers, 14 i think.
                        const float* b_col0 = &Bptr[2*(k + (jb+0)*N)];
                        const float* b_col1 = &Bptr[2*(k + (jb+1)*N)];
                        const float* b_col2 = &Bptr[2*(k + (jb+2)*N)];
                        const float* b_col3 = &Bptr[2*(k + (jb+3)*N)];

                        // only 2 registers for B, reused for each column in turn.
                        // [0] is the real part, [1] is the imag part.
                        // set1 copies one number into all 8 slots because every
                        // row of the tile gets multiplied by the SAME b
                        __m256 avx_br, avx_bi;

                        // C = jb + 0
                        // addsub subtracts in the even (real) slots and adds in
                        // the odd (imag) slots, which is exactly the formula above
                        
                        avx_br = VECTORISE_SINGULAR_VAL(b_col0[0]);
                        avx_bi = VECTORISE_SINGULAR_VAL(b_col0[1]);
                        acc_c0_r1 = ADD(acc_c0_r1, _mm256_addsub_ps(MUL(a_again_8_float_max_r1, avx_br), MUL(a_permuted_r1, avx_bi)));
                        acc_c0_r2 = ADD(acc_c0_r2, _mm256_addsub_ps(MUL(a_again_8_float_max_r2, avx_br), MUL(a_permuted_r2, avx_bi)));

                        // C = jb + 1 
                        avx_br = VECTORISE_SINGULAR_VAL(b_col1[0]);
                        avx_bi = VECTORISE_SINGULAR_VAL(b_col1[1]);
                        acc_c1_r1 = ADD(acc_c1_r1, _mm256_addsub_ps(MUL(a_again_8_float_max_r1, avx_br),MUL(a_permuted_r1, avx_bi)));
                        acc_c1_r2 = ADD(acc_c1_r2, _mm256_addsub_ps(MUL(a_again_8_float_max_r2, avx_br),MUL(a_permuted_r2, avx_bi)));

                        // C = jb + 2 
                        avx_br = VECTORISE_SINGULAR_VAL(b_col2[0]);
                        avx_bi = VECTORISE_SINGULAR_VAL(b_col2[1]);
                        acc_c2_r1 = ADD(acc_c2_r1, _mm256_addsub_ps(MUL(a_again_8_float_max_r1, avx_br),MUL(a_permuted_r1, avx_bi)));
                        acc_c2_r2 = ADD(acc_c2_r2, _mm256_addsub_ps(MUL(a_again_8_float_max_r2, avx_br),MUL(a_permuted_r2, avx_bi)));
                        
                        // C = jb + 2 
                        avx_br = VECTORISE_SINGULAR_VAL(b_col3[0]);
                        avx_bi = VECTORISE_SINGULAR_VAL(b_col3[1]);
                        acc_c3_r1 = ADD(acc_c3_r1, _mm256_addsub_ps(MUL(a_again_8_float_max_r1, avx_br),MUL(a_permuted_r1, avx_bi)));
                        acc_c3_r2 = ADD(acc_c3_r2, _mm256_addsub_ps(MUL(a_again_8_float_max_r2, avx_br),MUL(a_permuted_r2, avx_bi)));
                    }

                    // writing the tile back so the NEXT k block can pick it up
                    WRITE_OUT(c_col0 + 2*ib,     acc_c0_r1);
                    WRITE_OUT(c_col0 + 2*ib + 8, acc_c0_r2);
                    WRITE_OUT(c_col1 + 2*ib,     acc_c1_r1);
                    WRITE_OUT(c_col1 + 2*ib + 8, acc_c1_r2);
                    WRITE_OUT(c_col2 + 2*ib,     acc_c2_r1);
                    WRITE_OUT(c_col2 + 2*ib + 8, acc_c2_r2);
                    WRITE_OUT(c_col3 + 2*ib,     acc_c3_r1);
                    WRITE_OUT(c_col3 + 2*ib + 8, acc_c3_r2);
                }
            }
        }
    }
}

// ---------------------- LEFTOVERS ----------------------
#pragma omp parallel for
for (int j = 0; j < N; j++)
{
    const int i_start = (j < cols_for_avx) ? rows_for_avx : 0;
    
    for (int i = i_start; i < N; i++)
    {
        // plain running total, same as earlier versions
        float total_x = 0.0f, total_y = 0.0f;

        for (int k = 0; k < N; k++)
        {
            const float ar = Aptr[2*(i + k*N)];
            const float ai = Aptr[2*(i + k*N) + 1];
            const float br = Bptr[2*(k + j*N)];
            const float bi = Bptr[2*(k + j*N) + 1];

            // total_x += a.real() * b.real() - a.imag() * b.imag();
            // total_y += a.real() * b.imag() + a.imag() * b.real();
            total_x += ar*br - ai*bi;
            total_y += ar*bi + ai*br;
        }

        Cptr[2*(i + j*N)] = total_x;
        Cptr[2*(i + j*N) + 1] = total_y;
    }
}
// ---------------------END OF VERSION FIVE - FINAL-------------------------


return STUDENTID; 			 			  	 	   	  	 			 	      

}
 			 			  	 	   	  	 			 	      
