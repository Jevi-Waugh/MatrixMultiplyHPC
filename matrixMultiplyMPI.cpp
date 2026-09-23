#include <matrixMultiplyMPI.h>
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
int matrixMultiply_MPI(int N, const floatType* A, const floatType* B, floatType* C, int* flags, int flagCount){ 			 			  	 	   	  	 			 	      
if (N<=0) { return STUDENTID;}//Your code must be able to deal with N=0 scenario without crashing. 			 			  	 	   	  	 			 	      

//WRITE YOUR CODE HERE

#define LOAD _mm256_loadu_ps
#define VECTORISE_SINGULAR_VAL _mm256_set1_ps
#define ADD _mm256_add_ps
#define MUL _mm256_mul_ps
#define WRITE_OUT _mm256_storeu_ps
#define PERMUTE _mm256_permute_ps

// ---- who am I, and how many of us are there? ----
// no rank/size parameter in the signature, so we ask MPI ourselves
int my_rank, world_size;
MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
MPI_Comm_size(MPI_COMM_WORLD, &world_size);

// ---- which columns of C are mine ----
// split the N columns as evenly as possible. if N doesn't divide evenly the
// first (N % world_size) ranks each take one extra column.
// e.g. N=2051, 2 nodes -> rank 0 gets cols 0..1025, rank 1 gets 1026..2050
const int base_cols  = N / world_size;
const int extra_cols = N % world_size;
const int my_cols    = base_cols + (my_rank < extra_cols ? 1 : 0);
const int my_first_col = my_rank * base_cols + (my_rank < extra_cols ? my_rank : extra_cols);
const int my_last_col  = my_first_col + my_cols;   // one PAST my last column

// AVX requires ptr as param so we be typecasting them
const float* Aptr = (const float*)A;
const float* Bptr = (const float*)B;
float* Cptr = (float*)C;

// round down to a multiple of 8 / 4 -> how much the vector tiles can cover
// no semicolon at the end of a #define, otherwise it gets pasted into the code
#define ROUND_DOWN_8(n) ((n) - (n) % 8)
#define ROUND_DOWN_4(n) ((n) - (n) % 4)

// rows covered by the 8-row tiles. same as the CPU version, all rows are mine
const int rows_for_avx = ROUND_DOWN_8(N);

// columns covered by the 4-column tiles, WITHIN MY SLICE.
// this is the one that changes for MPI: my slice is my_cols wide, and my_cols
// is NOT necessarily a multiple of 4, so round MY WIDTH down, not N.
// anything past this falls to the leftover loop at the bottom.
const int my_cols_for_avx = my_first_col + ROUND_DOWN_4(my_cols);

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

// zero MY columns of C
// needed because each k block ADDS onto what the previous k block left behind,
// and the very first block loads C before adding. so C must start clean.
// only my columns: the other ranks zero their own, and the Allgatherv at the
// bottom overwrites my copy of theirs anyway
#pragma omp parallel for
for (int j = my_first_col; j < my_last_col; j++)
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
    // starts at MY first column, stops at MY tiled limit
    #pragma omp parallel for
    for (int j_block = my_first_col; j_block < my_cols_for_avx; j_block += j_cache)
    {
        // clamp to my_cols_for_avx, NOT to N - the leftover columns are done later
        const int j_end = (j_block + j_cache < my_cols_for_avx) ? (j_block + j_cache) : my_cols_for_avx;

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

                        // C = jb + 3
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

// ---------------------- LEFTOVERS (my columns only) ----------------------
// 1. rows past rows_for_avx, for my columns the tiles DID cover
// 2. every row, for my columns past my_cols_for_avx
#pragma omp parallel for
for (int j = my_first_col; j < my_last_col; j++)
{
    const int i_start = (j < my_cols_for_avx) ? rows_for_avx : 0;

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

// ---------------------- SHARE THE RESULT ----------------------
// each rank has only ITS columns of C filled in. the benchmark does A = A*B
// in a chain, so EVERY rank needs the complete C before the next multiply.
// column major is lucky here: my columns are one contiguous block of memory,
// so there is nothing to pack or unpack.
// counts are in FLOATS not complex, hence the 2*: one column = N complex = 2*N floats
{
    int* recv_counts   = new int[world_size];   // how many floats each rank contributes
    int* displacements = new int[world_size];   // where each rank's block starts

    for (int r = 0; r < world_size; r++)
    {
        const int r_cols  = base_cols + (r < extra_cols ? 1 : 0);
        const int r_start = r * base_cols + (r < extra_cols ? r : extra_cols);
        recv_counts[r]   = 2 * N * r_cols;
        displacements[r] = 2 * N * r_start;
    }

    // MPI_IN_PLACE: my piece is already sitting in the right spot in C,
    // so don't copy it, just fill in everyone else's
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                   Cptr, recv_counts, displacements, MPI_FLOAT,
                   MPI_COMM_WORLD);

    delete[] recv_counts;
    delete[] displacements;
}

return STUDENTID;		 			  	 	   	  	 			 	      

} 			 			  	 	   	  	 			 	      
