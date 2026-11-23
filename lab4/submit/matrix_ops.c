#include "matrix_ops.h"

// Naive matrix multiplication from Lab 1 (baseline): C = A * B, i-j-k order.
float **matmul(float **A, float **B, int A_rows, int A_cols, int B_rows, int B_cols)
{
    if (A == NULL || B == NULL || A_cols != B_rows || A_rows <= 0 || B_cols <= 0)
    {
        return NULL; // Incompatible or invalid matrix dimensions
    }

    // Allocate memory for the result matrix
    float **C = (float **)malloc(A_rows * sizeof(float *));
    if (C == NULL)
    {
        return NULL;
    }
    for (int i = 0; i < A_rows; i++)
    {
        C[i] = (float *)malloc(B_cols * sizeof(float));
    }

    // Perform matrix multiplication
    for (int i = 0; i < A_rows; i++)
    {
        for (int j = 0; j < B_cols; j++)
        {
            C[i][j] = 0.0f;
            for (int k = 0; k < A_cols; k++)
            {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }

    return C;
}

/* ------------------------------------------------------------------------ */
/* Multithreaded matrix multiplication                                       */
/* ------------------------------------------------------------------------ */

// Work description handed to each worker thread. All threads share the
// read-only inputs A and B; each thread owns the half-open range of output
// rows [row_start, row_end) and is the only thread that writes those rows of C.
typedef struct
{
    float **A;
    float **B;
    float **C;
    int A_cols; // == B_rows, the length of the dot products
    int B_cols;
    int row_start;
    int row_end;
} matmul_thread_args_t;

// Body of each worker thread: computes C[i][j] for every row i it owns using
// the same i-j-k loop as matmul(), so the arithmetic (and therefore the
// floating-point result) is identical to the single-threaded version.
static void *matmul_worker(void *arg)
{
    matmul_thread_args_t *w = (matmul_thread_args_t *)arg;

    for (int i = w->row_start; i < w->row_end; i++)
    {
        float *A_row = w->A[i];
        float *C_row = w->C[i];
        for (int j = 0; j < w->B_cols; j++)
        {
            // Accumulate in a local variable and store once, so the thread
            // writes each element of its output rows exactly one time.
            float sum = 0.0f;
            for (int k = 0; k < w->A_cols; k++)
            {
                sum += A_row[k] * w->B[k][j];
            }
            C_row[j] = sum;
        }
    }

    return NULL;
}

// Frees the first n rows of C and C itself (used on allocation failure).
static void free_rows(float **C, int n)
{
    for (int i = 0; i < n; i++)
    {
        free(C[i]);
    }
    free(C);
}

// Multithreaded matmul: C = A * B.
//
// Parallelization strategy (data parallelism over the output matrix):
//   - The A_rows rows of C are split into MATMUL_NUM_THREADS contiguous,
//     near-equal blocks; thread t computes rows [t*A_rows/T, (t+1)*A_rows/T).
//   - Threads only read A and B and only write their own rows of C, so no
//     locks or other synchronization are needed apart from pthread_join.
//   - Each row of C is allocated cache-line aligned and padded to a multiple
//     of CACHE_LINE_SIZE bytes, so rows belonging to different threads can
//     never share a cache line (avoids false sharing at block boundaries).
float **matmul_thread(float **A, float **B, int A_rows, int A_cols, int B_rows, int B_cols)
{
    if (A == NULL || B == NULL || A_cols != B_rows || A_rows <= 0 || B_cols <= 0)
    {
        return NULL; // Incompatible or invalid matrix dimensions
    }

    // Allocate the result matrix with cache-line aligned, padded rows
    float **C = (float **)malloc(A_rows * sizeof(float *));
    if (C == NULL)
    {
        return NULL;
    }
    size_t row_bytes = (size_t)B_cols * sizeof(float);
    size_t padded_bytes = (row_bytes + CACHE_LINE_SIZE - 1) / CACHE_LINE_SIZE * CACHE_LINE_SIZE;
    for (int i = 0; i < A_rows; i++)
    {
        void *row = NULL;
        if (posix_memalign(&row, CACHE_LINE_SIZE, padded_bytes) != 0)
        {
            free_rows(C, i);
            return NULL;
        }
        C[i] = (float *)row; // freed with free(), like rows from malloc()
    }

    // Never use more threads than there are rows to compute
    int num_threads = MATMUL_NUM_THREADS < A_rows ? MATMUL_NUM_THREADS : A_rows;
    if (num_threads < 1)
    {
        num_threads = 1;
    }

    pthread_t threads[num_threads];
    matmul_thread_args_t args[num_threads];
    int created[num_threads];

    // Launch one worker per block of rows
    for (int t = 0; t < num_threads; t++)
    {
        args[t].A = A;
        args[t].B = B;
        args[t].C = C;
        args[t].A_cols = A_cols;
        args[t].B_cols = B_cols;
        args[t].row_start = (int)((long long)t * A_rows / num_threads);
        args[t].row_end = (int)((long long)(t + 1) * A_rows / num_threads);

        created[t] = (pthread_create(&threads[t], NULL, matmul_worker, &args[t]) == 0);
        if (!created[t])
        {
            // Could not start a thread: compute this block on the calling
            // thread instead so the result is still complete and correct.
            matmul_worker(&args[t]);
        }
    }

    // Wait for every worker to finish before returning C
    for (int t = 0; t < num_threads; t++)
    {
        if (created[t])
        {
            pthread_join(threads[t], NULL);
        }
    }

    return C;
}
