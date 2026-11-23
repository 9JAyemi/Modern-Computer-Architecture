#ifndef MATRIX_OPS_H
#define MATRIX_OPS_H

#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>

// Number of worker threads used by matmul_thread. The Slurm job on the
// ece5755 node gets 8 cores, so 8 threads (one per core) is the default.
// Override at compile time, e.g. -DMATMUL_NUM_THREADS=4.
#ifndef MATMUL_NUM_THREADS
#define MATMUL_NUM_THREADS 8
#endif

// Cache line size in bytes. Every row of the output matrix produced by
// matmul_thread starts on its own cache line and is padded to a whole number
// of cache lines, so no two threads ever write the same line (no false sharing).
#ifndef CACHE_LINE_SIZE
#define CACHE_LINE_SIZE 64
#endif

float **matmul(float **A, float **B, int A_rows, int A_cols, int B_rows, int B_cols);
float **matmul_thread(float **A, float **B, int A_rows, int A_cols, int B_rows, int B_cols);

#endif /* MATRIX_OPS_H */
