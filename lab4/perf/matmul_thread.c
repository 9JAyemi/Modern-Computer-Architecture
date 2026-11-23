#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "kernel/matrix_ops.h"

float **generate_random_matrix(int rows, int cols) {
    float **matrix = (float **)malloc(rows * sizeof(float *));
    for (int i = 0; i < rows; i++) {
        matrix[i] = (float *)malloc(cols * sizeof(float));
        for (int j = 0; j < cols; j++) {
            matrix[i][j] = (float)rand() / RAND_MAX;
        }
    }
    return matrix;
}

void free_matrix(float **matrix, int rows) {
    for (int i = 0; i < rows; i++) {
        free(matrix[i]);
    }
    free(matrix);
}

// Usage: ./matmul_thread [size] [reps]
// Multiplies two random size x size matrices reps times with matmul_thread() so that
// the runtime of the program is dominated by the function under test.
int main(int argc, char *argv[]) {
    srand(time(NULL));
    int size = argc > 1 ? atoi(argv[1]) : 1300;
    int reps = argc > 2 ? atoi(argv[2]) : 1;
    int A_rows = size, A_cols = size, B_rows = size, B_cols = size;

    float **A = generate_random_matrix(A_rows, A_cols);
    float **B = generate_random_matrix(B_rows, B_cols);
    float **C = NULL;

    printf("Performing matmul_thread (size %d, reps %d)...\n", size, reps);
    for (int r = 0; r < reps; r++) {
        C = matmul_thread(A, B, A_rows, A_cols, B_rows, B_cols);
        if (C == NULL) {
            printf("matmul_thread failed.\n");
            return 1;
        }
        if (r < reps - 1) {
            free_matrix(C, A_rows); // only keep the last result
        }
    }

    // Cleanup
    free_matrix(A, A_rows);
    free_matrix(B, B_rows);
    if (C) free_matrix(C, A_rows); // C is NULL when reps == 0

    printf("matmul_thread completed.\n");
    return 0;
}
