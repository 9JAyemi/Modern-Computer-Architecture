// Side experiment for the report (not part of the submission): measures the
// cost of false sharing by comparing two ways of splitting C among T threads.
//   mode 0 "rowblock": thread t owns a contiguous block of rows (as in
//                      matmul_thread); no two threads write the same line.
//   mode 1 "colcyclic": thread t owns columns j with j % T == t, so the 16
//                      floats of every 64-byte line of C are written by
//                      different threads -> the line ping-pongs between cores.
// Both accumulate directly into C[i][j] (one store per k iteration, like the
// Lab 1 matmul) so that writes to C are frequent.
// Usage: ./false_sharing size mode threads
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { float **A, **B, **C; int n, t, T, mode; } args_t;

static void *work(void *p)
{
    args_t *a = p;
    int n = a->n;
    if (a->mode == 0) {
        int r0 = (long long)a->t * n / a->T, r1 = (long long)(a->t + 1) * n / a->T;
        for (int i = r0; i < r1; i++)
            for (int j = 0; j < n; j++) {
                a->C[i][j] = 0.0f;
                for (int k = 0; k < n; k++) a->C[i][j] += a->A[i][k] * a->B[k][j];
            }
    } else {
        for (int i = 0; i < n; i++)
            for (int j = a->t; j < n; j += a->T) {
                a->C[i][j] = 0.0f;
                for (int k = 0; k < n; k++) a->C[i][j] += a->A[i][k] * a->B[k][j];
            }
    }
    return NULL;
}

int main(int argc, char **argv)
{
    int n = atoi(argv[1]), mode = atoi(argv[2]), T = atoi(argv[3]);
    float **A = malloc(n * sizeof *A), **B = malloc(n * sizeof *B), **C = malloc(n * sizeof *C);
    for (int i = 0; i < n; i++) {
        A[i] = malloc(n * sizeof(float)); B[i] = malloc(n * sizeof(float));
        posix_memalign((void **)&C[i], 64, n * sizeof(float));
        for (int j = 0; j < n; j++) { A[i][j] = rand() / (float)RAND_MAX; B[i][j] = rand() / (float)RAND_MAX; }
    }
    pthread_t th[64]; args_t ar[64];
    for (int t = 0; t < T; t++) {
        ar[t] = (args_t){A, B, C, n, t, T, mode};
        pthread_create(&th[t], NULL, work, &ar[t]);
    }
    for (int t = 0; t < T; t++) pthread_join(th[t], NULL);
    printf("%f\n", C[n / 2][n / 3]);
    return 0;
}
