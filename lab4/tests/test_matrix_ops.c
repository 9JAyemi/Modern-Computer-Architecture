#include "unity/unity.h"
#include "../kernel/kernel.h"
#include "test_matrix_ops.h"


#define EPSILON 0.000001f

void assert_float_array_equal_matmul(float **expected, float **actual, int rows, int cols)
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            UNITY_TEST_ASSERT_FLOAT_WITHIN(EPSILON, expected[i][j], actual[i][j], __LINE__, "Arrays Not Equal!");
        }
    }
}

void test_matmul_square_matrices(void)
{
    // Setup
    float **A = (float **)malloc(2 * sizeof(float *));
    for (int i = 0; i < 2; i++)
    {
        A[i] = (float *)malloc(2 * sizeof(float));
    }
    A[0][0] = 1.0f;
    A[0][1] = 2.0f;
    A[1][0] = 3.0f;
    A[1][1] = 4.0f;

    float **B = (float **)malloc(2 * sizeof(float *));
    for (int i = 0; i < 2; i++)
    {
        B[i] = (float *)malloc(2 * sizeof(float));
    }
    B[0][0] = 2.0f;
    B[0][1] = 0.0f;
    B[1][0] = 1.0f;
    B[1][1] = 2.0f;

    float **expected = (float **)malloc(2 * sizeof(float *));
    for (int i = 0; i < 2; i++)
    {
        expected[i] = (float *)malloc(2 * sizeof(float));
    }
    expected[0][0] = 4.0f;
    expected[0][1] = 4.0f;
    expected[1][0] = 10.0f;
    expected[1][1] = 8.0f;

    // Run function under test
    float **C = matmul(A, B, 2, 2, 2, 2);

    // Check expectations
    assert_float_array_equal_matmul(expected, C, 2, 2);

    // Cleanup
    for (int i = 0; i < 2; i++)
    {
        free(A[i]);
        free(B[i]);
        free(C[i]);
        free(expected[i]);
    }
    free(A);
    free(B);
    free(C);
    free(expected);
}

void test_matmul_incompatible_dimensions(void)
{
    // Setup
    float **A = (float **)malloc(2 * sizeof(float *));
    for (int i = 0; i < 2; i++)
    {
        A[i] = (float *)malloc(3 * sizeof(float));
    }

    float **B = (float **)malloc(2 * sizeof(float *));
    for (int i = 0; i < 2; i++)
    {
        B[i] = (float *)malloc(2 * sizeof(float));
    }

    // Run function under test
    float **C = matmul(A, B, 2, 3, 2, 2);

    // Check expectations
    UNITY_TEST_ASSERT_NULL(C, __LINE__, "Expected NULL!");

    // Cleanup
    for (int i = 0; i < 2; i++)
    {
        free(A[i]);
        free(B[i]);
    }
    free(A);
    free(B);
}

/* ---------------- matmul_thread tests ---------------- */

static float **alloc_matrix(int rows, int cols)
{
    float **M = (float **)malloc(rows * sizeof(float *));
    for (int i = 0; i < rows; i++)
    {
        M[i] = (float *)malloc(cols * sizeof(float));
    }
    return M;
}

static float **random_matrix(int rows, int cols)
{
    float **M = alloc_matrix(rows, cols);
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            M[i][j] = (float)rand() / RAND_MAX - 0.5f;
    return M;
}

static void free_matrix_rows(float **M, int rows)
{
    for (int i = 0; i < rows; i++)
        free(M[i]);
    free(M);
}

// matmul_thread must produce exactly the same values as matmul
static void check_thread_matches_naive(int m, int n, int p)
{
    float **A = random_matrix(m, n);
    float **B = random_matrix(n, p);
    float **expected = matmul(A, B, m, n, n, p);
    float **C = matmul_thread(A, B, m, n, n, p);
    TEST_ASSERT_NOT_NULL(C);
    assert_float_array_equal_matmul(expected, C, m, p);
    free_matrix_rows(A, m);
    free_matrix_rows(B, n);
    free_matrix_rows(expected, m);
    free_matrix_rows(C, m);
}

void test_matmul_thread_square_matrices(void)
{
    float **A = alloc_matrix(2, 2);
    float **B = alloc_matrix(2, 2);
    float **expected = alloc_matrix(2, 2);
    A[0][0] = 1.0f; A[0][1] = 2.0f; A[1][0] = 3.0f; A[1][1] = 4.0f;
    B[0][0] = 2.0f; B[0][1] = 0.0f; B[1][0] = 1.0f; B[1][1] = 2.0f;
    expected[0][0] = 4.0f; expected[0][1] = 4.0f;
    expected[1][0] = 10.0f; expected[1][1] = 8.0f;

    float **C = matmul_thread(A, B, 2, 2, 2, 2);
    TEST_ASSERT_NOT_NULL(C);
    assert_float_array_equal_matmul(expected, C, 2, 2);

    free_matrix_rows(A, 2);
    free_matrix_rows(B, 2);
    free_matrix_rows(expected, 2);
    free_matrix_rows(C, 2);
}

void test_matmul_thread_rectangular(void)
{
    // 2x3 * 3x2
    float **A = alloc_matrix(2, 3);
    float **B = alloc_matrix(3, 2);
    float a[2][3] = {{1, 2, 3}, {4, 5, 6}};
    float b[3][2] = {{7, 8}, {9, 10}, {11, 12}};
    for (int i = 0; i < 2; i++) for (int j = 0; j < 3; j++) A[i][j] = a[i][j];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 2; j++) B[i][j] = b[i][j];
    float **expected = alloc_matrix(2, 2);
    expected[0][0] = 58.0f; expected[0][1] = 64.0f;
    expected[1][0] = 139.0f; expected[1][1] = 154.0f;

    float **C = matmul_thread(A, B, 2, 3, 3, 2);
    TEST_ASSERT_NOT_NULL(C);
    assert_float_array_equal_matmul(expected, C, 2, 2);

    free_matrix_rows(A, 2);
    free_matrix_rows(B, 3);
    free_matrix_rows(expected, 2);
    free_matrix_rows(C, 2);
}

void test_matmul_thread_incompatible_dimensions(void)
{
    float **A = alloc_matrix(2, 3);
    float **B = alloc_matrix(2, 2);
    float **C = matmul_thread(A, B, 2, 3, 2, 2);
    TEST_ASSERT_NULL(C);
    free_matrix_rows(A, 2);
    free_matrix_rows(B, 2);
}

void test_matmul_thread_fewer_rows_than_threads(void)
{
    check_thread_matches_naive(1, 5, 7);  // single row
    check_thread_matches_naive(3, 17, 1); // single column, 3 rows
}

void test_matmul_thread_matches_naive(void)
{
    check_thread_matches_naive(64, 64, 64);
    check_thread_matches_naive(97, 53, 131); // rows not divisible by threads
    check_thread_matches_naive(200, 300, 15);
}
