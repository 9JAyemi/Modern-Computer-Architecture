#ifndef TEST_MATRIX_OPS_H
#define TEST_MATRIX_OPS_H

void test_matmul_square_matrices(void);
void test_matmul_incompatible_dimensions(void);

void test_matmul_thread_square_matrices(void);
void test_matmul_thread_rectangular(void);
void test_matmul_thread_incompatible_dimensions(void);
void test_matmul_thread_fewer_rows_than_threads(void);
void test_matmul_thread_matches_naive(void);

#endif /* TEST_MATRIX_OPS_H */
