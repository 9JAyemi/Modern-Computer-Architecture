// Optimized GPT-2 forward pass (ECE5755 / CS5754 Lab 5).
//
// Computes exactly the same model as gpt2.c (same weights, same block
// structure, same prediction), but:
//   1. Weights live in one contiguous, 2 MB-aligned, huge-page backed arena
//      instead of ~250K separate row mallocs.
//   2. Weight initialisation reproduces glibc's rand() stream bit-exactly with
//      an inlined generator, and splits the stream across threads using a
//      polynomial "jump-ahead" of the additive lagged-Fibonacci recurrence.
//   3. Linear layers process all tokens of the sequence at once, so every
//      weight row is streamed from DRAM once per forward pass instead of once
//      per token (the baseline is memory bound on this).
//   4. Linear layers use AVX-512 FMA intrinsics with a 2-row x 4-token register
//      tile and are parallelised across output rows with OpenMP.
//   5. All activations live in preallocated, reused scratch buffers.
//
// Build: see Makefile (gcc -O3 -march=native -fopenmp -ffp-contract=off).
//
// Ablation switches (each one disables a single optimisation; see Makefile):
//   -DLIBC_RAND    initialise weights with serial glibc rand() calls
//   -DNO_HUGEPAGE  do not madvise(MADV_HUGEPAGE) the weight arena
//   -DNO_BATCH     run every linear layer once per token (baseline dataflow)
//   -DSCALAR       plain C dot products instead of AVX-512 intrinsics

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <immintrin.h>
#include <omp.h>

#define EPSILON 1e-5f
#define EMBEDDING_SIZE 768
#define NUM_BLOCKS 12
#define NUM_HEADS 12
#define HEAD_DIM (EMBEDDING_SIZE / NUM_HEADS)
#define VOCAB_SIZE 50257
#define MAX_POSITION_EMBEDDINGS 1024
#define MLP_HIDDEN (4 * EMBEDDING_SIZE)

#define HUGE_PAGE (2u << 20)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------

typedef struct {
    float *w;  // w[out * in], row-major: row n holds the weights of output n
    float *b;  // b[out]
    int in;
    int out;
} LinearLayer;

typedef struct {
    LinearLayer q_mlp, k_mlp, v_mlp;
    LinearLayer first_block_MLP, second_block_MLP;
} BlockWeights;

typedef struct {
    float *wte;  // wte[VOCAB_SIZE * EMBEDDING_SIZE]
    float *wpe;  // wpe[MAX_POSITION_EMBEDDINGS * EMBEDDING_SIZE]
    BlockWeights blocks[NUM_BLOCKS];
    LinearLayer logits_mlp;
    float *arena;       // all weights, in rand() consumption order
    size_t arena_bytes;
    float *bias_arena;  // all biases (zero)
} GPT2Weights;

// Scratch buffers reused by every block.
typedef struct {
    float *ln, *q, *k, *v, *attn, *x_added, *hidden, *m, *scores;
} Workspace;

static void *alloc_huge(size_t bytes, size_t *rounded) {
    size_t sz = (bytes + HUGE_PAGE - 1) & ~(size_t)(HUGE_PAGE - 1);
    void *p = aligned_alloc(HUGE_PAGE, sz);
    if (!p) { perror("aligned_alloc"); exit(1); }
#ifndef NO_HUGEPAGE
    madvise(p, sz, MADV_HUGEPAGE);  // ask for 2 MB pages: 512x fewer faults/TLB misses
#endif
    if (rounded) *rounded = sz;
    return p;
}

// ---------------------------------------------------------------------------
// Bit-exact, parallel reproduction of glibc rand()  (TYPE_3: x^31 + x^3 + 1)
//
// glibc's generator is r[i] = r[i-3] + r[i-31] (mod 2^32), output r[i] >> 1.
// After srand(seed) it discards 310 values, so output k is r[344 + k].
// Because the recurrence is linear, r[313 + n] = sum_j c_j * r[313 + j] where
// sum_j c_j x^j = x^n mod (x^31 - x^28 - 1).  Computing x^n by repeated
// squaring lets each thread jump straight to its slice of the stream.
// ---------------------------------------------------------------------------

#define RDEG 31

static uint32_t rng_base[RDEG];  // r[313 .. 343]

static __attribute__((unused)) void rng_seed(uint32_t seed) {
    int32_t r[344];
    r[0] = (int32_t)seed;
    for (int i = 1; i < 31; i++) {
        int64_t v = (16807LL * r[i - 1]) % 2147483647;
        if (v < 0) v += 2147483647;
        r[i] = (int32_t)v;
    }
    for (int i = 31; i < 34; i++) r[i] = r[i - 31];
    for (int i = 34; i < 344; i++) r[i] = (int32_t)((uint32_t)r[i - 31] + (uint32_t)r[i - 3]);
    for (int j = 0; j < RDEG; j++) rng_base[j] = (uint32_t)r[313 + j];
}

// out = a * b mod (x^31 - x^28 - 1), coefficients mod 2^32
static void poly_mulmod(const uint32_t *a, const uint32_t *b, uint32_t *out) {
    uint32_t t[2 * RDEG - 1] = {0};
    for (int i = 0; i < RDEG; i++)
        for (int j = 0; j < RDEG; j++) t[i + j] += a[i] * b[j];
    for (int d = 2 * RDEG - 2; d >= RDEG; d--) {  // x^d = x^(d-3) + x^(d-31)
        t[d - 3] += t[d];
        t[d - 31] += t[d];
    }
    memcpy(out, t, sizeof(uint32_t) * RDEG);
}

// Fill win[0..30] with r[313 + n .. 343 + n], the 31 values preceding output n.
static void rng_jump(uint64_t n, uint32_t *win) {
    uint32_t res[RDEG] = {0}, base[RDEG] = {0};
    res[0] = 1;
    base[1] = 1;
    for (uint64_t e = n; e; e >>= 1) {
        if (e & 1) poly_mulmod(res, base, res);
        poly_mulmod(base, base, base);
    }
    for (int m = 0; m < RDEG; m++) {
        uint32_t v = 0;
        for (int j = 0; j < RDEG; j++) v += res[j] * rng_base[j];
        win[m] = v;
        // res *= x
        uint32_t top = res[RDEG - 1];
        memmove(res + 1, res, sizeof(uint32_t) * (RDEG - 1));
        res[0] = top;
        res[28] += top;
    }
}

// dst[i] = weight value for rand() output number (start + i), i < count.
#define RNG_CHUNK 4096
static __attribute__((unused)) void rng_fill(float *dst, uint64_t start, uint64_t count) {
    uint32_t win[RDEG + RNG_CHUNK];
    rng_jump(start, win);
    const float scale = (float)RAND_MAX;
    while (count) {
        int n = count < RNG_CHUNK ? (int)count : RNG_CHUNK;
        for (int i = RDEG; i < RDEG + n; i++) win[i] = win[i - 3] + win[i - 31];
        // Same float ops in the same order as the baseline (no FMA contraction).
        for (int i = 0; i < n; i++) {
            float r = (float)(int32_t)(win[RDEG + i] >> 1);
            dst[i] = (r / scale) * 0.02f - 0.01f;
        }
        memcpy(win, win + n, sizeof(uint32_t) * RDEG);
        dst += n;
        count -= n;
    }
}

// ---------------------------------------------------------------------------
// Weight initialisation
// ---------------------------------------------------------------------------

GPT2Weights initialize_weights(unsigned seed) {
    GPT2Weights W;
    const size_t E = EMBEDDING_SIZE;
    const size_t per_block = 3 * E * E + E * MLP_HIDDEN + MLP_HIDDEN * E;
    const size_t total = VOCAB_SIZE * E + MAX_POSITION_EMBEDDINGS * E +
                         NUM_BLOCKS * per_block + VOCAB_SIZE * E;
    const size_t bias_total = NUM_BLOCKS * (3 * E + MLP_HIDDEN + E) + VOCAB_SIZE;

    W.arena = alloc_huge(total * sizeof(float), &W.arena_bytes);
    W.bias_arena = calloc(bias_total, sizeof(float));

    // Lay the tensors out in exactly the order the baseline consumes rand().
    float *p = W.arena, *bp = W.bias_arena;
    W.wte = p; p += VOCAB_SIZE * E;
    W.wpe = p; p += MAX_POSITION_EMBEDDINGS * E;
#define CARVE(L, IN, OUT) do { (L).in = (IN); (L).out = (OUT); (L).w = p; p += (size_t)(IN) * (OUT); \
                               (L).b = bp; bp += (OUT); } while (0)
    for (int b = 0; b < NUM_BLOCKS; b++) {
        CARVE(W.blocks[b].q_mlp, E, E);
        CARVE(W.blocks[b].k_mlp, E, E);
        CARVE(W.blocks[b].v_mlp, E, E);
        CARVE(W.blocks[b].first_block_MLP, E, MLP_HIDDEN);
        CARVE(W.blocks[b].second_block_MLP, MLP_HIDDEN, E);
    }
    CARVE(W.logits_mlp, E, VOCAB_SIZE);
#undef CARVE

#ifdef LIBC_RAND
    srand(seed);
    for (size_t i = 0; i < total; i++) W.arena[i] = ((float)rand() / RAND_MAX) * 0.02f - 0.01f;
#else
    rng_seed(seed);
    // Each thread generates (and first-touches) its own contiguous slice.
#pragma omp parallel
    {
        int t = omp_get_thread_num(), T = omp_get_num_threads();
        size_t lo = total * t / T, hi = total * (t + 1) / T;
        rng_fill(W.arena + lo, lo, hi - lo);
    }
#endif

    printf("GPT-2 Weights initialization complete.\n");
    return W;
}

void free_weights(GPT2Weights *W) {
    free(W->arena);
    free(W->bias_arena);
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

static inline float hsum(__m512 v) { return _mm512_reduce_add_ps(v); }

#ifdef SCALAR
// Same dataflow as below (one pass over each weight row for all tokens) but
// plain C loops. Without -ffast-math GCC cannot reorder the float reduction,
// so this stays scalar.
static void linear_batched(const float *X, int S, const LinearLayer *L, float *Y) {
    const int K = L->in, N = L->out;
#pragma omp for schedule(static) nowait
    for (int n = 0; n < N; n++) {
        const float *w = L->w + (size_t)n * K;
        for (int s = 0; s < S; s++) {
            const float *x = X + (size_t)s * K;
            float acc = 0.f;
            for (int k = 0; k < K; k++) acc += w[k] * x[k];
            Y[(size_t)s * N + n] = L->b[n] + acc;
        }
    }
}
#else

// Y[s][n] = b[n] + sum_k X[s][k] * W[n][k]   for s < S, n < out.
// Each weight row is read once and reused for every token in the sequence.
// Must be called from inside an OpenMP parallel region.
static void linear_batched(const float *X, int S, const LinearLayer *L, float *Y) {
    const int K = L->in, N = L->out;
    // K is 768 or 3072 here: always a multiple of 16.
#pragma omp for schedule(static) nowait
    for (int n = 0; n < N - 1; n += 2) {
        const float *w0 = L->w + (size_t)n * K, *w1 = w0 + K;
        int s = 0;
        for (; s + 4 <= S; s += 4) {
            const float *x0 = X + (size_t)s * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
            __m512 a00 = _mm512_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
            __m512 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
            for (int k = 0; k < K; k += 16) {
                __m512 wa = _mm512_loadu_ps(w0 + k), wb = _mm512_loadu_ps(w1 + k);
                __m512 v0 = _mm512_loadu_ps(x0 + k), v1 = _mm512_loadu_ps(x1 + k);
                __m512 v2 = _mm512_loadu_ps(x2 + k), v3 = _mm512_loadu_ps(x3 + k);
                a00 = _mm512_fmadd_ps(wa, v0, a00); a10 = _mm512_fmadd_ps(wb, v0, a10);
                a01 = _mm512_fmadd_ps(wa, v1, a01); a11 = _mm512_fmadd_ps(wb, v1, a11);
                a02 = _mm512_fmadd_ps(wa, v2, a02); a12 = _mm512_fmadd_ps(wb, v2, a12);
                a03 = _mm512_fmadd_ps(wa, v3, a03); a13 = _mm512_fmadd_ps(wb, v3, a13);
            }
            Y[(size_t)(s + 0) * N + n] = L->b[n] + hsum(a00); Y[(size_t)(s + 0) * N + n + 1] = L->b[n + 1] + hsum(a10);
            Y[(size_t)(s + 1) * N + n] = L->b[n] + hsum(a01); Y[(size_t)(s + 1) * N + n + 1] = L->b[n + 1] + hsum(a11);
            Y[(size_t)(s + 2) * N + n] = L->b[n] + hsum(a02); Y[(size_t)(s + 2) * N + n + 1] = L->b[n + 1] + hsum(a12);
            Y[(size_t)(s + 3) * N + n] = L->b[n] + hsum(a03); Y[(size_t)(s + 3) * N + n + 1] = L->b[n + 1] + hsum(a13);
        }
        for (; s < S; s++) {
            const float *x0 = X + (size_t)s * K;
            __m512 a0 = _mm512_setzero_ps(), a1 = a0, c0 = a0, c1 = a0;
            int k = 0;
            for (; k + 32 <= K; k += 32) {
                __m512 v = _mm512_loadu_ps(x0 + k), u = _mm512_loadu_ps(x0 + k + 16);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + k), v, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + k), v, a1);
                c0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + k + 16), u, c0);
                c1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + k + 16), u, c1);
            }
            for (; k < K; k += 16) {
                __m512 v = _mm512_loadu_ps(x0 + k);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + k), v, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + k), v, a1);
            }
            Y[(size_t)s * N + n] = L->b[n] + hsum(_mm512_add_ps(a0, c0));
            Y[(size_t)s * N + n + 1] = L->b[n + 1] + hsum(_mm512_add_ps(a1, c1));
        }
    }
    if (N & 1) {  // odd row count (the 50257-row logits layer)
#pragma omp single nowait
        {
            const int n = N - 1;
            const float *w0 = L->w + (size_t)n * K;
            for (int s = 0; s < S; s++) {
                __m512 a = _mm512_setzero_ps();
                for (int k = 0; k < K; k += 16)
                    a = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + k), _mm512_loadu_ps(X + (size_t)s * K + k), a);
                Y[(size_t)s * N + n] = L->b[n] + hsum(a);
            }
        }
    }
}

#endif  // SCALAR

// Entry point for all linear layers. With NO_BATCH each token is pushed
// through separately, so every weight row is streamed S times like the
// baseline's per-token linear() calls.
static void linear_layer(const float *X, int S, const LinearLayer *L, float *Y) {
#ifdef NO_BATCH
    for (int s = 0; s < S; s++) {
        linear_batched(X + (size_t)s * L->in, 1, L, Y + (size_t)s * L->out);
#pragma omp barrier
    }
#else
    linear_batched(X, S, L, Y);
#endif
}

// Layer norm without gain/bias, as in the baseline.
static void norm(const float *x, float *out, int S, int E) {
    for (int i = 0; i < S; i++) {
        const float *xi = x + (size_t)i * E;
        float *oi = out + (size_t)i * E;
        float mean = 0.f;
        for (int j = 0; j < E; j++) mean += xi[j];
        mean /= E;
        float var = 0.f;
        for (int j = 0; j < E; j++) { float d = xi[j] - mean; var += d * d; }
        var /= E;
        const float inv = 1.0f / sqrtf(var + EPSILON);
        for (int j = 0; j < E; j++) oi[j] = (xi[j] - mean) * inv;
    }
}

static void gelu_inplace(float *x, size_t n) {
    const float c = sqrtf(2.0f / (float)M_PI);
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(c * (v + 0.044715f * v * v * v)));
    }
}

// Multi-head scaled dot-product attention (no causal mask, as in the baseline).
// Q, K, V, out are [S][E]; head h uses columns h*HEAD_DIM .. +HEAD_DIM, so no
// reshaping copies are needed.
static void attention(const float *Q, const float *K, const float *V, float *out,
                      float *scores, int S) {
    const int E = EMBEDDING_SIZE;
    const float inv_sqrt = 1.0f / sqrtf((float)HEAD_DIM);
    for (int h = 0; h < NUM_HEADS; h++) {
        const int off = h * HEAD_DIM;
        for (int i = 0; i < S; i++) {
            const float *qi = Q + (size_t)i * E + off;
            float *sc = scores + (size_t)i * S;
            float mx = -INFINITY;
            for (int j = 0; j < S; j++) {
                const float *kj = K + (size_t)j * E + off;
                float d = 0.f;
                for (int k = 0; k < HEAD_DIM; k++) d += qi[k] * kj[k];
                sc[j] = d * inv_sqrt;
                if (sc[j] > mx) mx = sc[j];
            }
            float sum = 0.f;
            for (int j = 0; j < S; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
            const float inv = 1.0f / sum;
            float *oi = out + (size_t)i * E + off;
            for (int k = 0; k < HEAD_DIM; k++) oi[k] = 0.f;
            for (int j = 0; j < S; j++) {
                const float a = sc[j] * inv;
                const float *vj = V + (size_t)j * E + off;
                for (int k = 0; k < HEAD_DIM; k++) oi[k] += a * vj[k];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

// x is updated in place: x = x + attn(norm(x)); x = x + mlp(norm(x))
static void block(float *x, int S, const BlockWeights *Wb, Workspace *ws) {
    const int E = EMBEDDING_SIZE;
    const size_t SE = (size_t)S * E;

    norm(x, ws->ln, S, E);
#pragma omp parallel
    {
        linear_layer(ws->ln, S, &Wb->q_mlp, ws->q);
        linear_layer(ws->ln, S, &Wb->k_mlp, ws->k);
        linear_layer(ws->ln, S, &Wb->v_mlp, ws->v);
    }

    attention(ws->q, ws->k, ws->v, ws->attn, ws->scores, S);
    for (size_t i = 0; i < SE; i++) ws->x_added[i] = x[i] + ws->attn[i];

    norm(ws->x_added, ws->ln, S, E);
#pragma omp parallel
    {
        linear_layer(ws->ln, S, &Wb->first_block_MLP, ws->hidden);
#pragma omp barrier
#pragma omp for schedule(static)
        for (int s = 0; s < S; s++) gelu_inplace(ws->hidden + (size_t)s * MLP_HIDDEN, MLP_HIDDEN);
        linear_layer(ws->hidden, S, &Wb->second_block_MLP, ws->m);
    }
    for (size_t i = 0; i < SE; i++) x[i] = ws->x_added[i] + ws->m[i];
}

float *model(const int *tokens, int S, const GPT2Weights *W) {
    const int E = EMBEDDING_SIZE;
    const size_t SE = (size_t)S * E;
    Workspace ws;
    float *pool = aligned_alloc(64, sizeof(float) * (7 * SE + (size_t)S * MLP_HIDDEN + (size_t)S * S + 64));
    float *p = pool;
    ws.ln = p; p += SE; ws.q = p; p += SE; ws.k = p; p += SE; ws.v = p; p += SE;
    ws.attn = p; p += SE; ws.x_added = p; p += SE; ws.m = p; p += SE;
    ws.hidden = p; p += (size_t)S * MLP_HIDDEN; ws.scores = p;

    float *h = aligned_alloc(64, sizeof(float) * SE);
    const int past_length = 0;
    for (int i = 0; i < S; i++)
        for (int j = 0; j < E; j++)
            h[(size_t)i * E + j] = W->wte[(size_t)tokens[i] * E + j] + W->wpe[(size_t)(past_length + i) * E + j];

    for (int b = 0; b < NUM_BLOCKS; b++) block(h, S, &W->blocks[b], &ws);

    // Logits for the last token only.
    float *logits = malloc(sizeof(float) * VOCAB_SIZE);
#pragma omp parallel
    linear_layer(h + (size_t)(S - 1) * E, 1, &W->logits_mlp, logits);

    free(h);
    free(pool);
    return logits;
}

// ---------------------------------------------------------------------------
// Test driver
// ---------------------------------------------------------------------------

#ifdef VERIFY_INIT
// Check that the parallel generator matches glibc rand() bit for bit.
static void verify_init(const GPT2Weights *W, size_t total) {
    srand(42);
    size_t bad = 0;
    for (size_t i = 0; i < total; i++) {
        float ref = ((float)rand() / RAND_MAX) * 0.02f - 0.01f;
        if (memcmp(&ref, &W->arena[i], sizeof(float)) != 0 && bad++ < 5)
            fprintf(stderr, "mismatch at %zu: %.9g vs %.9g\n", i, ref, W->arena[i]);
    }
    printf("VERIFY_INIT: %zu / %zu weights differ from rand()\n", bad, total);
}
#endif

int main(int argc, char **argv) {
    int seqLength = 5;
    int tokens[] = {10, 20, 30, 40, 50};

    double t0 = now_sec();
    GPT2Weights weights = initialize_weights(42);
    double t1 = now_sec();
    float *logits = model(tokens, seqLength, &weights);
    double t2 = now_sec();

    int max_index = 0;
    float max_value = logits[0];
    for (int i = 1; i < VOCAB_SIZE; i++)
        if (logits[i] > max_value) { max_value = logits[i]; max_index = i; }
    printf("Predicted next token ID: %d\n", max_index);

    if (argc > 1) {  // dump logits for comparison against the baseline
        FILE *f = fopen(argv[1], "wb");
        fwrite(logits, sizeof(float), VOCAB_SIZE, f);
        fclose(f);
    }

#ifdef VERIFY_INIT
    {
        const size_t E = EMBEDDING_SIZE;
        verify_init(&weights, VOCAB_SIZE * E + MAX_POSITION_EMBEDDINGS * E +
                    NUM_BLOCKS * (3 * E * E + 2 * E * MLP_HIDDEN) + VOCAB_SIZE * E);
    }
#endif

    free(logits);
    free_weights(&weights);
    double t3 = now_sec();
    printf("TIMING init=%.4f forward=%.4f free=%.4f total=%.4f threads=%d\n",
           t1 - t0, t2 - t1, t3 - t2, t3 - t0, omp_get_max_threads());
    return 0;
}
