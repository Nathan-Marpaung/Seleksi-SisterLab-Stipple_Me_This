// AVX2-vectorized nearest-point pixel assignment (bonus: SIMD vs non-SIMD CPU).
//
// Same brute-force O(W*H*N) assignment as the scalar serial/CPU-parallel
// kernels, but processes 4 pixels at a time using 256-bit AVX2 double-
// precision lanes: for a block of 4 consecutive x pixels on a row, every
// point i is compared against all 4 pixels' running best distance in one
// vector instruction instead of four scalar ones.
//
// Single-threaded on purpose, so the SIMD-vs-non-SIMD benchmark isolates
// the effect of vectorization from the effect of multi-core parallelism
// (that comparison is what assign_cpu.py / prange already covers).
#include <immintrin.h>
#include <cstdint>

extern "C" {

__declspec(dllexport)
void assign_simd(const double* px, const double* py, int32_t n, int32_t h, int32_t w, int32_t* labels) {
    for (int32_t y = 0; y < h; y++) {
        int32_t x = 0;
        for (; x + 4 <= w; x += 4) {
            __m256d xvec = _mm256_set_pd((double)(x + 3), (double)(x + 2), (double)(x + 1), (double)(x + 0));
            __m256d yvec = _mm256_set1_pd((double)y);
            __m256d bestD = _mm256_set1_pd(1e300);
            double bestI[4] = {0.0, 0.0, 0.0, 0.0};

            for (int32_t i = 0; i < n; i++) {
                __m256d pxi = _mm256_set1_pd(px[i]);
                __m256d pyi = _mm256_set1_pd(py[i]);
                __m256d dx = _mm256_sub_pd(pxi, xvec);
                __m256d dy = _mm256_sub_pd(pyi, yvec);
                __m256d d = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
                __m256d mask = _mm256_cmp_pd(d, bestD, _CMP_LT_OQ);
                bestD = _mm256_blendv_pd(bestD, d, mask);

                int m = _mm256_movemask_pd(mask);
                if (m & 1) bestI[0] = (double)i;
                if (m & 2) bestI[1] = (double)i;
                if (m & 4) bestI[2] = (double)i;
                if (m & 8) bestI[3] = (double)i;
            }

            labels[(size_t)y * w + x + 0] = (int32_t)bestI[0];
            labels[(size_t)y * w + x + 1] = (int32_t)bestI[1];
            labels[(size_t)y * w + x + 2] = (int32_t)bestI[2];
            labels[(size_t)y * w + x + 3] = (int32_t)bestI[3];
        }

        // Scalar tail for row widths not divisible by 4.
        for (; x < w; x++) {
            int32_t best_i = 0;
            double bdx = px[0] - x, bdy = py[0] - y;
            double best_d = bdx * bdx + bdy * bdy;
            for (int32_t i = 1; i < n; i++) {
                double dx = px[i] - x, dy = py[i] - y;
                double d = dx * dx + dy * dy;
                if (d < best_d) { best_d = d; best_i = i; }
            }
            labels[(size_t)y * w + x] = best_i;
        }
    }
}

// Plain scalar reference, compiled in the same TU/flags, for a fair
// apples-to-apples SIMD vs non-SIMD-but-still-native-C++ comparison
// (separate from the Numba serial baseline used elsewhere).
__declspec(dllexport)
void assign_scalar(const double* px, const double* py, int32_t n, int32_t h, int32_t w, int32_t* labels) {
    for (int32_t y = 0; y < h; y++) {
        for (int32_t x = 0; x < w; x++) {
            int32_t best_i = 0;
            double bdx = px[0] - x, bdy = py[0] - y;
            double best_d = bdx * bdx + bdy * bdy;
            for (int32_t i = 1; i < n; i++) {
                double dx = px[i] - x, dy = py[i] - y;
                double d = dx * dx + dy * dy;
                if (d < best_d) { best_d = d; best_i = i; }
            }
            labels[(size_t)y * w + x] = best_i;
        }
    }
}

} // extern "C"
