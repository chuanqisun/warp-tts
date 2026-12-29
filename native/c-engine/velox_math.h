/* SPDX-License-Identifier: Apache-2.0
 * Velox TTS - Deterministic SIMD128 math & Radix-4 FFT kernels for WebAssembly.
 * Bit-for-bit compatible with Kanti Tiny's deterministic IEEE-754 float math.
 */
#ifndef VELOX_MATH_H
#define VELOX_MATH_H

#include <stdint.h>
#include <string.h>
#include <wasm_simd128.h>

#define NFFT 1024
#define NB   513
#define HOP  192
#define WIN  768
#define GELU_N 768

static inline float f_abs(float x) { return x < 0.0f ? -x : x; }

static inline float f_rsqrt(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    v.u = 0x5F3759DFu - (v.u >> 1);
    float y = v.f, h = 0.5f * x;
    for (int i = 0; i < 3; i++) y = y * (1.5f - h * y * y);
    return y;
}

static inline float f_recip(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    v.u = 0x7EF311C7u - v.u;
    float y = v.f;
    for (int i = 0; i < 3; i++) y = y * (2.0f - x * y);
    return y;
}

static inline int f_round(float x) {
    union { float f; int32_t i; } v;
    v.f = x + 12582912.0f;
    return v.i - 0x4B400000;
}

static inline float f_exp(float x) {
    const float kf = x * 1.44269504f;
    const int k = f_round(kf);
    const float r = (kf - (float)k) * 0.693147182f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.166666672f + r * (0.0416666679f + r * 0.00833333377f))));
    union { float f; uint32_t u; } v;
    v.u = (uint32_t)(k + 127) << 23;
    return p * v.f;
}

static inline float f_log(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    int e = (int)((v.u >> 23) & 0xFF) - 127;
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u;
    float m = v.f;
    if (m > 1.41421356f) { m *= 0.5f; e++; }
    float t = (m - 1.0f) * f_recip(m + 1.0f), t2 = t * t;
    return 2.0f * t * (1.0f + t2 * (0.333333343f + t2 * (0.2f + t2 * (0.142857149f + t2 * 0.111111112f)))) + (float)e * 0.693147182f;
}

/* Sine, window, GELU and FFT tables (16-byte aligned for WASM SIMD128) */
static float g_sin[1024 + 257] __attribute__((aligned(16)));
static float g_win[WIN]        __attribute__((aligned(16)));
static float g_hop[HOP]        __attribute__((aligned(16)));
static float g_gelu[GELU_N + 2]       __attribute__((aligned(16)));
static float g_gelu_d[GELU_N + 2]     __attribute__((aligned(16)));
static float g_gelu_pair[2 * (GELU_N + 2)] __attribute__((aligned(16)));
static uint16_t g_rv[NFFT]     __attribute__((aligned(16)));
static float g_tw[1024 * 6]    __attribute__((aligned(16)));

static inline float s32(uint32_t p) {
    const float *t = g_sin + (p >> 22);
    const float a = t[0];
    return a + (t[1] - a) * ((float)(p & 0x3FFFFFu) * 2.38418579e-7f);
}

static inline void f_sincos(float x, float *s, float *c) {
    const int32_t p = f_round(x * 10430.3784f);
    *s = s32((uint32_t)p << 16);
    *c = s32(((uint32_t)p << 16) + 0x40000000u);
}

static inline float f_gelu(float u) {
    if (u >= 6.0f) return u;
    if (u <= -6.0f) return 0.0f;
    const float t = (u + 6.0f) * 64.0f;
    const int i = (int)t;
    const float a = g_gelu[i];
    return a + (t - (float)i) * g_gelu_d[i];
}

static void init_math_tables(void) {
    for (int i = 0; i <= 256; i++) {
        const float x = (float)i * 0.00613592315f, y = x * x;
        const float s = x * (1.0f + y * (-0.166666672f + y * (0.00833333377f + y * (-0.000198412701f + y * 2.75573188e-6f))));
        g_sin[i] = g_sin[1024 + i] = s;
        g_sin[512 - i] = s;
        g_sin[512 + i] = -s;
        if (i) g_sin[1024 - i] = -s;
    }
    g_sin[1024] = 0.0f;
    for (int i = 0; i < WIN; i++) {
        g_win[i] = 0.5f - 0.5f * s32((uint32_t)((uint64_t)i * 4294967296ull / WIN) + 0x40000000u);
    }
    for (int i = 0; i < HOP; i++) g_hop[i] = (float)i * (1.0f / HOP);
    for (int i = 0; i <= GELU_N; i++) {
        const float u = -6.0f + (float)i * 0.015625f;
        const float z = 0.797884561f * (u + 0.044715f * u * u * u);
        float e = z > 9.0f ? 1.0f : 0.0f;
        if (z <= 9.0f && z > -30.0f) {
            const float q = f_exp(2.0f * z);
            e = q * f_recip(q + 1.0f);
        }
        g_gelu[i] = u * e;
    }
    for (int i = 0; i < GELU_N; i++) g_gelu_d[i] = g_gelu[i + 1] - g_gelu[i];
    g_gelu_d[GELU_N] = 0.0f;
    g_gelu_d[GELU_N + 1] = 0.0f;
    for (int i = 0; i < GELU_N + 2; i++) {
        g_gelu_pair[2 * i]     = g_gelu[i];
        g_gelu_pair[2 * i + 1] = g_gelu_d[i];
    }

    for (int i = 0; i < NFFT; i++) {
        int j = 0, v = i;
        for (int d = 0; d < 5; d++) { j = (j << 2) | (v & 3); v >>= 2; }
        g_rv[i] = (uint16_t)j;
    }
    float *tp = g_tw;
    for (int len = 16; len <= NFFT; len <<= 2) {
        const int q = len >> 2, st = NFFT / len;
        for (int k = 0; k < q; k += 4) {
            for (int l = 0; l < 4; l++) tp[l]      =  g_sin[(k + l) * st + 256];
            for (int l = 0; l < 4; l++) tp[4 + l]  = -g_sin[(k + l) * st];
            for (int l = 0; l < 4; l++) tp[8 + l]  =  g_sin[2 * (k + l) * st + 256];
            for (int l = 0; l < 4; l++) tp[12 + l] = -g_sin[2 * (k + l) * st];
            for (int l = 0; l < 4; l++) tp[16 + l] =  g_sin[3 * (k + l) * st + 256];
            for (int l = 0; l < 4; l++) tp[20 + l] = -g_sin[3 * (k + l) * st];
            tp += 24;
        }
    }
}

/* ---- WASM SIMD128 vector primitives ---- */

static inline int32_t hsum_i32x4(v128_t v) {
    v128_t t = wasm_i32x4_add(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));
    t = wasm_i32x4_add(t, wasm_i32x4_shuffle(t, t, 1, 0, 3, 2));
    return wasm_i32x4_extract_lane(t, 0);
}

/* 4x4 transpose + horizontal sum: returns i32x4 of [sum(a0), sum(a1), sum(a2), sum(a3)] */
static inline v128_t hsum4_i32x4(v128_t a0, v128_t a1, v128_t a2, v128_t a3) {
    v128_t t0 = wasm_i32x4_shuffle(a0, a1, 0, 4, 1, 5);
    v128_t t1 = wasm_i32x4_shuffle(a0, a1, 2, 6, 3, 7);
    v128_t t2 = wasm_i32x4_shuffle(a2, a3, 0, 4, 1, 5);
    v128_t t3 = wasm_i32x4_shuffle(a2, a3, 2, 6, 3, 7);
    v128_t s01 = wasm_i32x4_add(t0, t1);
    v128_t s23 = wasm_i32x4_add(t2, t3);
    v128_t lo = wasm_i32x4_shuffle(s01, s23, 0, 1, 4, 5);
    v128_t hi = wasm_i32x4_shuffle(s01, s23, 2, 3, 6, 7);
    return wasm_i32x4_add(lo, hi);
}

/* 100% bit-exact 4-wide vector version of f_exp */
static inline v128_t f_exp4(v128_t x) {
    const v128_t log2e = wasm_f32x4_splat(1.44269504f);
    const v128_t magic = wasm_f32x4_splat(12582912.0f);
    const v128_t ln2   = wasm_f32x4_splat(0.693147182f);
    const v128_t moff  = wasm_i32x4_splat(0x4B400000);
    v128_t kf = wasm_f32x4_mul(x, log2e);
    v128_t ki = wasm_i32x4_sub(wasm_f32x4_add(kf, magic), moff);
    v128_t r  = wasm_f32x4_mul(wasm_f32x4_sub(kf, wasm_f32x4_convert_i32x4(ki)), ln2);
    v128_t p  = wasm_f32x4_add(wasm_f32x4_splat(0.0416666679f), wasm_f32x4_mul(r, wasm_f32x4_splat(0.00833333377f)));
    p = wasm_f32x4_add(wasm_f32x4_splat(0.166666672f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(0.5f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(1.0f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(1.0f), wasm_f32x4_mul(r, p));
    v128_t pow2 = wasm_i32x4_shl(wasm_i32x4_add(ki, wasm_i32x4_splat(127)), 23);
    return wasm_f32x4_mul(p, pow2);
}

/* 100% bit-exact branchless 4-wide GELU using pmin/pmax and interleaved {val, diff} 64-bit loads */
static inline v128_t f_gelu4_exact(v128_t u) {
    const v128_t v6  = wasm_f32x4_splat(6.0f);
    const v128_t vm6 = wasm_f32x4_splat(-6.0f);
    const v128_t v64 = wasm_f32x4_splat(64.0f);
    v128_t ge6 = wasm_f32x4_ge(u, v6);
    v128_t le6 = wasm_f32x4_le(u, vm6);
    v128_t uc  = wasm_f32x4_pmin(wasm_f32x4_pmax(u, vm6), v6);
    v128_t t   = wasm_f32x4_mul(wasm_f32x4_add(uc, v6), v64);
    v128_t idx = wasm_i32x4_trunc_sat_f32x4(t);
    v128_t frac = wasm_f32x4_sub(t, wasm_f32x4_convert_i32x4(idx));
    int i0 = wasm_i32x4_extract_lane(idx, 0);
    int i1 = wasm_i32x4_extract_lane(idx, 1);
    int i2 = wasm_i32x4_extract_lane(idx, 2);
    int i3 = wasm_i32x4_extract_lane(idx, 3);
    v128_t p01 = wasm_v128_load64_lane(g_gelu_pair + (i1 << 1), wasm_v128_load64_zero(g_gelu_pair + (i0 << 1)), 1);
    v128_t p23 = wasm_v128_load64_lane(g_gelu_pair + (i3 << 1), wasm_v128_load64_zero(g_gelu_pair + (i2 << 1)), 1);
    v128_t a = wasm_i32x4_shuffle(p01, p23, 0, 2, 4, 6);
    v128_t d = wasm_i32x4_shuffle(p01, p23, 1, 3, 5, 7);
    v128_t res = wasm_f32x4_add(a, wasm_f32x4_mul(frac, d));
    res = wasm_v128_andnot(res, le6);
    return wasm_v128_bitselect(u, res, ge6);
}

/* 100% bit-exact 4-wide s32 & sincos using 64-bit paired table loads */
static inline v128_t s32_4(v128_t p) {
    v128_t idx  = wasm_u32x4_shr(p, 22);
    v128_t frac = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_v128_and(p, wasm_i32x4_splat(0x3FFFFF))), wasm_f32x4_splat(2.38418579e-7f));
    int i0 = wasm_i32x4_extract_lane(idx, 0);
    int i1 = wasm_i32x4_extract_lane(idx, 1);
    int i2 = wasm_i32x4_extract_lane(idx, 2);
    int i3 = wasm_i32x4_extract_lane(idx, 3);
    v128_t p01 = wasm_v128_load64_lane(g_sin + i1, wasm_v128_load64_zero(g_sin + i0), 1);
    v128_t p23 = wasm_v128_load64_lane(g_sin + i3, wasm_v128_load64_zero(g_sin + i2), 1);
    v128_t a0 = wasm_i32x4_shuffle(p01, p23, 0, 2, 4, 6);
    v128_t a1 = wasm_i32x4_shuffle(p01, p23, 1, 3, 5, 7);
    return wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_f32x4_sub(a1, a0), frac));
}

static inline void f_sincos4_exact(v128_t x, v128_t *s, v128_t *c) {
    v128_t p = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(x, wasm_f32x4_splat(10430.3784f)), wasm_f32x4_splat(12582912.0f)), wasm_i32x4_splat(0x4B400000));
    v128_t sh = wasm_i32x4_shl(p, 16);
    *s = s32_4(sh);
    *c = s32_4(wasm_i32x4_add(sh, wasm_i32x4_splat(0x40000000)));
}

/* 100% bit-exact 4-wide f_recip */
static inline v128_t f_recip4(v128_t x) {
    const v128_t c0 = wasm_i32x4_splat(0x7EF311C7);
    const v128_t v2 = wasm_f32x4_splat(2.0f);
    v128_t y = wasm_i32x4_sub(c0, x);
    y = wasm_f32x4_mul(y, wasm_f32x4_sub(v2, wasm_f32x4_mul(x, y)));
    y = wasm_f32x4_mul(y, wasm_f32x4_sub(v2, wasm_f32x4_mul(x, y)));
    y = wasm_f32x4_mul(y, wasm_f32x4_sub(v2, wasm_f32x4_mul(x, y)));
    return y;
}

/* 4x4 float matrix transpose in 8 WASM shuffles */
static inline void transpose4x4_f32(v128_t r0, v128_t r1, v128_t r2, v128_t r3,
                                    v128_t *c0, v128_t *c1, v128_t *c2, v128_t *c3) {
    v128_t t0 = wasm_i32x4_shuffle(r0, r1, 0, 4, 1, 5);
    v128_t t1 = wasm_i32x4_shuffle(r0, r1, 2, 6, 3, 7);
    v128_t t2 = wasm_i32x4_shuffle(r2, r3, 0, 4, 1, 5);
    v128_t t3 = wasm_i32x4_shuffle(r2, r3, 2, 6, 3, 7);
    *c0 = wasm_i32x4_shuffle(t0, t2, 0, 1, 4, 5);
    *c1 = wasm_i32x4_shuffle(t0, t2, 2, 3, 6, 7);
    *c2 = wasm_i32x4_shuffle(t1, t3, 0, 1, 4, 5);
    *c3 = wasm_i32x4_shuffle(t1, t3, 2, 3, 6, 7);
}

/* Horizontal f32x4 Radix-4 1024-pt FFT (100% bit-exact) */
static void fftn_simd(float *re, float *im) {
    for (int i = 0; i < NFFT; i++) {
        const int j = g_rv[i];
        if (j > i) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (float *pr = re, *pi = im; pr < re + NFFT; pr += 4, pi += 4) {
        const float a0r = pr[0], a0i = pi[0], b1r = pr[1], b1i = pi[1], b2r = pr[2], b2i = pi[2], b3r = pr[3], b3i = pi[3];
        const float t0r = a0r + b2r, t0i = a0i + b2i, t1r = a0r - b2r, t1i = a0i - b2i;
        const float t2r = b1r + b3r, t2i = b1i + b3i, t3r = b1r - b3r, t3i = b1i - b3i;
        pr[0] = t0r + t2r; pi[0] = t0i + t2i; pr[2] = t0r - t2r; pi[2] = t0i - t2i;
        pr[1] = t1r + t3i; pi[1] = t1i - t3r; pr[3] = t1r - t3i; pi[3] = t1i + t3r;
    }
    const float *tp_stage = g_tw;
    for (int len = 16; len <= NFFT; len <<= 2) {
        const int q = len >> 2;
        for (int base = 0; base < NFFT; base += len) {
            const float *tp = tp_stage;
            float *br = re + base, *bi = im + base;
            for (int k = 0; k < q; k += 4, tp += 24) {
                v128_t w1r = wasm_v128_load(tp),      w1i = wasm_v128_load(tp + 4);
                v128_t w2r = wasm_v128_load(tp + 8),  w2i = wasm_v128_load(tp + 12);
                v128_t w3r = wasm_v128_load(tp + 16), w3i = wasm_v128_load(tp + 20);
                v128_t a0r = wasm_v128_load(br + k),         a0i = wasm_v128_load(bi + k);
                v128_t x1r = wasm_v128_load(br + k + q),     x1i = wasm_v128_load(bi + k + q);
                v128_t x2r = wasm_v128_load(br + k + 2 * q), x2i = wasm_v128_load(bi + k + 2 * q);
                v128_t x3r = wasm_v128_load(br + k + 3 * q), x3i = wasm_v128_load(bi + k + 3 * q);
                v128_t b1r = wasm_f32x4_sub(wasm_f32x4_mul(x1r, w1r), wasm_f32x4_mul(x1i, w1i));
                v128_t b1i = wasm_f32x4_add(wasm_f32x4_mul(x1r, w1i), wasm_f32x4_mul(x1i, w1r));
                v128_t b2r = wasm_f32x4_sub(wasm_f32x4_mul(x2r, w2r), wasm_f32x4_mul(x2i, w2i));
                v128_t b2i = wasm_f32x4_add(wasm_f32x4_mul(x2r, w2i), wasm_f32x4_mul(x2i, w2r));
                v128_t b3r = wasm_f32x4_sub(wasm_f32x4_mul(x3r, w3r), wasm_f32x4_mul(x3i, w3i));
                v128_t b3i = wasm_f32x4_add(wasm_f32x4_mul(x3r, w3i), wasm_f32x4_mul(x3i, w3r));
                v128_t t0r = wasm_f32x4_add(a0r, b2r), t0i = wasm_f32x4_add(a0i, b2i);
                v128_t t1r = wasm_f32x4_sub(a0r, b2r), t1i = wasm_f32x4_sub(a0i, b2i);
                v128_t t2r = wasm_f32x4_add(b1r, b3r), t2i = wasm_f32x4_add(b1i, b3i);
                v128_t t3r = wasm_f32x4_sub(b1r, b3r), t3i = wasm_f32x4_sub(b1i, b3i);
                wasm_v128_store(br + k,         wasm_f32x4_add(t0r, t2r));
                wasm_v128_store(bi + k,         wasm_f32x4_add(t0i, t2i));
                wasm_v128_store(br + k + 2 * q, wasm_f32x4_sub(t0r, t2r));
                wasm_v128_store(bi + k + 2 * q, wasm_f32x4_sub(t0i, t2i));
                wasm_v128_store(br + k + q,     wasm_f32x4_add(t1r, t3i));
                wasm_v128_store(bi + k + q,     wasm_f32x4_sub(t1i, t3r));
                wasm_v128_store(br + k + 3 * q, wasm_f32x4_sub(t1r, t3i));
                wasm_v128_store(bi + k + 3 * q, wasm_f32x4_add(t1i, t3r));
            }
        }
        tp_stage += (q / 4) * 24;
    }
}

/* 4-wide SOA-batched Radix-4 1024-pt FFT: executes 4 independent FFTs in parallel across f32x4 lanes! */
static void fft4_simd(v128_t *re, v128_t *im) {
    for (int i = 0; i < NFFT; i++) {
        const int j = g_rv[i];
        if (j > i) {
            v128_t t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int i = 0; i < NFFT; i += 4) {
        v128_t a0r = re[i],     a0i = im[i];
        v128_t b1r = re[i + 1], b1i = im[i + 1];
        v128_t b2r = re[i + 2], b2i = im[i + 2];
        v128_t b3r = re[i + 3], b3i = im[i + 3];
        v128_t t0r = wasm_f32x4_add(a0r, b2r), t0i = wasm_f32x4_add(a0i, b2i);
        v128_t t1r = wasm_f32x4_sub(a0r, b2r), t1i = wasm_f32x4_sub(a0i, b2i);
        v128_t t2r = wasm_f32x4_add(b1r, b3r), t2i = wasm_f32x4_add(b1i, b3i);
        v128_t t3r = wasm_f32x4_sub(b1r, b3r), t3i = wasm_f32x4_sub(b1i, b3i);
        re[i]     = wasm_f32x4_add(t0r, t2r); im[i]     = wasm_f32x4_add(t0i, t2i);
        re[i + 2] = wasm_f32x4_sub(t0r, t2r); im[i + 2] = wasm_f32x4_sub(t0i, t2i);
        re[i + 1] = wasm_f32x4_add(t1r, t3i); im[i + 1] = wasm_f32x4_sub(t1i, t3r);
        re[i + 3] = wasm_f32x4_sub(t1r, t3i); im[i + 3] = wasm_f32x4_add(t1i, t3r);
    }
    for (int len = 16; len <= NFFT; len <<= 2) {
        const int q = len >> 2, st = NFFT / len;
        for (int k = 0; k < q; k++) {
            v128_t w1r = wasm_f32x4_splat(g_sin[k * st + 256]),     w1i = wasm_f32x4_splat(-g_sin[k * st]);
            v128_t w2r = wasm_f32x4_splat(g_sin[2 * k * st + 256]), w2i = wasm_f32x4_splat(-g_sin[2 * k * st]);
            v128_t w3r = wasm_f32x4_splat(g_sin[3 * k * st + 256]), w3i = wasm_f32x4_splat(-g_sin[3 * k * st]);
            for (int base = k; base < NFFT; base += len) {
                v128_t a0r = re[base],         a0i = im[base];
                v128_t x1r = re[base + q],     x1i = im[base + q];
                v128_t x2r = re[base + 2 * q], x2i = im[base + 2 * q];
                v128_t x3r = re[base + 3 * q], x3i = im[base + 3 * q];
                v128_t b1r = wasm_f32x4_sub(wasm_f32x4_mul(x1r, w1r), wasm_f32x4_mul(x1i, w1i));
                v128_t b1i = wasm_f32x4_add(wasm_f32x4_mul(x1r, w1i), wasm_f32x4_mul(x1i, w1r));
                v128_t b2r = wasm_f32x4_sub(wasm_f32x4_mul(x2r, w2r), wasm_f32x4_mul(x2i, w2i));
                v128_t b2i = wasm_f32x4_add(wasm_f32x4_mul(x2r, w2i), wasm_f32x4_mul(x2i, w2r));
                v128_t b3r = wasm_f32x4_sub(wasm_f32x4_mul(x3r, w3r), wasm_f32x4_mul(x3i, w3i));
                v128_t b3i = wasm_f32x4_add(wasm_f32x4_mul(x3r, w3i), wasm_f32x4_mul(x3i, w3r));
                v128_t t0r = wasm_f32x4_add(a0r, b2r), t0i = wasm_f32x4_add(a0i, b2i);
                v128_t t1r = wasm_f32x4_sub(a0r, b2r), t1i = wasm_f32x4_sub(a0i, b2i);
                v128_t t2r = wasm_f32x4_add(b1r, b3r), t2i = wasm_f32x4_add(b1i, b3i);
                v128_t t3r = wasm_f32x4_sub(b1r, b3r), t3i = wasm_f32x4_sub(b1i, b3i);
                re[base]         = wasm_f32x4_add(t0r, t2r); im[base]         = wasm_f32x4_add(t0i, t2i);
                re[base + 2 * q] = wasm_f32x4_sub(t0r, t2r); im[base + 2 * q] = wasm_f32x4_sub(t0i, t2i);
                re[base + q]     = wasm_f32x4_add(t1r, t3i); im[base + q]     = wasm_f32x4_sub(t1i, t3r);
                re[base + 3 * q] = wasm_f32x4_sub(t1r, t3i); im[base + 3 * q] = wasm_f32x4_add(t1i, t3r);
            }
        }
    }
}

#endif /* VELOX_MATH_H */
