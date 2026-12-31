/* SPDX-License-Identifier: Apache-2.0
 * WASM SIMD TTS - High-performance WebAssembly SIMD128 / Relaxed SIMD engine (Modern C23).
 *
 * Reuses the Apache-2.0 model weights and CMUdict-derived G2P lexicon from
 * kantiai/kanti-tts (Copyright 2026 Kanti AI).
 *
 * Key optimizations over the microcontroller reference:
 *   1. One-time unpack into 4-row panel-packed L2-resident weight panels
 *      ([out/4][in/KBLK][4][KBLK]) + precomputed float scales/biases.
 *   2. Zero-spill 4x2 GEMM microkernels (11 live v128 regs, 2x k-unrolled):
 *      - Standard SIMD128: int16 panels + i32x4.dot_i16x8_s
 *      - Relaxed SIMD:     biased u7 panels [0..15] + i32x4.relaxed_dot_i8x16_i7x16_add_s
 *      with 4x4 transposed hsum4 epilogue and contiguous v128 stores.
 *   3. Fused lin(up) -> branchless exact f_gelu4 -> per-frame absmax in registers.
 *   4. Transposed [k][D] depthwise 1D convolutions (unit-stride f32x4) + fused norm/affine/max.
 *   5. Tile-batched vocoder (J=8 for BN/BH/BP), unvoiced frame-pair skipping (26.8% pairs),
 *      4-wide SOA-batched 1024-pt SIMD FFT, and SIMD spectral mixing + OLA + emit.
 *   6. Pull-based tile streaming API (tts_begin / tts_step / tts_cancel) with zero
 *      WASM->JS callback overhead and sub-millisecond mid-utterance cancellation.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <wasm_simd128.h>

#include "g2p.h"
#include "tts_math.h"

#define KT_MAX_TOK 256
#define KT_F 8
#define KW (KT_F + 1)
#define P16(n) (((n) + 15) & ~15)
#define MX(a, b) ((a) > (b) ? (a) : (b))

typedef struct { uint32_t w; uint16_t s, b; float ss, bs; uint16_t in, out; uint8_t bits; } kt_lin;
typedef struct { uint16_t t; float dss, gs, bs, rs; uint8_t k, d, u; } kt_pass;
typedef struct { const kt_lin *up, *dn; const kt_pass *p; uint16_t g; float gs; uint8_t n, pad; } kt_stack;
#include "kt_weights.h"

#define KT_NC (KT_RH + KT_RN + KT_RP)
#define NF (KT_DA + 2 + KT_NW)
#define EMAX P16(MX(KT_EP, MX(KT_EA, KT_ED)))
#define DMAX P16(MX(KT_DP + 4, MX(NF, KT_DD)))
#define NB_PAD 516
#define NPH_PAD 172
#define SRC 4096.0f

/* ---- Optional hand-written WAT kernel imports (Approach 1) ---- */
#ifdef TTS_WAT_KERNELS
#define WAT_IMP(name) __attribute__((import_module("wat"), import_name(#name)))
WAT_IMP(gemm_4x2) extern void wat_gemm_4x2(
    const void *w_panel, const void *xq, const float *sx, const int32_t *sumx,
    const float *sc, const float *bi, float *Y,
    int out_pad, int J, int st, int ys, int w_bias);
WAT_IMP(gemm_up_gelu_max) extern void wat_gemm_up_gelu_max(
    const void *w_panel, const void *xq, const float *sx, const int32_t *sumx,
    const float *sc, const float *bi, float *Y, float *out_max,
    const float *gelu_pair,
    int out_pad, int J, int st, int ys, int w_bias);
WAT_IMP(quant) extern void wat_quant(
    const float *X, const float *known_max, void *xq, float *sx, int32_t *sumx,
    int J, int n, int xs, int st);
WAT_IMP(dwconv_norm_affine) extern void wat_dwconv_norm_affine(
    const float *x, const float *w_raw, const float *ts, const float *g, const float *bi,
    float *t_out, float *out_max, int J, int D, int k, int dD);
WAT_IMP(fftn) extern void wat_fftn(float *re, float *im, const uint16_t *rv, const float *tw);
WAT_IMP(fft4) extern void wat_fft4(v128_t *re, v128_t *im, const uint16_t *rv, const float *sin_tbl);
WAT_IMP(spectral_voiced) extern void wat_spectral_voiced(
    const float *aN, const float *aH, const float *ph,
    const float *s0, const float *s1, const float *s2, const float *s3,
    float *yr, float *yi, const float *sin_tbl, int nb);
WAT_IMP(spectral_unvoiced) extern void wat_spectral_unvoiced(
    const float *aN, const float *s2, const float *s3,
    float *yr, float *yi, int nb);
WAT_IMP(source_hop_voiced) extern int wat_source_hop_voiced(
    int16_t *r_sh, int16_t *r_sn, const float *hop_tbl, const float *sin_tbl,
    uint32_t *ph_rs, int s, int s1, int wi, int K,
    float rK, float f0, float df, float u0, float du);
#endif

/* ---- One-time range decoder (unpacks kt_z -> kt_ram -> panel-packed pools) ---- */
static uint8_t kt_ram[KT_RAM + 32] __attribute__((aligned(16)));
static float g_fr[NFFT] __attribute__((aligned(16)));
static float g_fi[NFFT] __attribute__((aligned(16)));
static v128_t g_f4r[NFFT] __attribute__((aligned(16)));
static v128_t g_f4i[NFFT] __attribute__((aligned(16)));

static struct { const uint8_t *p; uint32_t r, c; } Z;
static int zsym(int bits, uint16_t *t) {
    int n = 1;
    for (int i = 0; i < bits; i++) {
        uint16_t *q = t + 2 * n;
        const uint32_t x = (Z.r >> 16) * (((uint32_t)q[0] + q[1]) >> 1);
        if (Z.c < x) {
            Z.r = x; n *= 2;
            q[0] += (65535 - q[0]) >> 5;
            q[1] += (65535 - q[1]) >> 7;
        } else {
            Z.c -= x; Z.r -= x; n = 2 * n + 1;
            q[0] -= q[0] >> 5;
            q[1] -= q[1] >> 7;
        }
        while (Z.r < (1u << 24)) { Z.r <<= 8; Z.c = (Z.c << 8) | *Z.p++; }
    }
    return n - (1 << bits);
}

static void unpack_all(void) {
    uint16_t *t = (uint16_t *)(void *)g_fr;
    Z.p = kt_z; Z.r = 0xFFFFFFFFu; Z.c = 0;
    for (int i = 0; i < 4; i++) Z.c = (Z.c << 8) | *Z.p++;
    memset(kt_ram, 0, sizeof kt_ram);
    for (const kt_seg *s = kt_segs; s->bits; s++) {
        uint8_t *o = kt_ram + s->at;
        if (s->fresh) for (int i = 0; i < 1024; i++) t[i] = 32768;
        const int st = P16(s->in);
        for (int r = 0; r < s->out; r++) {
            for (int i = 0; i < st; i++) {
                if (s->bits > 4 && i >= s->in) break;
                const int v = i < s->in ? zsym(s->bits, t) : (1 << (s->bits - 1));
                if (s->bits == 3) {
                    const int k = r * st + i, a = k & 15, g = (k >> 4) & 7;
                    uint8_t *b = o + (k >> 7) * 48;
                    b[(g >> 2) * 16 + a] |= (uint8_t)((v & 3) << (2 * (g & 3)));
                    b[32 + a] |= (uint8_t)((v >> 2) << g);
                } else if (s->bits == 4) {
                    const int k = r * st + i;
                    o[(k >> 5) * 16 + (k & 15)] |= (uint8_t)(v << ((k >> 2) & 4));
                } else {
                    o[r * s->in + i] = (uint8_t)(v - (1 << (s->bits - 1)));
                }
            }
        }
    }
}

static void planes(const uint8_t *b, int8_t *o, int n) {
    for (; n--; b += 48)
        for (int g = 0; g < 8; g++)
            for (int a = 0; a < 16; a++)
                *o++ = (int8_t)(((b[(g >> 2) * 16 + a] >> (2 * (g & 3)) & 3) | ((b[32 + a] >> g & 1) << 2)) - 4);
}

static void nibbles(const uint8_t *b, int8_t *o, int n) {
    for (; n--; b += 16)
        for (int g = 0; g < 8; g += 4)
            for (int a = 0; a < 16; a++)
                *o++ = (int8_t)((b[a] >> g & 15) - 8);
}

static inline float scale_val(uint32_t at, int i) {
    return f_exp((float)(kt_ram[at + i] ^ 128) * -0.0288811325f);
}

/* ---- Panel-packed weight structures ---- */
typedef struct {
    int16_t *w16_panel; /* [out_pad/4][in_pad/8][4][8] for std SIMD128 (and 8-bit layers) */
    uint8_t *w7_panel;  /* [out_pad/4][in_pad/16][4][16] biased [0..15] for Relaxed SIMD */
    float *sc;          /* [out_pad] */
    float *bi;          /* [out_pad] */
    int in, in_pad, out, out_pad, w_bias;
} tts_lin;

typedef struct {
    float w_raw[7][DMAX] __attribute__((aligned(16))); /* transposed [k][D] */
    float ts[DMAX]       __attribute__((aligned(16)));
    float g[DMAX]        __attribute__((aligned(16)));
    float bi[DMAX]       __attribute__((aligned(16)));
    float re[DMAX]       __attribute__((aligned(16)));
    int k, d, u;
} tts_pass;

#ifdef TTS_RELAXED
static uint8_t g_w7_pool[560000]  __attribute__((aligned(16)));
static int16_t g_w16_pool[4096]   __attribute__((aligned(16))); /* only for tiny 8-bit dur & pit */
#else
static int16_t g_w16_pool[560000] __attribute__((aligned(16)));
#endif
static float g_sc_pool[8192] __attribute__((aligned(16)));
static int g_w16_used = 0, g_w7_used = 0, g_sc_used = 0;

static tts_lin vl_enc_up[2], vl_enc_dn[2], vl_a_up[1], vl_a_dn[1], vl_d_up[1], vl_d_dn[1];
static tts_lin vl_dur, vl_fin, vl_pit, vl_cin, vl_out, vl_BH, vl_BN, vl_BP;
static tts_pass vp_enc[6], vp_a[3], vp_d[6];
static float vg_enc[KT_DP] __attribute__((aligned(16)));
static float vg_a[KT_DA]   __attribute__((aligned(16)));
static float vg_d[KT_DD]   __attribute__((aligned(16)));
static float g_bscale[KT_NC] __attribute__((aligned(16)));
static float g_meanH[NB_PAD] __attribute__((aligned(16)));
static float g_meanN[NB_PAD] __attribute__((aligned(16)));
static float g_pha[NB_PAD]   __attribute__((aligned(16)));
static float g_phb[NB_PAD]   __attribute__((aligned(16)));
static float g_emb[53][KT_DP] __attribute__((aligned(16)));
static float g_cx[6][KT_DP]   __attribute__((aligned(16)));

static void init_lin(tts_lin *dst, const kt_lin *l) {
    const int st = P16(l->in);
    const int opad = (l->out + 3) & ~3;
    dst->in = l->in; dst->in_pad = st; dst->out = l->out; dst->out_pad = opad;
    dst->w_bias = (l->bits == 3) ? 4 : (l->bits == 4) ? 8 : 0;
    dst->sc = g_sc_pool + g_sc_used; g_sc_used += opad;
    dst->bi = g_sc_pool + g_sc_used; g_sc_used += opad;
    dst->w16_panel = NULL;
    dst->w7_panel  = NULL;

    /* Unpack into flat temporary rows first (reuse g_f4r as scratch? Use static temp buffer) */
    static int8_t flat_w[660 * EMAX] __attribute__((aligned(16)));
    int8_t tmp[8 * EMAX + 128];
    const int blk = l->bits == 3 ? 128 : 32;
    int g = 1; while ((g * st) & (blk - 1)) g *= 2;
    const uint8_t *w = kt_ram + l->w;
    const int8_t *row = tmp;
    for (int o = 0; o < l->out; o++, row += st) {
        if (l->bits == 8) row = (const int8_t *)w + o * st;
        else if (!(o & (g - 1))) {
            row = tmp;
            const int n = g * st / blk;
            if (l->bits == 3) planes(w, tmp, n); else nibbles(w, tmp, n);
            w += n * (l->bits == 3 ? 48 : 16);
        }
        memcpy(flat_w + o * st, row, (size_t)st);
        dst->sc[o] = l->s == 0xFFFF ? l->ss : scale_val(l->s, o) * l->ss;
        dst->bi[o] = l->bs != 0.0f ? (float)(int8_t)kt_ram[l->b + o] * l->bs : 0.0f;
    }
    for (int o = l->out; o < opad; o++) {
        memset(flat_w + o * st, 0, (size_t)st);
        dst->sc[o] = 0.0f; dst->bi[o] = 0.0f;
    }

#ifdef TTS_RELAXED
    if (dst->w_bias != 0) {
        /* Panel-pack [opad/4][st/16][4][16] biased uint8 [0..15] */
        dst->w7_panel = g_w7_pool + g_w7_used;
        g_w7_used += opad * st;
        uint8_t *p = dst->w7_panel;
        const int wb = dst->w_bias;
        for (int o = 0; o < opad; o += 4) {
            for (int k = 0; k < st; k += 16) {
                for (int r = 0; r < 4; r++) {
                    const int8_t *src = flat_w + (o + r) * st + k;
                    for (int i = 0; i < 16; i++) *p++ = (uint8_t)(src[i] + wb);
                }
            }
        }
    } else
#endif
    {
        /* Panel-pack [opad/4][st/8][4][8] int16 */
        dst->w16_panel = g_w16_pool + g_w16_used;
        g_w16_used += opad * st;
        int16_t *p = dst->w16_panel;
        for (int o = 0; o < opad; o += 4) {
            for (int k = 0; k < st; k += 8) {
                for (int r = 0; r < 4; r++) {
                    const int8_t *src = flat_w + (o + r) * st + k;
                    for (int i = 0; i < 8; i++) *p++ = (int16_t)src[i];
                }
            }
        }
    }
}

static void init_passes(tts_pass *dst, const kt_stack *S, int D, float *vg) {
    for (int pi = 0; pi < S->n; pi++) {
        const kt_pass *p = S->p + pi;
        tts_pass *op = dst + pi;
        op->k = p->k; op->d = p->d; op->u = p->u;
        const uint8_t *q = kt_ram + p->t;
        const int8_t *g = (const int8_t *)q + D, *bi = g + D, *re = bi + D, *w = re + D;
        for (int i = 0; i < D; i++) {
            op->ts[i] = scale_val(p->t, i) * p->dss;
            op->g[i]  = (float)g[i] * p->gs;
            op->bi[i] = (float)bi[i] * p->bs;
            op->re[i] = (float)re[i] * p->rs;
            for (int n = 0; n < p->k; n++) op->w_raw[n][i] = (float)w[i * p->k + n];
        }
    }
    const int8_t *sg = (const int8_t *)kt_ram + S->g;
    for (int i = 0; i < D; i++) vg[i] = (float)sg[i] * S->gs;
}

static void init_model_tables(void) {
    g_w16_used = 0; g_w7_used = 0; g_sc_used = 0;
    for (int i = 0; i < 2; i++) { init_lin(&vl_enc_up[i], &kt_enc_up[i]); init_lin(&vl_enc_dn[i], &kt_enc_dn[i]); }
    init_lin(&vl_a_up[0], &kt_a_up[0]); init_lin(&vl_a_dn[0], &kt_a_dn[0]);
    init_lin(&vl_d_up[0], &kt_d_up[0]); init_lin(&vl_d_dn[0], &kt_d_dn[0]);
    init_lin(&vl_dur, &kt_dur); init_lin(&vl_fin, &kt_fin); init_lin(&vl_pit, &kt_pit);
    init_lin(&vl_cin, &kt_cin); init_lin(&vl_out, &kt_out);
    init_lin(&vl_BH, &kt_BH); init_lin(&vl_BN, &kt_BN); init_lin(&vl_BP, &kt_BP);

    init_passes(vp_enc, &kt_enc, KT_DP, vg_enc);
    init_passes(vp_a,   &kt_a,   KT_DA, vg_a);
    init_passes(vp_d,   &kt_d,   KT_DD, vg_d);

    const uint8_t *ks = kt_ram + KT_BSCALE;
    for (int k = 0; k < KT_NC; k++) g_bscale[k] = f_exp((float)(ks[k] ^ 128) * -0.0288811325f);
    const int8_t *mt = (const int8_t *)kt_ram + KT_MEANS;
    memset(g_meanH, 0, sizeof g_meanH); memset(g_meanN, 0, sizeof g_meanN);
    memset(g_pha, 0, sizeof g_pha);     memset(g_phb, 0, sizeof g_phb);
    for (int b = 0; b < NB; b++) {
        g_meanH[b] = (float)mt[b] * kt_mHs;
        g_meanN[b] = (float)mt[NB + b] * kt_mNs;
        g_pha[b]   = (float)mt[2 * NB + b] * kt_pas;
        g_phb[b]   = (float)mt[3 * NB + b] * kt_pbs;
    }
    for (int v = 0; v < 53; v++) {
        int8_t w[KT_DP];
        planes(kt_ram + kt_emb_w + v * KT_DP / 128 * 48, w, 1);
        const float s = scale_val(kt_emb_s, v) * kt_emb_ss;
        for (int c = 0; c < KT_DP; c++) g_emb[v][c] = (float)w[c] * s;
    }
    const int8_t *cx = (const int8_t *)kt_ram + kt_cx;
    for (int r = 0; r < 6; r++) for (int c = 0; c < KT_DP; c++) g_cx[r][c] = (float)cx[r * KT_DP + c];
}

/* ---- Quantization & Linear Kernels ---- */
static int16_t g_xq16[KW * EMAX] __attribute__((aligned(16)));
static int8_t  g_xq8[KW * EMAX]  __attribute__((aligned(16)));
static float   g_sx[KW]          __attribute__((aligned(16)));
static int32_t g_sumx[KW]        __attribute__((aligned(16)));

static void quant_c(const float *X, const float *known_max, int J, int n, int xs, int want_i8) {
    const int st = P16(n);
#ifdef TTS_WAT_KERNELS
    if (want_i8) {
        wat_quant(X, known_max, g_xq8, g_sx, g_sumx, J, n, xs, st);
        return;
    }
    #ifndef TTS_RELAXED
    wat_quant(X, known_max, g_xq16, g_sx, g_sumx, J, n, xs, st);
    return;
    #endif
#endif
    const v128_t magic = wasm_f32x4_splat(12582912.0f);
    const v128_t moff  = wasm_i32x4_splat(0x4B400000);
    for (int j = 0; j < J; j++) {
        const float *x = X + j * xs;
        float m;
        if (known_max) {
            m = known_max[j];
            if (m < 1e-20f) m = 1e-20f;
        } else {
            v128_t vmax = wasm_f32x4_splat(1e-20f);
            int i = 0;
            for (; i + 4 <= n; i += 4) vmax = wasm_f32x4_pmax(vmax, wasm_f32x4_abs(wasm_v128_load(x + i)));
            v128_t hi = wasm_i32x4_shuffle(vmax, vmax, 2, 3, 0, 1);
            vmax = wasm_f32x4_pmax(vmax, hi);
            vmax = wasm_f32x4_pmax(vmax, wasm_i32x4_shuffle(vmax, vmax, 1, 0, 3, 2));
            m = wasm_f32x4_extract_lane(vmax, 0);
            for (; i < n; i++) { float a = f_abs(x[i]); if (a > m) m = a; }
        }
        const float inv = 127.0f * f_recip(m);
        const v128_t vinv = wasm_f32x4_splat(inv);
        g_sx[j] = m * (1.0f / 127.0f);

        if (want_i8) {
            int8_t *q8 = g_xq8 + j * st;
            v128_t vsum = wasm_i32x4_splat(0);
            int i = 0;
            for (; i + 16 <= n; i += 16) {
                v128_t i0 = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(x + i),      vinv), magic), moff);
                v128_t i1 = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(x + i + 4),  vinv), magic), moff);
                v128_t i2 = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(x + i + 8),  vinv), magic), moff);
                v128_t i3 = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(x + i + 12), vinv), magic), moff);
                vsum = wasm_i32x4_add(vsum, wasm_i32x4_add(wasm_i32x4_add(i0, i1), wasm_i32x4_add(i2, i3)));
                v128_t p01 = wasm_i16x8_narrow_i32x4(i0, i1);
                v128_t p23 = wasm_i16x8_narrow_i32x4(i2, i3);
                wasm_v128_store(q8 + i, wasm_i8x16_narrow_i16x8(p01, p23));
            }
            int32_t sx_sum = hsum_i32x4(vsum);
            for (; i < n; i++) {
                union { float f; int32_t i; } v; v.f = x[i] * inv + 12582912.0f;
                int8_t qi = (int8_t)v.i; q8[i] = qi; sx_sum += qi;
            }
            for (; i < st; i++) q8[i] = 0;
            g_sumx[j] = sx_sum;
        } else {
            int16_t *q16 = g_xq16 + j * st;
            int i = 0;
            for (; i + 8 <= n; i += 8) {
                v128_t i0 = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(x + i),     vinv), magic), moff);
                v128_t i1 = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(x + i + 4), vinv), magic), moff);
                wasm_v128_store(q16 + i, wasm_i16x8_narrow_i32x4(i0, i1));
            }
            for (; i < n; i++) {
                union { float f; int32_t i; } v; v.f = x[i] * inv + 12582912.0f;
                q16[i] = (int8_t)v.i;
            }
            for (; i < st; i++) q16[i] = 0;
        }
    }
}

/* Panel-packed zero-spill 4x2 GEMM (optionally fused with exact GELU + per-frame absmax!) */
static void lin_exec(const tts_lin *restrict l, const float *restrict X, const float *restrict known_max,
                     int J, int xs, float *restrict Y, int ys, int fuse_gelu, float *restrict out_max) {
    const int st = l->in_pad, opad = l->out_pad;
#ifdef TTS_RELAXED
    const int use_rel = (l->w_bias != 0);
#else
    const int use_rel = 0;
#endif
    quant_c(X, known_max, J, l->in, xs, use_rel);

#ifdef TTS_WAT_KERNELS
    if (use_rel) {
        if (fuse_gelu)
            wat_gemm_up_gelu_max(l->w7_panel, g_xq8, g_sx, g_sumx, l->sc, l->bi, Y, out_max, g_gelu_pair, opad, J, st, ys, l->w_bias);
        else
            wat_gemm_4x2(l->w7_panel, g_xq8, g_sx, g_sumx, l->sc, l->bi, Y, opad, J, st, ys, l->w_bias);
        return;
    }
    #ifndef TTS_RELAXED
    if (fuse_gelu)
        wat_gemm_up_gelu_max(l->w16_panel, g_xq16, g_sx, g_sumx, l->sc, l->bi, Y, out_max, g_gelu_pair, opad, J, st, ys, 0);
    else
        wat_gemm_4x2(l->w16_panel, g_xq16, g_sx, g_sumx, l->sc, l->bi, Y, opad, J, st, ys, 0);
    return;
    #endif
#endif

    int j = 0;
#ifdef TTS_RELAXED
    if (use_rel) {
        const int wb = l->w_bias;
        for (; j + 2 <= J; j += 2) {
            const int8_t *restrict x0 = g_xq8 + j * st, *restrict x1 = x0 + st;
            const v128_t vsx0 = wasm_f32x4_splat(g_sx[j]), vsx1 = wasm_f32x4_splat(g_sx[j + 1]);
            const v128_t vbx0 = wasm_i32x4_splat(wb * g_sumx[j]), vbx1 = wasm_i32x4_splat(wb * g_sumx[j + 1]);
            float *restrict y0 = Y + j * ys, *restrict y1 = y0 + ys;
            v128_t vm0 = wasm_f32x4_splat(1e-20f), vm1 = wasm_f32x4_splat(1e-20f);
            const uint8_t *restrict wp = l->w7_panel;
            for (int o = 0; o < opad; o += 4) {
                v128_t a00 = wasm_i32x4_splat(0), a01 = wasm_i32x4_splat(0);
                v128_t a10 = wasm_i32x4_splat(0), a11 = wasm_i32x4_splat(0);
                v128_t a20 = wasm_i32x4_splat(0), a21 = wasm_i32x4_splat(0);
                v128_t a30 = wasm_i32x4_splat(0), a31 = wasm_i32x4_splat(0);
                int k = 0;
                #pragma clang loop unroll(disable)
                for (; k + 32 <= st; k += 32, wp += 128) {
                    v128_t vx0 = wasm_v128_load(x0 + k), vx1 = wasm_v128_load(x1 + k), vw;
                    vw = wasm_v128_load(wp + 0);  a00 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a00); a01 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a01);
                    vw = wasm_v128_load(wp + 16); a10 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a10); a11 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a11);
                    vw = wasm_v128_load(wp + 32); a20 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a20); a21 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a21);
                    vw = wasm_v128_load(wp + 48); a30 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a30); a31 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a31);
                    vx0 = wasm_v128_load(x0 + k + 16); vx1 = wasm_v128_load(x1 + k + 16);
                    vw = wasm_v128_load(wp + 64);  a00 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a00); a01 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a01);
                    vw = wasm_v128_load(wp + 80);  a10 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a10); a11 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a11);
                    vw = wasm_v128_load(wp + 96);  a20 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a20); a21 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a21);
                    vw = wasm_v128_load(wp + 112); a30 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a30); a31 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a31);
                }
                if (k < st) {
                    v128_t vx0 = wasm_v128_load(x0 + k), vx1 = wasm_v128_load(x1 + k), vw;
                    vw = wasm_v128_load(wp + 0);  a00 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a00); a01 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a01);
                    vw = wasm_v128_load(wp + 16); a10 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a10); a11 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a11);
                    vw = wasm_v128_load(wp + 32); a20 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a20); a21 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a21);
                    vw = wasm_v128_load(wp + 48); a30 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a30); a31 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a31);
                    wp += 64;
                }
                v128_t sc = wasm_v128_load(l->sc + o), bi = wasm_v128_load(l->bi + o);
                v128_t f0 = wasm_f32x4_convert_i32x4(wasm_i32x4_sub(hsum4_i32x4(a00, a10, a20, a30), vbx0));
                v128_t f1 = wasm_f32x4_convert_i32x4(wasm_i32x4_sub(hsum4_i32x4(a01, a11, a21, a31), vbx1));
                v128_t r0 = wasm_f32x4_add(wasm_f32x4_mul(f0, wasm_f32x4_mul(vsx0, sc)), bi);
                v128_t r1 = wasm_f32x4_add(wasm_f32x4_mul(f1, wasm_f32x4_mul(vsx1, sc)), bi);
                if (fuse_gelu) {
                    r0 = f_gelu4_exact(r0);
                    r1 = f_gelu4_exact(r1);
                    vm0 = wasm_f32x4_pmax(vm0, wasm_f32x4_abs(r0));
                    vm1 = wasm_f32x4_pmax(vm1, wasm_f32x4_abs(r1));
                }
                wasm_v128_store(y0 + o, r0);
                wasm_v128_store(y1 + o, r1);
            }
            if (fuse_gelu) {
                vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 2, 3, 0, 1));
                vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 1, 0, 3, 2));
                out_max[j] = wasm_f32x4_extract_lane(vm0, 0);
                vm1 = wasm_f32x4_pmax(vm1, wasm_i32x4_shuffle(vm1, vm1, 2, 3, 0, 1));
                vm1 = wasm_f32x4_pmax(vm1, wasm_i32x4_shuffle(vm1, vm1, 1, 0, 3, 2));
                out_max[j + 1] = wasm_f32x4_extract_lane(vm1, 0);
            }
        }
        for (; j < J; j++) {
            const v128_t *restrict x0 = (const v128_t *)__builtin_assume_aligned(g_xq8 + j * st, 16);
            const v128_t vsx0 = wasm_f32x4_splat(g_sx[j]);
            const v128_t vbx0 = wasm_i32x4_splat(wb * g_sumx[j]);
            float *restrict y0 = Y + j * ys;
            v128_t vm0 = wasm_f32x4_splat(1e-20f);
            const v128_t *restrict wp = (const v128_t *)__builtin_assume_aligned(l->w7_panel, 16);
            const int nv = st >> 4;
            for (int o = 0; o < opad; o += 4) {
                v128_t a0 = wasm_i32x4_splat(0), a1 = wasm_i32x4_splat(0);
                v128_t a2 = wasm_i32x4_splat(0), a3 = wasm_i32x4_splat(0);
                for (int k = 0; k < nv; k++, wp += 4) {
                    v128_t vx0 = x0[k];
                    a0 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wp[0], a0);
                    a1 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wp[1], a1);
                    a2 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wp[2], a2);
                    a3 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wp[3], a3);
                }
                v128_t sc = wasm_v128_load(l->sc + o), bi = wasm_v128_load(l->bi + o);
                v128_t f0 = wasm_f32x4_convert_i32x4(wasm_i32x4_sub(hsum4_i32x4(a0, a1, a2, a3), vbx0));
                v128_t r0 = wasm_f32x4_add(wasm_f32x4_mul(f0, wasm_f32x4_mul(vsx0, sc)), bi);
                if (fuse_gelu) {
                    r0 = f_gelu4_exact(r0);
                    vm0 = wasm_f32x4_pmax(vm0, wasm_f32x4_abs(r0));
                }
                wasm_v128_store(y0 + o, r0);
            }
            if (fuse_gelu) {
                vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 2, 3, 0, 1));
                vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 1, 0, 3, 2));
                out_max[j] = wasm_f32x4_extract_lane(vm0, 0);
            }
        }
        return;
    }
#endif
    /* Standard SIMD128 panel-packed 4x2 microkernel (int16 + i32x4.dot_i16x8_s) */
    for (; j + 2 <= J; j += 2) {
        const v128_t *restrict x0 = (const v128_t *)__builtin_assume_aligned(g_xq16 + j * st, 16);
        const v128_t *restrict x1 = (const v128_t *)__builtin_assume_aligned(g_xq16 + (j + 1) * st, 16);
        const v128_t vsx0 = wasm_f32x4_splat(g_sx[j]), vsx1 = wasm_f32x4_splat(g_sx[j + 1]);
        float *restrict y0 = Y + j * ys, *restrict y1 = y0 + ys;
        v128_t vm0 = wasm_f32x4_splat(1e-20f), vm1 = wasm_f32x4_splat(1e-20f);
        const v128_t *restrict wp = (const v128_t *)__builtin_assume_aligned(l->w16_panel, 16);
        const int nv = st >> 3;
        for (int o = 0; o < opad; o += 4) {
            v128_t a00 = wasm_i32x4_splat(0), a01 = wasm_i32x4_splat(0);
            v128_t a10 = wasm_i32x4_splat(0), a11 = wasm_i32x4_splat(0);
            v128_t a20 = wasm_i32x4_splat(0), a21 = wasm_i32x4_splat(0);
            v128_t a30 = wasm_i32x4_splat(0), a31 = wasm_i32x4_splat(0);
            #pragma clang loop unroll(disable)
            for (int k = 0; k < nv; k += 2, wp += 8) {
                v128_t vx0 = x0[k], vx1 = x1[k], vw;
                vw = wp[0]; a00 = wasm_i32x4_add(a00, wasm_i32x4_dot_i16x8(vw, vx0)); a01 = wasm_i32x4_add(a01, wasm_i32x4_dot_i16x8(vw, vx1));
                vw = wp[1]; a10 = wasm_i32x4_add(a10, wasm_i32x4_dot_i16x8(vw, vx0)); a11 = wasm_i32x4_add(a11, wasm_i32x4_dot_i16x8(vw, vx1));
                vw = wp[2]; a20 = wasm_i32x4_add(a20, wasm_i32x4_dot_i16x8(vw, vx0)); a21 = wasm_i32x4_add(a21, wasm_i32x4_dot_i16x8(vw, vx1));
                vw = wp[3]; a30 = wasm_i32x4_add(a30, wasm_i32x4_dot_i16x8(vw, vx0)); a31 = wasm_i32x4_add(a31, wasm_i32x4_dot_i16x8(vw, vx1));
                vx0 = x0[k + 1]; vx1 = x1[k + 1];
                vw = wp[4]; a00 = wasm_i32x4_add(a00, wasm_i32x4_dot_i16x8(vw, vx0)); a01 = wasm_i32x4_add(a01, wasm_i32x4_dot_i16x8(vw, vx1));
                vw = wp[5]; a10 = wasm_i32x4_add(a10, wasm_i32x4_dot_i16x8(vw, vx0)); a11 = wasm_i32x4_add(a11, wasm_i32x4_dot_i16x8(vw, vx1));
                vw = wp[6]; a20 = wasm_i32x4_add(a20, wasm_i32x4_dot_i16x8(vw, vx0)); a21 = wasm_i32x4_add(a21, wasm_i32x4_dot_i16x8(vw, vx1));
                vw = wp[7]; a30 = wasm_i32x4_add(a30, wasm_i32x4_dot_i16x8(vw, vx0)); a31 = wasm_i32x4_add(a31, wasm_i32x4_dot_i16x8(vw, vx1));
            }
            v128_t sc = wasm_v128_load(l->sc + o), bi = wasm_v128_load(l->bi + o);
            v128_t f0 = wasm_f32x4_convert_i32x4(hsum4_i32x4(a00, a10, a20, a30));
            v128_t f1 = wasm_f32x4_convert_i32x4(hsum4_i32x4(a01, a11, a21, a31));
            v128_t r0 = wasm_f32x4_add(wasm_f32x4_mul(f0, wasm_f32x4_mul(vsx0, sc)), bi);
            v128_t r1 = wasm_f32x4_add(wasm_f32x4_mul(f1, wasm_f32x4_mul(vsx1, sc)), bi);
            if (fuse_gelu) {
                r0 = f_gelu4_exact(r0);
                r1 = f_gelu4_exact(r1);
                vm0 = wasm_f32x4_pmax(vm0, wasm_f32x4_abs(r0));
                vm1 = wasm_f32x4_pmax(vm1, wasm_f32x4_abs(r1));
            }
            wasm_v128_store(y0 + o, r0);
            wasm_v128_store(y1 + o, r1);
        }
        if (fuse_gelu) {
            vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 2, 3, 0, 1));
            vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 1, 0, 3, 2));
            out_max[j] = wasm_f32x4_extract_lane(vm0, 0);
            vm1 = wasm_f32x4_pmax(vm1, wasm_i32x4_shuffle(vm1, vm1, 2, 3, 0, 1));
            vm1 = wasm_f32x4_pmax(vm1, wasm_i32x4_shuffle(vm1, vm1, 1, 0, 3, 2));
            out_max[j + 1] = wasm_f32x4_extract_lane(vm1, 0);
        }
    }
    for (; j < J; j++) {
        const v128_t *restrict x0 = (const v128_t *)__builtin_assume_aligned(g_xq16 + j * st, 16);
        const v128_t vsx0 = wasm_f32x4_splat(g_sx[j]);
        float *restrict y0 = Y + j * ys;
        v128_t vm0 = wasm_f32x4_splat(1e-20f);
        const v128_t *restrict wp = (const v128_t *)__builtin_assume_aligned(l->w16_panel, 16);
        const int nv = st >> 3;
        for (int o = 0; o < opad; o += 4) {
            v128_t a0 = wasm_i32x4_splat(0), a1 = wasm_i32x4_splat(0);
            v128_t a2 = wasm_i32x4_splat(0), a3 = wasm_i32x4_splat(0);
            for (int k = 0; k < nv; k++, wp += 4) {
                v128_t vx0 = x0[k];
                a0 = wasm_i32x4_add(a0, wasm_i32x4_dot_i16x8(wp[0], vx0));
                a1 = wasm_i32x4_add(a1, wasm_i32x4_dot_i16x8(wp[1], vx0));
                a2 = wasm_i32x4_add(a2, wasm_i32x4_dot_i16x8(wp[2], vx0));
                a3 = wasm_i32x4_add(a3, wasm_i32x4_dot_i16x8(wp[3], vx0));
            }
            v128_t sc = wasm_v128_load(l->sc + o), bi = wasm_v128_load(l->bi + o);
            v128_t f0 = wasm_f32x4_convert_i32x4(hsum4_i32x4(a0, a1, a2, a3));
            v128_t r0 = wasm_f32x4_add(wasm_f32x4_mul(f0, wasm_f32x4_mul(vsx0, sc)), bi);
            if (fuse_gelu) {
                r0 = f_gelu4_exact(r0);
                vm0 = wasm_f32x4_pmax(vm0, wasm_f32x4_abs(r0));
            }
            wasm_v128_store(y0 + o, r0);
        }
        if (fuse_gelu) {
            vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 2, 3, 0, 1));
            vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 1, 0, 3, 2));
            out_max[j] = wasm_f32x4_extract_lane(vm0, 0);
        }
    }
}

/* ---- ConvNeXt-like Passes ---- */
static void norm_exact(float *x, int n) {
    float mu = 0.0f, v = 0.0f;
    const float r = f_recip((float)n);
    for (int i = 0; i < n; i++) mu += x[i];
    mu *= r;
    for (int i = 0; i < n; i++) { const float d = x[i] - mu; x[i] = d; v += d * d; }
    const v128_t inv = wasm_f32x4_splat(f_rsqrt(v * r + 1e-6f));
    for (int i = 0; i < n; i += 4) wasm_v128_store(x + i, wasm_f32x4_mul(wasm_v128_load(x + i), inv));
}

static float g_h[KW * EMAX] __attribute__((aligned(16)));
static float g_t[KW * DMAX] __attribute__((aligned(16)));

static void run_pass(const tts_lin *ups, const tts_lin *dns, const tts_pass *op,
                     const float *x, float *y, int J, int D) {
    const int k = op->k, c = k / 2, dD = op->d * D;
    float tmax[KW] __attribute__((aligned(16)));
    float hmax[KW] __attribute__((aligned(16)));

#ifdef TTS_WAT_KERNELS
    wat_dwconv_norm_affine(x - c * op->d * D, &op->w_raw[0][0], op->ts, op->g, op->bi, g_t, tmax, J, D, k, dD);
#else
    const float rD = f_recip((float)D);
    for (int j = 0; j < J; j++) {
        float *t = g_t + j * D;
        const float *r = x + (j - c * op->d) * D;
        for (int i = 0; i < D; i += 4) {
            v128_t v = wasm_f32x4_mul(wasm_v128_load(op->w_raw[0] + i), wasm_v128_load(r + i));
            for (int n = 1; n < k; n++)
                v = wasm_f32x4_add(v, wasm_f32x4_mul(wasm_v128_load(op->w_raw[n] + i), wasm_v128_load(r + n * dD + i)));
            wasm_v128_store(t + i, wasm_f32x4_mul(v, wasm_v128_load(op->ts + i)));
        }
        /* Exact scalar mean/var + fused SIMD scale * g + bi + absmax! */
        float mu = 0.0f, vv = 0.0f;
        for (int i = 0; i < D; i++) mu += t[i];
        mu *= rD;
        for (int i = 0; i < D; i++) { const float d = t[i] - mu; t[i] = d; vv += d * d; }
        const v128_t inv = wasm_f32x4_splat(f_rsqrt(vv * rD + 1e-6f));
        v128_t vm = wasm_f32x4_splat(1e-20f);
        for (int i = 0; i < D; i += 4) {
            /* Preserve exact rounding order: (t[i] * inv) * g[i] + bi[i] */
            v128_t u = wasm_f32x4_mul(wasm_v128_load(t + i), inv);
            u = wasm_f32x4_add(wasm_f32x4_mul(u, wasm_v128_load(op->g + i)), wasm_v128_load(op->bi + i));
            vm = wasm_f32x4_pmax(vm, wasm_f32x4_abs(u));
            wasm_v128_store(t + i, u);
        }
        vm = wasm_f32x4_pmax(vm, wasm_i32x4_shuffle(vm, vm, 2, 3, 0, 1));
        vm = wasm_f32x4_pmax(vm, wasm_i32x4_shuffle(vm, vm, 1, 0, 3, 2));
        tmax[j] = wasm_f32x4_extract_lane(vm, 0);
    }
#endif
    const tts_lin *up = ups + op->u, *dn = dns + op->u;
    const int E = up->out;
    /* Fused lin(up) -> branchless exact GELU -> per-frame absmax! */
    lin_exec(up, g_t, tmax, J, D, g_h, E, 1, hmax);
    lin_exec(dn, g_h, hmax, J, E, g_t, D, 0, NULL);
    for (int j = 0; j < J; j++) {
        const float *xj = x + j * D, *tj = g_t + j * D;
        float *yj = y + j * D;
        for (int i = 0; i < D; i += 4)
            wasm_v128_store(yj + i, wasm_f32x4_add(wasm_v128_load(xj + i), wasm_f32x4_mul(wasm_v128_load(tj + i), wasm_v128_load(op->re + i))));
    }
}

static float g_hist[MX(KT_HISTP * KT_DP, KT_HISTA * KT_DA + KT_HISTD * KT_DD)] __attribute__((aligned(16)));
static float g_x[MX((2 * KT_PADP + KW) * KT_DP, MX((2 * KT_PADA + KW) * KT_DA, (2 * KT_PADD + KW) * KT_DD))] __attribute__((aligned(16)));
typedef struct { float *hist; int have[8], outn[8]; } tts_run;

static int push_stack(const tts_lin *ups, const tts_lin *dns, const tts_pass *ops, const float *vg,
                      int n_passes, tts_run *R, float *x, int J, int D, int total) {
    float *h = R->hist;
    for (int i = 0; i < n_passes; i++) {
        const tts_pass *p = ops + i;
        const int pad = (p->k / 2) * p->d;
        const size_t H = (size_t)(2 * pad * D) * sizeof(float);
        memcpy(g_x, h, H);
        memcpy(g_x + 2 * pad * D, x, (size_t)(J * D) * sizeof(float));
        memcpy(h, g_x + J * D, H);
        h += 2 * pad * D;
        const int first = R->have[i] - pad;
        const int skip = first < 0 ? (-first < J ? -first : J) : 0;
        int m = J - skip;
        if (R->outn[i] + m > total) m = total - R->outn[i];
        if (m < 0) m = 0;
        if (m) run_pass(ups, dns, p, g_x + (pad + skip) * D, x, m, D);
        R->have[i] += J; R->outn[i] += m; J -= skip;
        if (J <= 0) return 0;
        memset(x + m * D, 0, (size_t)((J - m) * D) * sizeof(float));
    }
    for (int j = 0; j < J; j++) {
        float *r = x + j * D;
        norm_exact(r, D);
        for (int i = 0; i < D; i += 4)
            wasm_v128_store(r + i, wasm_f32x4_mul(wasm_v128_load(r + i), wasm_v128_load(vg + i)));
    }
    return J;
}

/* ---- Sound Synthesis Half (Tile-Batched + 4-Wide SOA FFT + Unvoiced Skipping) ---- */
static int16_t r_sh[4096] __attribute__((aligned(16)));
static int16_t r_sn[4096] __attribute__((aligned(16)));
static float g_ola[WIN]   __attribute__((aligned(16)));
static float g_aH[KW][NB_PAD] __attribute__((aligned(16)));
static float g_aN[KW][NB_PAD] __attribute__((aligned(16)));
static float g_ph[KW][NB_PAD] __attribute__((aligned(16)));
static float g_rp[KW][NPH_PAD] __attribute__((aligned(16)));
static float g_Y[2 * KW][NB_PAD] __attribute__((aligned(16)));
static float g_S[4][NB_PAD] __attribute__((aligned(16)));

typedef struct {
    uint32_t ph, rs;
    int src, T, n, done, K, rest;
    float rK;
} tts_syn;

#define KT_REST 7 /* 56 ms trailing silence after punctuation mark (upstream v1.0.1) */
static inline int is_mark(int v) { return v >= ESP_PH_EXCL && v <= ESP_PH_QUEST; }

static tts_syn Q;
static float hz[256];
static uint8_t vu[256];

/* Output sink buffer for pull-based streaming or batch rendering */
static int16_t *g_out_buf;
static int g_out_len, g_out_cap;
static int g_out_hash_mode;
static uint32_t g_out_hash;

static inline void sink_write(const int16_t *pcm, int n) {
    if (g_out_hash_mode) {
        uint32_t s = g_out_hash;
        for (int i = 0; i < n; i++) {
            uint16_t v = (uint16_t)pcm[i];
            s = (s ^ (v & 255u)) * 16777619u;
            s = (s ^ (v >> 8)) * 16777619u;
        }
        g_out_hash = s;
    } else if (g_out_buf && g_out_len + n <= g_out_cap) {
        memcpy(g_out_buf + g_out_len, pcm, (size_t)n * 2);
    }
    g_out_len += n;
}

static void source_hop(int i0, int i1, int s0, int s1) {
    const float f0 = hz[i0 & 255], f1 = hz[i1 & 255];
    const int u0 = vu[i0 & 255], u1 = vu[i1 & 255];
    const float df = f1 - f0;
    int wi = (s0 + HOP / 2) % HOP;
    uint32_t ph = Q.ph, rs = Q.rs;

    if (!(u0 | u1)) {
        for (int s = s0; s < s1; s++) {
            float f = f0 + df * g_hop[wi];
            if (++wi == HOP) wi = 0;
            if (f < 40.0f) f = 40.0f;
            ph += (uint32_t)f_round(f * 2796.20264f) << 6;
            r_sh[s & 4095] = 0;
            rs = rs * 1664525u + 1013904223u;
            r_sn[s & 4095] = (int16_t)((int32_t)rs >> 16);
        }
        Q.ph = ph; Q.rs = rs;
        return;
    }

    /* Voiced hop: check if K stays constant across this whole sub-hop! (true >98% of hops!) */
    int K = Q.K;
    float flo_s = f0 < f1 ? f0 : f1; if (flo_s < 40.0f) flo_s = 40.0f;
    float fhi_s = f0 > f1 ? f0 : f1; if (fhi_s < 40.0f) fhi_s = 40.0f;
    int K_lo = K; while (K_lo < 120 && flo_s * (float)(K_lo + 1) <= 11000.0f) K_lo++; while (K_lo > 1 && flo_s * (float)K_lo > 11000.0f) K_lo--;
    int K_hi = K; while (K_hi < 120 && fhi_s * (float)(K_hi + 1) <= 11000.0f) K_hi++; while (K_hi > 1 && fhi_s * (float)K_hi > 11000.0f) K_hi--;

    int s = s0;
    if (K_lo == K_hi) {
        if (K_lo != Q.K) { Q.K = K_lo; Q.rK = f_rsqrt((float)K_lo) * SRC; }
#ifdef TTS_WAT_KERNELS
        uint32_t ph_rs[2] = { ph, rs };
        int s_new = wat_source_hop_voiced(r_sh, r_sn, g_hop, g_sin, ph_rs, s, s1, wi, K_lo, Q.rK, f0, df, (float)u0, (float)(u1 - u0));
        wi = (wi + (s_new - s)) % HOP;
        s = s_new;
        ph = ph_rs[0]; rs = ph_rs[1];
#else
        const uint32_t Ku = (uint32_t)K_lo;
        const v128_t vK = wasm_i32x4_splat((int32_t)Ku);
        const v128_t vK1 = wasm_i32x4_splat((int32_t)(Ku + 1));
        const v128_t vKpair = wasm_f32x4_splat((float)(K_lo * (K_lo + 1) / 2));
        const v128_t vrK = wasm_f32x4_splat(Q.rK);
        const v128_t vf0 = wasm_f32x4_splat(f0), vdf = wasm_f32x4_splat(df);
        const v128_t v40 = wasm_f32x4_splat(40.0f);
        const v128_t vphc = wasm_f32x4_splat(2796.20264f);
        const v128_t vu0 = wasm_f32x4_splat((float)u0), vdu = wasm_f32x4_splat((float)(u1 - u0));
        const v128_t veps = wasm_f32x4_splat(1e-3f);
        const v128_t vlin = wasm_f32x4_splat(1.46291804e-9f);
        const v128_t vhalf = wasm_f32x4_splat(0.5f);
        const v128_t vmagic = wasm_f32x4_splat(12582912.0f);
        const v128_t vmoff  = wasm_i32x4_splat(0x4B400000);
        const v128_t vzero  = wasm_i32x4_splat(0);

        /* Fast 4-sample SIMD loop while wi+4 <= HOP */
        while (s + 4 <= s1 && wi + 4 <= HOP) {
            v128_t vw = wasm_v128_load(g_hop + wi);
            wi += 4; if (wi == HOP) wi = 0;
            v128_t vf = wasm_f32x4_pmax(v40, wasm_f32x4_add(vf0, wasm_f32x4_mul(vdf, vw)));
            v128_t dph = wasm_i32x4_shl(wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(vf, vphc), vmagic), vmoff), 6);
            /* SIMD prefix sum of dph: 2 shuffles + 3 adds instead of 4 extracts + 3 inserts */
            v128_t psum = wasm_i32x4_add(dph, wasm_i32x4_shuffle(vzero, dph, 0, 4, 5, 6));
            psum = wasm_i32x4_add(psum, wasm_i32x4_shuffle(vzero, psum, 0, 1, 4, 5));
            v128_t vph = wasm_i32x4_add(wasm_i32x4_splat((int32_t)ph), psum);
            ph = (uint32_t)wasm_i32x4_extract_lane(vph, 3);
            /* Q.ph is ALWAYS a multiple of 64 -> ((uint64_t)ph * K) >> 1 === (ph >> 1) * K (exact 32-bit!) */
            v128_t vh = wasm_u32x4_shr(vph, 1);
            v128_t vd = s32_4(vh);
            v128_t mask = wasm_f32x4_gt(vd, veps);
            v128_t va_main = wasm_f32x4_mul(wasm_f32x4_mul(s32_4(wasm_i32x4_mul(vh, vK)), s32_4(wasm_i32x4_mul(vh, vK1))), f_recip4(vd));
            v128_t va_small = wasm_f32x4_mul(wasm_f32x4_mul(wasm_f32x4_convert_i32x4(vph), vlin), vKpair);
            v128_t va = wasm_v128_bitselect(va_main, va_small, mask);
            v128_t gain = wasm_f32x4_mul(vrK, wasm_f32x4_add(vu0, wasm_f32x4_mul(vdu, vw)));
            v128_t outf = wasm_f32x4_mul(wasm_f32x4_mul(va, gain), vhalf);
            v128_t outi = wasm_i32x4_sub(wasm_f32x4_add(outf, vmagic), vmoff);
            const int idx = s & 4095;
            if (idx + 4 <= 4096) {
                wasm_v128_store64_lane(r_sh + idx, wasm_i16x8_narrow_i32x4(outi, outi), 0);
                uint32_t r0 = rs * 1664525u + 1013904223u;
                uint32_t r1 = r0 * 1664525u + 1013904223u;
                uint32_t r2 = r1 * 1664525u + 1013904223u;
                uint32_t r3 = r2 * 1664525u + 1013904223u;
                rs = r3;
                uint64_t sn4 = ((uint64_t)(uint16_t)(r0 >> 16))
                             | ((uint64_t)(uint16_t)(r1 >> 16) << 16)
                             | ((uint64_t)(uint16_t)(r2 >> 16) << 32)
                             | ((uint64_t)(uint16_t)(r3 >> 16) << 48);
                memcpy(r_sn + idx, &sn4, 8);
            } else {
                r_sh[(s + 0) & 4095] = (int16_t)wasm_i32x4_extract_lane(outi, 0);
                r_sh[(s + 1) & 4095] = (int16_t)wasm_i32x4_extract_lane(outi, 1);
                r_sh[(s + 2) & 4095] = (int16_t)wasm_i32x4_extract_lane(outi, 2);
                r_sh[(s + 3) & 4095] = (int16_t)wasm_i32x4_extract_lane(outi, 3);
                rs = rs * 1664525u + 1013904223u; r_sn[(s + 0) & 4095] = (int16_t)((int32_t)rs >> 16);
                rs = rs * 1664525u + 1013904223u; r_sn[(s + 1) & 4095] = (int16_t)((int32_t)rs >> 16);
                rs = rs * 1664525u + 1013904223u; r_sn[(s + 2) & 4095] = (int16_t)((int32_t)rs >> 16);
                rs = rs * 1664525u + 1013904223u; r_sn[(s + 3) & 4095] = (int16_t)((int32_t)rs >> 16);
            }
            s += 4;
        }
#endif
    }
    Q.ph = ph; Q.rs = rs;
    for (; s < s1; s++) {
        const float w = g_hop[wi];
        if (++wi == HOP) wi = 0;
        float f = f0 + df * w;
        if (f < 40.0f) f = 40.0f;
        Q.ph += (uint32_t)f_round(f * 2796.20264f) << 6;
        int Kc = Q.K;
        while (Kc < 120 && f * (float)(Kc + 1) <= 11000.0f) Kc++;
        while (Kc > 1 && f * (float)Kc > 11000.0f) Kc--;
        if (Kc != Q.K) { Q.K = Kc; Q.rK = f_rsqrt((float)Kc) * SRC; }
        const uint32_t h = Q.ph >> 1;
        const float d = s32(h);
        float a;
        if (d > 1e-3f)
            a = s32(h * (uint32_t)Kc) * s32(h * (uint32_t)(Kc + 1)) * f_recip(d);
        else
            a = (float)(int32_t)Q.ph * 1.46291804e-9f * (float)(Kc * (Kc + 1) / 2);
        a *= Q.rK * ((float)u0 + (float)(u1 - u0) * w);
        r_sh[s & 4095] = (int16_t)f_round(a * 0.5f);
        Q.rs = Q.rs * 1664525u + 1013904223u;
        r_sn[s & 4095] = (int16_t)((int32_t)Q.rs >> 16);
    }
}

static int check_any_voiced(const int16_t *r, int j) {
    int t = j * HOP - WIN / 2;
    if (t >= 0 && t + WIN <= Q.n) {
        int u = t & 4095;
        if (u + WIN <= 4096) {
            v128_t acc = wasm_i32x4_splat(0);
            for (int i = 0; i < WIN; i += 8) acc = wasm_v128_or(acc, wasm_v128_load(r + u + i));
            return wasm_v128_any_true(acc);
        }
    }
    int any = 0;
    for (int i = 0; i < WIN; i++, t++) {
        int u = t;
        if (u < 0) u = -u;
        if (u >= Q.n) u = 2 * (Q.n - 1) - u;
        if (u < 0) u = 0;
        any |= r[u & 4095];
    }
    return any != 0;
}

static void fill_win_simd(const int16_t *r, int j, float g, float *dst) {
    int t = j * HOP - WIN / 2;
    if (t >= 0 && t + WIN <= Q.n && (t & 4095) + WIN <= 4096) {
        const int16_t *src = r + (t & 4095);
        const v128_t vg = wasm_f32x4_splat(g);
        for (int i = 0; i < WIN; i += 8) {
            v128_t v16 = wasm_v128_load(src + i);
            v128_t f0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(v16));
            v128_t f1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(v16));
            wasm_v128_store(dst + i,     wasm_f32x4_mul(wasm_f32x4_mul(f0, vg), wasm_v128_load(g_win + i)));
            wasm_v128_store(dst + i + 4, wasm_f32x4_mul(wasm_f32x4_mul(f1, vg), wasm_v128_load(g_win + i + 4)));
        }
        return;
    }
    for (int i = 0; i < WIN; i++, t++) {
        int u = t;
        if (u < 0) u = -u;
        if (u >= Q.n) u = 2 * (Q.n - 1) - u;
        if (u < 0) u = 0;
        dst[i] = (float)r[u & 4095] * g * g_win[i];
    }
}

static void fill_simd(const int16_t *r, int j, float g, float *dst) {
    memset(dst, 0, ((NFFT - WIN) / 2) * sizeof(float));
    memset(dst + (NFFT + WIN) / 2, 0, ((NFFT - WIN) / 2) * sizeof(float));
    fill_win_simd(r, j, g, dst + (NFFT - WIN) / 2);
}

static inline void call_fftn(float *re, float *im) {
#ifdef TTS_WAT_KERNELS
    wat_fftn(re, im, g_rv, g_tw);
#else
    fftn_simd(re, im);
#endif
}

static inline void call_fft4(v128_t *re, v128_t *im) {
#ifdef TTS_WAT_KERNELS
    wat_fft4(re, im, g_rv, g_sin);
#else
    fft4_simd(re, im);
#endif
}

static void split2_buf(const float *restrict fr, const float *restrict fi,
                       float *restrict Ar, float *restrict Ai,
                       float *restrict Br, float *restrict Bi) {
    /* Bin k = 0 (m = 0) */
    {
        const float zr = fr[0], zi = fi[0];
        if (Ar) { Ar[0] = zr; Br[0] = zi; }
        Ai[0] = 0.0f; Bi[0] = 0.0f;
    }
    /* Bins k = 1..508 (4-wide SIMD, reversed mirror m = 1023..516) */
    const v128_t half = wasm_f32x4_splat(0.5f), mhalf = wasm_f32x4_splat(-0.5f);
    if (Ar) {
        for (int k = 1; k + 4 <= NB; k += 4) {
            const int m = NFFT - k - 3;
            v128_t zr = wasm_v128_load(fr + k), zi = wasm_v128_load(fi + k);
            v128_t vr = wasm_v128_load(fr + m), vi = wasm_v128_load(fi + m);
            v128_t cr = wasm_i32x4_shuffle(vr, vr, 3, 2, 1, 0);
            v128_t ci = wasm_f32x4_neg(wasm_i32x4_shuffle(vi, vi, 3, 2, 1, 0));
            wasm_v128_store(Ar + k, wasm_f32x4_mul(half,  wasm_f32x4_add(zr, cr)));
            wasm_v128_store(Br + k, wasm_f32x4_mul(half,  wasm_f32x4_sub(zi, ci)));
            wasm_v128_store(Ai + k, wasm_f32x4_mul(half,  wasm_f32x4_add(zi, ci)));
            wasm_v128_store(Bi + k, wasm_f32x4_mul(mhalf, wasm_f32x4_sub(zr, cr)));
        }
    } else {
        for (int k = 1; k + 4 <= NB; k += 4) {
            const int m = NFFT - k - 3;
            v128_t zr = wasm_v128_load(fr + k), zi = wasm_v128_load(fi + k);
            v128_t vr = wasm_v128_load(fr + m), vi = wasm_v128_load(fi + m);
            v128_t cr = wasm_i32x4_shuffle(vr, vr, 3, 2, 1, 0);
            v128_t ci = wasm_f32x4_neg(wasm_i32x4_shuffle(vi, vi, 3, 2, 1, 0));
            wasm_v128_store(Ai + k, wasm_f32x4_mul(half,  wasm_f32x4_add(zi, ci)));
            wasm_v128_store(Bi + k, wasm_f32x4_mul(mhalf, wasm_f32x4_sub(zr, cr)));
        }
    }
    /* Tail bin k = 512 (NB - 1) */
    {
        const int k = NB - 1;
        const float zr = fr[k], zi = fi[k];
        if (Ar) { Ar[k] = zr; Br[k] = zi; }
        Ai[k] = 0.0f; Bi[k] = 0.0f;
    }
}

static void join2_single(const float *Ar, const float *Ai, const float *Br, const float *Bi) {
    for (int k = 0; k < NFFT; k++) {
        const int m = k < NB ? k : NFFT - k;
        float ai = 0.0f, bi = 0.0f;
        if (Ai && m && m < NB - 1) {
            ai = k < NB ? Ai[m] : -Ai[m];
            bi = k < NB ? Bi[m] : -Bi[m];
        }
        g_fr[k] = Ar[m] - bi;
        g_fi[k] = ai + Br[m];
    }
    call_fftn(g_fi, g_fr);
}

static void emit_frame(int j) {
    int16_t pcm[HOP] __attribute__((aligned(16)));
    const int s0 = j * HOP - WIN / 2;
    if (j >= 4 && j <= Q.T && s0 >= 0 && s0 + HOP <= Q.n - Q.rest) {
        /* Interior fast path (>97% of frames): vectorized 8-samples/step OLA -> int16! */
        const v128_t vr = wasm_f32x4_splat(1.0f / 1.5f);
        const v128_t vg = wasm_f32x4_splat(KT_GAIN * 32768.0f);
        const v128_t magic = wasm_f32x4_splat(12582912.0f);
        const v128_t moff  = wasm_i32x4_splat(0x4B400000);
        for (int i = 0; i < HOP; i += 8) {
            v128_t v0 = wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(g_ola + i),     vr), vg);
            v128_t v1 = wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(g_ola + i + 4), vr), vg);
            v128_t i0 = wasm_i32x4_sub(wasm_f32x4_add(v0, magic), moff);
            v128_t i1 = wasm_i32x4_sub(wasm_f32x4_add(v1, magic), moff);
            wasm_v128_store(pcm + i, wasm_i16x8_narrow_i32x4(i0, i1));
        }
        sink_write(pcm, HOP);
        Q.done += HOP;
    } else {
        int k = 0;
        for (int i = 0; i < HOP; i++) {
            const int s = s0 + i;
            if (s < 0 || s >= Q.n) continue;
            float r = 1.0f / 1.5f;
            if (j < 4 || j > Q.T) {
                float ws = 0.0f;
                for (int q = j > 3 ? j - 3 : 0; q <= Q.T && q * HOP - WIN / 2 <= s; q++) {
                    const int t = s - q * HOP + WIN / 2;
                    if (t < WIN) ws += g_win[t] * g_win[t];
                }
                r = ws > 1e-11f ? f_recip(ws) : 0.0f;
            }
            const int c = s >= Q.n - Q.rest ? 0 : f_round(g_ola[i] * r * (KT_GAIN * 32768.0f));
            pcm[k++] = (int16_t)(c > 32767 ? 32767 : c < -32768 ? -32768 : c);
        }
        if (k) { sink_write(pcm, k); Q.done += k; }
    }
    memmove(g_ola, g_ola + HOP, (WIN - HOP) * sizeof(float));
    memset(g_ola + WIN - HOP, 0, HOP * sizeof(float));
}

/* Tile-batched vocoder: processes n frames (typically 8 = 4 pairs) with batched BN/BH/BP & 4-wide SOA FFT! */
static void synth_tile(int j0, const float *C, int n, int is_last) {
    /* 1. Generate source waveform up to end of this tile */
    int need = (j0 + n - 1) * HOP + WIN / 2;
    if (need > Q.n || is_last) need = Q.n;
    while (Q.src < need) {
        int i0 = Q.src < HOP / 2 ? 0 : (Q.src - HOP / 2) / HOP;
        int i1 = i0 + 1 < Q.T ? i0 + 1 : Q.T - 1;
        int e  = (i0 + 1) * HOP + HOP / 2;
        if (Q.src < HOP / 2) { i1 = 0; e = HOP / 2; }
        if (e > need) e = need;
        source_hop(i0, i1, Q.src, e);
        Q.src = e;
    }

    /* 2. Check voicing per frame and scale all n conditioning vectors */
    int vflag[KW];
    float x[KW * KT_NC] __attribute__((aligned(16)));
    const v128_t vbss = wasm_f32x4_splat(kt_bss);
    for (int r = 0; r < n; r++) {
        vflag[r] = check_any_voiced(r_sh, j0 + r);
        for (int k = 0; k < KT_NC; k += 4)
            wasm_v128_store(x + r * KT_NC + k, wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(C + r * KT_NC + k), wasm_v128_load(g_bscale + k)), vbss));
    }

    /* 3. Batched BN across all n frames (up to J=8 in one GEMM!) */
    lin_exec(&vl_BN, x + KT_RH, NULL, n, KT_NC, g_aN[0], NB_PAD, 0, NULL);
    const v128_t v6 = wasm_f32x4_splat(6.0f), vm12 = wasm_f32x4_splat(-12.0f);
    for (int r = 0; r < n; r++) {
        for (int b = 0; b < NB; b += 4)
            wasm_v128_store(g_aN[r] + b, wasm_f32x4_pmin(v6, wasm_f32x4_add(wasm_v128_load(g_aN[r] + b), wasm_v128_load(g_meanN + b))));
    }

    /* 4. Identify voiced pairs and batch BH & BP across ONLY voiced pairs! */
    const int npairs = (n + 1) >> 1;
    int pair_any[5], vpairs[5], nvp = 0;
    float xv[KW * KT_NC] __attribute__((aligned(16)));
    int vmap[KW], nvframes = 0;
    for (int p = 0; p < npairs; p++) {
        const int r0 = 2 * p, two = (r0 + 1 < n);
        pair_any[p] = vflag[r0] | (two ? vflag[r0 + 1] : 0);
        if (pair_any[p]) {
            vpairs[nvp++] = p;
            vmap[r0] = nvframes;
            memcpy(xv + nvframes * KT_NC, x + r0 * KT_NC, KT_NC * sizeof(float));
            nvframes++;
            if (two) {
                vmap[r0 + 1] = nvframes;
                memcpy(xv + nvframes * KT_NC, x + (r0 + 1) * KT_NC, KT_NC * sizeof(float));
                nvframes++;
            }
        }
    }

    if (nvp > 0) {
        if (nvp == 4 && nvframes == 8) {
            /* Fast path (majority of tiles): write BH & BP directly into g_aH & g_rp with zero copies! */
            lin_exec(&vl_BH, x, NULL, 8, KT_NC, g_aH[0], NB_PAD, 0, NULL);
            lin_exec(&vl_BP, x + KT_RH + KT_RN, NULL, 8, KT_NC, g_rp[0], NPH_PAD, 0, NULL);
            for (int r = 0; r < 8; r++) {
                for (int b = 0; b < NB; b += 4)
                    wasm_v128_store(g_aH[r] + b, wasm_f32x4_pmax(vm12, wasm_f32x4_pmin(v6, wasm_f32x4_add(wasm_v128_load(g_aH[r] + b), wasm_v128_load(g_meanH + b)))));
            }
        } else {
            static float tmpH[KW][NB_PAD] __attribute__((aligned(16)));
            static float tmpP[KW][NPH_PAD] __attribute__((aligned(16)));
            lin_exec(&vl_BH, xv, NULL, nvframes, KT_NC, tmpH[0], NB_PAD, 0, NULL);
            lin_exec(&vl_BP, xv + KT_RH + KT_RN, NULL, nvframes, KT_NC, tmpP[0], NPH_PAD, 0, NULL);
            for (int r = 0; r < nvframes; r++) {
                for (int b = 0; b < NB; b += 4)
                    wasm_v128_store(tmpH[r] + b, wasm_f32x4_pmax(vm12, wasm_f32x4_pmin(v6, wasm_f32x4_add(wasm_v128_load(tmpH[r] + b), wasm_v128_load(g_meanH + b)))));
            }
            for (int pi = 0; pi < nvp; pi++) {
                const int p = vpairs[pi], r0 = 2 * p, two = (r0 + 1 < n);
                memcpy(g_aH[r0], tmpH[vmap[r0]], NB * sizeof(float));
                memcpy(g_rp[r0], tmpP[vmap[r0]], KT_NPH * sizeof(float));
                if (two) {
                    memcpy(g_aH[r0 + 1], tmpH[vmap[r0 + 1]], NB * sizeof(float));
                    memcpy(g_rp[r0 + 1], tmpP[vmap[r0 + 1]], KT_NPH * sizeof(float));
                } else {
                    memset(g_aH[r0 + 1], 0, NB * sizeof(float));
                }
            }
        }

        /* 5. Min-phase Hilbert FFTs: use 4-wide SOA fft4 when nvp == 4, else single fftn_simd */
        if (nvp == 4) {
            /* Pack 4 symmetric pairs into g_f4r, g_f4i using 4x4 SIMD transpose (half the loads!) */
            g_f4r[0] = wasm_f32x4_make(g_aH[0][0], g_aH[2][0], g_aH[4][0], g_aH[6][0]);
            g_f4i[0] = wasm_f32x4_make(g_aH[1][0], g_aH[3][0], g_aH[5][0], g_aH[7][0]);
            for (int k = 1; k + 4 <= NB; k += 4) {
                v128_t c0, c1, c2, c3;
                transpose4x4_f32(wasm_v128_load(g_aH[0] + k), wasm_v128_load(g_aH[2] + k),
                                 wasm_v128_load(g_aH[4] + k), wasm_v128_load(g_aH[6] + k), &c0, &c1, &c2, &c3);
                g_f4r[k]     = g_f4r[NFFT - k]     = c0;
                g_f4r[k + 1] = g_f4r[NFFT - k - 1] = c1;
                g_f4r[k + 2] = g_f4r[NFFT - k - 2] = c2;
                g_f4r[k + 3] = g_f4r[NFFT - k - 3] = c3;
                transpose4x4_f32(wasm_v128_load(g_aH[1] + k), wasm_v128_load(g_aH[3] + k),
                                 wasm_v128_load(g_aH[5] + k), wasm_v128_load(g_aH[7] + k), &c0, &c1, &c2, &c3);
                g_f4i[k]     = g_f4i[NFFT - k]     = c0;
                g_f4i[k + 1] = g_f4i[NFFT - k - 1] = c1;
                g_f4i[k + 2] = g_f4i[NFFT - k - 2] = c2;
                g_f4i[k + 3] = g_f4i[NFFT - k - 3] = c3;
            }
            g_f4r[512] = wasm_f32x4_make(g_aH[0][512], g_aH[2][512], g_aH[4][512], g_aH[6][512]);
            g_f4i[512] = wasm_f32x4_make(g_aH[1][512], g_aH[3][512], g_aH[5][512], g_aH[7][512]);
            call_fft4(g_f4i, g_f4r); /* inverse: swapped args */
            const v128_t w1 = wasm_f32x4_splat(1.0f / NFFT);
            const v128_t w2 = wasm_f32x4_splat(2.0f / NFFT);
            g_f4r[0] = wasm_f32x4_mul(g_f4r[0], w1); g_f4i[0] = wasm_f32x4_mul(g_f4i[0], w1);
            for (int i = 1; i < NFFT / 2; i++) {
                g_f4r[i] = wasm_f32x4_mul(g_f4r[i], w2);
                g_f4i[i] = wasm_f32x4_mul(g_f4i[i], w2);
            }
            g_f4r[NFFT / 2] = wasm_f32x4_mul(g_f4r[NFFT / 2], w1);
            g_f4i[NFFT / 2] = wasm_f32x4_mul(g_f4i[NFFT / 2], w1);
            memset(g_f4r + NFFT / 2 + 1, 0, (NFFT / 2 - 1) * sizeof(v128_t));
            memset(g_f4i + NFFT / 2 + 1, 0, (NFFT / 2 - 1) * sizeof(v128_t));
            call_fft4(g_f4r, g_f4i);
            const v128_t half = wasm_f32x4_splat(0.5f), mhalf = wasm_f32x4_splat(-0.5f);
            for (int r = 0; r < 8; r++) g_ph[r][0] = 0.0f;
            for (int k = 1; k + 4 <= NB; k += 4) {
                v128_t a0 = wasm_f32x4_mul(half,  wasm_f32x4_sub(g_f4i[k],     g_f4i[NFFT - k]));
                v128_t a1 = wasm_f32x4_mul(half,  wasm_f32x4_sub(g_f4i[k + 1], g_f4i[NFFT - k - 1]));
                v128_t a2 = wasm_f32x4_mul(half,  wasm_f32x4_sub(g_f4i[k + 2], g_f4i[NFFT - k - 2]));
                v128_t a3 = wasm_f32x4_mul(half,  wasm_f32x4_sub(g_f4i[k + 3], g_f4i[NFFT - k - 3]));
                v128_t b0 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(g_f4r[k],     g_f4r[NFFT - k]));
                v128_t b1 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(g_f4r[k + 1], g_f4r[NFFT - k - 1]));
                v128_t b2 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(g_f4r[k + 2], g_f4r[NFFT - k - 2]));
                v128_t b3 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(g_f4r[k + 3], g_f4r[NFFT - k - 3]));
                v128_t c0, c1, c2, c3;
                transpose4x4_f32(a0, a1, a2, a3, &c0, &c1, &c2, &c3);
                wasm_v128_store(g_ph[0] + k, c0); wasm_v128_store(g_ph[2] + k, c1);
                wasm_v128_store(g_ph[4] + k, c2); wasm_v128_store(g_ph[6] + k, c3);
                transpose4x4_f32(b0, b1, b2, b3, &c0, &c1, &c2, &c3);
                wasm_v128_store(g_ph[1] + k, c0); wasm_v128_store(g_ph[3] + k, c1);
                wasm_v128_store(g_ph[5] + k, c2); wasm_v128_store(g_ph[7] + k, c3);
            }
            for (int r = 0; r < 8; r++) g_ph[r][512] = 0.0f;
        } else {
            for (int pi = 0; pi < nvp; pi++) {
                const int p = vpairs[pi], r0 = 2 * p;
                join2_single(g_aH[r0], NULL, g_aH[r0 + 1], NULL);
                g_fr[0] *= 1.0f / NFFT; g_fi[0] *= 1.0f / NFFT;
                for (int i = 1; i < NFFT / 2; i++) { g_fr[i] *= 2.0f / NFFT; g_fi[i] *= 2.0f / NFFT; }
                g_fr[NFFT / 2] *= 1.0f / NFFT; g_fi[NFFT / 2] *= 1.0f / NFFT;
                memset(g_fr + NFFT / 2 + 1, 0, (NFFT / 2 - 1) * sizeof(float));
                memset(g_fi + NFFT / 2 + 1, 0, (NFFT / 2 - 1) * sizeof(float));
                call_fftn(g_fr, g_fi);
                split2_buf(g_fr, g_fi, NULL, g_ph[r0], NULL, g_ph[r0 + 1]);
            }
        }
        /* Apply phase affine + learned residual below 4 kHz (SIMD vectorized!) */
        for (int pi = 0; pi < nvp; pi++) {
            const int p = vpairs[pi], r0 = 2 * p, nr = (r0 + 1 < n) ? 2 : 1;
            for (int r = r0; r < r0 + nr; r++) {
                int b = 0;
                for (; b + 4 <= KT_NPH; b += 4)
                    wasm_v128_store(g_ph[r] + b, wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(g_ph[r] + b), wasm_v128_load(g_pha + b)), wasm_v128_load(g_phb + b)), wasm_v128_load(g_rp[r] + b)));
                for (; b < KT_NPH; b++) g_ph[r][b] = g_ph[r][b] * g_pha[b] + g_phb[b] + g_rp[r][b];
                for (; b < ((KT_NPH + 3) & ~3); b++) g_ph[r][b] = g_ph[r][b] * g_pha[b] + g_phb[b];
                for (; b < NB; b += 4)
                    wasm_v128_store(g_ph[r] + b, wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(g_ph[r] + b), wasm_v128_load(g_pha + b)), wasm_v128_load(g_phb + b)));
            }
        }
    }

    /* 6. Source FFTs + Spectral Synthesis (4-wide SOA fft4 for chunks of 4 frames!) */
    int r = 0;
    static float tmp_fr[4][NFFT] __attribute__((aligned(16)));
    static float tmp_fi[4][NFFT] __attribute__((aligned(16)));
    for (; r + 4 <= n; r += 4) {
        const int pad = (NFFT - WIN) / 2;
        const int any_v4 = vflag[r] | vflag[r + 1] | vflag[r + 2] | vflag[r + 3];
        memset(g_f4i, 0, pad * sizeof(v128_t));
        memset(g_f4i + pad + WIN, 0, pad * sizeof(v128_t));
        for (int l = 0; l < 4; l++)
            fill_win_simd(r_sn, j0 + r + l, 1.0f / (32768.0f * 256.0f), tmp_fi[l]);
        for (int i = 0; i < WIN; i += 4) {
            transpose4x4_f32(wasm_v128_load(tmp_fi[0] + i), wasm_v128_load(tmp_fi[1] + i),
                             wasm_v128_load(tmp_fi[2] + i), wasm_v128_load(tmp_fi[3] + i),
                             &g_f4i[pad + i], &g_f4i[pad + i + 1], &g_f4i[pad + i + 2], &g_f4i[pad + i + 3]);
        }
        if (any_v4) {
            memset(g_f4r, 0, pad * sizeof(v128_t));
            memset(g_f4r + pad + WIN, 0, pad * sizeof(v128_t));
            for (int l = 0; l < 4; l++) {
                if (vflag[r + l]) fill_win_simd(r_sh, j0 + r + l, 2.0f / (SRC * 256.0f), tmp_fr[l]);
                else memset(tmp_fr[l], 0, WIN * sizeof(float));
            }
            for (int i = 0; i < WIN; i += 4) {
                transpose4x4_f32(wasm_v128_load(tmp_fr[0] + i), wasm_v128_load(tmp_fr[1] + i),
                                 wasm_v128_load(tmp_fr[2] + i), wasm_v128_load(tmp_fr[3] + i),
                                 &g_f4r[pad + i], &g_f4r[pad + i + 1], &g_f4r[pad + i + 2], &g_f4r[pad + i + 3]);
            }
        } else {
            memset(g_f4r, 0, NFFT * sizeof(v128_t));
        }
        call_fft4(g_f4r, g_f4i);
        /* Vectorized SOA split2 + 4x4 transpose directly into per-frame S[0..3] (only NB=513 bins!) */
        {
            static float S4[4][4][NB_PAD] __attribute__((aligned(16)));
            const v128_t half = wasm_f32x4_splat(0.5f), mhalf = wasm_f32x4_splat(-0.5f);
            for (int l = 0; l < 4; l++) {
                S4[l][0][0] = ((const float *)&g_f4r[0])[l];
                S4[l][1][0] = 0.0f;
                S4[l][2][0] = ((const float *)&g_f4i[0])[l];
                S4[l][3][0] = 0.0f;
                S4[l][0][512] = ((const float *)&g_f4r[512])[l];
                S4[l][1][512] = 0.0f;
                S4[l][2][512] = ((const float *)&g_f4i[512])[l];
                S4[l][3][512] = 0.0f;
            }
            if (any_v4) {
                for (int k = 1; k + 4 <= NB; k += 4) {
                    v128_t s0_0 = wasm_f32x4_mul(half,  wasm_f32x4_add(g_f4r[k],     g_f4r[NFFT - k]));
                    v128_t s0_1 = wasm_f32x4_mul(half,  wasm_f32x4_add(g_f4r[k + 1], g_f4r[NFFT - k - 1]));
                    v128_t s0_2 = wasm_f32x4_mul(half,  wasm_f32x4_add(g_f4r[k + 2], g_f4r[NFFT - k - 2]));
                    v128_t s0_3 = wasm_f32x4_mul(half,  wasm_f32x4_add(g_f4r[k + 3], g_f4r[NFFT - k - 3]));
                    v128_t s1_0 = wasm_f32x4_mul(half,  wasm_f32x4_sub(g_f4i[k],     g_f4i[NFFT - k]));
                    v128_t s1_1 = wasm_f32x4_mul(half,  wasm_f32x4_sub(g_f4i[k + 1], g_f4i[NFFT - k - 1]));
                    v128_t s1_2 = wasm_f32x4_mul(half,  wasm_f32x4_sub(g_f4i[k + 2], g_f4i[NFFT - k - 2]));
                    v128_t s1_3 = wasm_f32x4_mul(half,  wasm_f32x4_sub(g_f4i[k + 3], g_f4i[NFFT - k - 3]));
                    v128_t s2_0 = wasm_f32x4_mul(half,  wasm_f32x4_add(g_f4i[k],     g_f4i[NFFT - k]));
                    v128_t s2_1 = wasm_f32x4_mul(half,  wasm_f32x4_add(g_f4i[k + 1], g_f4i[NFFT - k - 1]));
                    v128_t s2_2 = wasm_f32x4_mul(half,  wasm_f32x4_add(g_f4i[k + 2], g_f4i[NFFT - k - 2]));
                    v128_t s2_3 = wasm_f32x4_mul(half,  wasm_f32x4_add(g_f4i[k + 3], g_f4i[NFFT - k - 3]));
                    v128_t s3_0 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(g_f4r[k],     g_f4r[NFFT - k]));
                    v128_t s3_1 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(g_f4r[k + 1], g_f4r[NFFT - k - 1]));
                    v128_t s3_2 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(g_f4r[k + 2], g_f4r[NFFT - k - 2]));
                    v128_t s3_3 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(g_f4r[k + 3], g_f4r[NFFT - k - 3]));
                    v128_t c0, c1, c2, c3;
                    transpose4x4_f32(s0_0, s0_1, s0_2, s0_3, &c0, &c1, &c2, &c3);
                    wasm_v128_store(S4[0][0] + k, c0); wasm_v128_store(S4[1][0] + k, c1);
                    wasm_v128_store(S4[2][0] + k, c2); wasm_v128_store(S4[3][0] + k, c3);
                    transpose4x4_f32(s1_0, s1_1, s1_2, s1_3, &c0, &c1, &c2, &c3);
                    wasm_v128_store(S4[0][1] + k, c0); wasm_v128_store(S4[1][1] + k, c1);
                    wasm_v128_store(S4[2][1] + k, c2); wasm_v128_store(S4[3][1] + k, c3);
                    transpose4x4_f32(s2_0, s2_1, s2_2, s2_3, &c0, &c1, &c2, &c3);
                    wasm_v128_store(S4[0][2] + k, c0); wasm_v128_store(S4[1][2] + k, c1);
                    wasm_v128_store(S4[2][2] + k, c2); wasm_v128_store(S4[3][2] + k, c3);
                    transpose4x4_f32(s3_0, s3_1, s3_2, s3_3, &c0, &c1, &c2, &c3);
                    wasm_v128_store(S4[0][3] + k, c0); wasm_v128_store(S4[1][3] + k, c1);
                    wasm_v128_store(S4[2][3] + k, c2); wasm_v128_store(S4[3][3] + k, c3);
                }
            } else {
                for (int k = 1; k + 4 <= NB; k += 4) {
                    v128_t s2_0 = wasm_f32x4_mul(half,  wasm_f32x4_add(g_f4i[k],     g_f4i[NFFT - k]));
                    v128_t s2_1 = wasm_f32x4_mul(half,  wasm_f32x4_add(g_f4i[k + 1], g_f4i[NFFT - k - 1]));
                    v128_t s2_2 = wasm_f32x4_mul(half,  wasm_f32x4_add(g_f4i[k + 2], g_f4i[NFFT - k - 2]));
                    v128_t s2_3 = wasm_f32x4_mul(half,  wasm_f32x4_add(g_f4i[k + 3], g_f4i[NFFT - k - 3]));
                    v128_t s3_0 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(g_f4r[k],     g_f4r[NFFT - k]));
                    v128_t s3_1 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(g_f4r[k + 1], g_f4r[NFFT - k - 1]));
                    v128_t s3_2 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(g_f4r[k + 2], g_f4r[NFFT - k - 2]));
                    v128_t s3_3 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(g_f4r[k + 3], g_f4r[NFFT - k - 3]));
                    v128_t c0, c1, c2, c3;
                    transpose4x4_f32(s2_0, s2_1, s2_2, s2_3, &c0, &c1, &c2, &c3);
                    wasm_v128_store(S4[0][2] + k, c0); wasm_v128_store(S4[1][2] + k, c1);
                    wasm_v128_store(S4[2][2] + k, c2); wasm_v128_store(S4[3][2] + k, c3);
                    transpose4x4_f32(s3_0, s3_1, s3_2, s3_3, &c0, &c1, &c2, &c3);
                    wasm_v128_store(S4[0][3] + k, c0); wasm_v128_store(S4[1][3] + k, c1);
                    wasm_v128_store(S4[2][3] + k, c2); wasm_v128_store(S4[3][3] + k, c3);
                }
            }
            for (int l = 0; l < 4; l++) {
                const int fr_idx = r + l;
                float *yr = g_Y[2 * fr_idx], *yi = g_Y[2 * fr_idx + 1];
#ifdef TTS_WAT_KERNELS
                if (!vflag[fr_idx]) wat_spectral_unvoiced(g_aN[fr_idx], S4[l][2], S4[l][3], yr, yi, NB);
                else wat_spectral_voiced(g_aN[fr_idx], g_aH[fr_idx], g_ph[fr_idx], S4[l][0], S4[l][1], S4[l][2], S4[l][3], yr, yi, g_sin, NB);
#else
                if (!vflag[fr_idx]) {
                    for (int b = 0; b < NB; b += 4) {
                        v128_t mn = f_exp4(wasm_v128_load(g_aN[fr_idx] + b));
                        wasm_v128_store(yr + b, wasm_f32x4_mul(mn, wasm_v128_load(S4[l][2] + b)));
                        wasm_v128_store(yi + b, wasm_f32x4_mul(mn, wasm_v128_load(S4[l][3] + b)));
                    }
                } else {
                    for (int b = 0; b < NB; b += 4) {
                        v128_t mn = f_exp4(wasm_v128_load(g_aN[fr_idx] + b));
                        v128_t mh = f_exp4(wasm_v128_load(g_aH[fr_idx] + b));
                        v128_t vs, vc;
                        f_sincos4_exact(wasm_v128_load(g_ph[fr_idx] + b), &vs, &vc);
                        vs = wasm_f32x4_mul(vs, mh); vc = wasm_f32x4_mul(vc, mh);
                        v128_t s0 = wasm_v128_load(S4[l][0] + b), s1 = wasm_v128_load(S4[l][1] + b);
                        v128_t re = wasm_f32x4_add(wasm_f32x4_mul(mn, wasm_v128_load(S4[l][2] + b)), wasm_f32x4_sub(wasm_f32x4_mul(vc, s0), wasm_f32x4_mul(vs, s1)));
                        v128_t im = wasm_f32x4_add(wasm_f32x4_mul(mn, wasm_v128_load(S4[l][3] + b)), wasm_f32x4_add(wasm_f32x4_mul(vc, s1), wasm_f32x4_mul(vs, s0)));
                        wasm_v128_store(yr + b, re);
                        wasm_v128_store(yi + b, im);
                    }
                }
#endif
            }
        }
    }
    for (; r < n; r++) {
        if (vflag[r]) fill_simd(r_sh, j0 + r, 2.0f / (SRC * 256.0f), g_fr);
        else memset(g_fr, 0, NFFT * sizeof(float));
        fill_simd(r_sn, j0 + r, 1.0f / (32768.0f * 256.0f), g_fi);
        call_fftn(g_fr, g_fi);
        split2_buf(g_fr, g_fi, g_S[0], g_S[1], g_S[2], g_S[3]);
        float *yr = g_Y[2 * r], *yi = g_Y[2 * r + 1];
#ifdef TTS_WAT_KERNELS
        if (!vflag[r]) wat_spectral_unvoiced(g_aN[r], g_S[2], g_S[3], yr, yi, NB);
        else wat_spectral_voiced(g_aN[r], g_aH[r], g_ph[r], g_S[0], g_S[1], g_S[2], g_S[3], yr, yi, g_sin, NB);
#else
        if (!vflag[r]) {
            for (int b = 0; b < NB; b += 4) {
                v128_t mn = f_exp4(wasm_v128_load(g_aN[r] + b));
                wasm_v128_store(yr + b, wasm_f32x4_mul(mn, wasm_v128_load(g_S[2] + b)));
                wasm_v128_store(yi + b, wasm_f32x4_mul(mn, wasm_v128_load(g_S[3] + b)));
            }
        } else {
            for (int b = 0; b < NB; b += 4) {
                v128_t mn = f_exp4(wasm_v128_load(g_aN[r] + b));
                v128_t mh = f_exp4(wasm_v128_load(g_aH[r] + b));
                v128_t vs, vc;
                f_sincos4_exact(wasm_v128_load(g_ph[r] + b), &vs, &vc);
                vs = wasm_f32x4_mul(vs, mh); vc = wasm_f32x4_mul(vc, mh);
                v128_t s0 = wasm_v128_load(g_S[0] + b), s1 = wasm_v128_load(g_S[1] + b);
                v128_t re = wasm_f32x4_add(wasm_f32x4_mul(mn, wasm_v128_load(g_S[2] + b)), wasm_f32x4_sub(wasm_f32x4_mul(vc, s0), wasm_f32x4_mul(vs, s1)));
                v128_t im = wasm_f32x4_add(wasm_f32x4_mul(mn, wasm_v128_load(g_S[3] + b)), wasm_f32x4_add(wasm_f32x4_mul(vc, s1), wasm_f32x4_mul(vs, s0)));
                wasm_v128_store(yr + b, re);
                wasm_v128_store(yi + b, im);
            }
        }
#endif
    }

    /* 7. Synthesis IFFTs + OLA + emit (4-wide SOA fft4 when npairs == 4!) */
    const v128_t vinvN = wasm_f32x4_splat(1.0f / NFFT);
    if (n == 8) {
        /* Branchless SIMD 4x4-transposed conjugate packing of 4 complex pairs! */
        g_f4r[0] = wasm_f32x4_make(g_Y[0][0], g_Y[4][0], g_Y[8][0], g_Y[12][0]);
        g_f4i[0] = wasm_f32x4_make(g_Y[2][0], g_Y[6][0], g_Y[10][0], g_Y[14][0]);
        for (int k = 1; k + 4 <= NB; k += 4) {
            v128_t ar0, ar1, ar2, ar3, ai0, ai1, ai2, ai3;
            v128_t br0, br1, br2, br3, bi0, bi1, bi2, bi3;
            transpose4x4_f32(wasm_v128_load(g_Y[0] + k), wasm_v128_load(g_Y[4] + k),
                             wasm_v128_load(g_Y[8] + k), wasm_v128_load(g_Y[12] + k), &ar0, &ar1, &ar2, &ar3);
            transpose4x4_f32(wasm_v128_load(g_Y[1] + k), wasm_v128_load(g_Y[5] + k),
                             wasm_v128_load(g_Y[9] + k), wasm_v128_load(g_Y[13] + k), &ai0, &ai1, &ai2, &ai3);
            transpose4x4_f32(wasm_v128_load(g_Y[2] + k), wasm_v128_load(g_Y[6] + k),
                             wasm_v128_load(g_Y[10] + k), wasm_v128_load(g_Y[14] + k), &br0, &br1, &br2, &br3);
            transpose4x4_f32(wasm_v128_load(g_Y[3] + k), wasm_v128_load(g_Y[7] + k),
                             wasm_v128_load(g_Y[11] + k), wasm_v128_load(g_Y[15] + k), &bi0, &bi1, &bi2, &bi3);
            g_f4r[k]     = wasm_f32x4_sub(ar0, bi0); g_f4r[NFFT - k]     = wasm_f32x4_add(ar0, bi0);
            g_f4i[k]     = wasm_f32x4_add(ai0, br0); g_f4i[NFFT - k]     = wasm_f32x4_sub(br0, ai0);
            g_f4r[k + 1] = wasm_f32x4_sub(ar1, bi1); g_f4r[NFFT - k - 1] = wasm_f32x4_add(ar1, bi1);
            g_f4i[k + 1] = wasm_f32x4_add(ai1, br1); g_f4i[NFFT - k - 1] = wasm_f32x4_sub(br1, ai1);
            g_f4r[k + 2] = wasm_f32x4_sub(ar2, bi2); g_f4r[NFFT - k - 2] = wasm_f32x4_add(ar2, bi2);
            g_f4i[k + 2] = wasm_f32x4_add(ai2, br2); g_f4i[NFFT - k - 2] = wasm_f32x4_sub(br2, ai2);
            g_f4r[k + 3] = wasm_f32x4_sub(ar3, bi3); g_f4r[NFFT - k - 3] = wasm_f32x4_add(ar3, bi3);
            g_f4i[k + 3] = wasm_f32x4_add(ai3, br3); g_f4i[NFFT - k - 3] = wasm_f32x4_sub(br3, ai3);
        }
        g_f4r[512] = wasm_f32x4_make(g_Y[0][512], g_Y[4][512], g_Y[8][512], g_Y[12][512]);
        g_f4i[512] = wasm_f32x4_make(g_Y[2][512], g_Y[6][512], g_Y[10][512], g_Y[14][512]);
        call_fft4(g_f4i, g_f4r); /* inverse: swapped args */
        const int off = (NFFT - WIN) / 2;
        for (int i = 0; i < WIN; i += 4) {
            v128_t c0, c1, c2, c3;
            transpose4x4_f32(g_f4r[off + i], g_f4r[off + i + 1], g_f4r[off + i + 2], g_f4r[off + i + 3], &c0, &c1, &c2, &c3);
            wasm_v128_store(tmp_fr[0] + i, c0); wasm_v128_store(tmp_fr[1] + i, c1);
            wasm_v128_store(tmp_fr[2] + i, c2); wasm_v128_store(tmp_fr[3] + i, c3);
            transpose4x4_f32(g_f4i[off + i], g_f4i[off + i + 1], g_f4i[off + i + 2], g_f4i[off + i + 3], &c0, &c1, &c2, &c3);
            wasm_v128_store(tmp_fi[0] + i, c0); wasm_v128_store(tmp_fi[1] + i, c1);
            wasm_v128_store(tmp_fi[2] + i, c2); wasm_v128_store(tmp_fi[3] + i, c3);
        }
        for (int p = 0; p < 4; p++) {
            for (int i = 0; i < WIN; i += 4)
                wasm_v128_store(g_ola + i, wasm_f32x4_add(wasm_v128_load(g_ola + i), wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(tmp_fr[p] + i), wasm_v128_load(g_win + i)), vinvN)));
            emit_frame(j0 + 2 * p);
            for (int i = 0; i < WIN; i += 4)
                wasm_v128_store(g_ola + i, wasm_f32x4_add(wasm_v128_load(g_ola + i), wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(tmp_fi[p] + i), wasm_v128_load(g_win + i)), vinvN)));
            emit_frame(j0 + 2 * p + 1);
        }
    } else {
        for (int p = 0; p < npairs; p++) {
            const int r0 = 2 * p, two = (r0 + 1 < n);
            if (!two) { memset(g_Y[2 * (r0 + 1)], 0, NB * sizeof(float)); memset(g_Y[2 * (r0 + 1) + 1], 0, NB * sizeof(float)); }
            join2_single(g_Y[2 * r0], g_Y[2 * r0 + 1], g_Y[2 * (r0 + 1)], g_Y[2 * (r0 + 1) + 1]);
            for (int sub = 0; sub < 1 + two; sub++) {
                const float *y = (sub ? g_fi : g_fr) + (NFFT - WIN) / 2;
                for (int i = 0; i < WIN; i += 4)
                    wasm_v128_store(g_ola + i, wasm_f32x4_add(wasm_v128_load(g_ola + i), wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(y + i), wasm_v128_load(g_win + i)), vinvN)));
                emit_frame(j0 + r0 + sub);
            }
        }
    }
    if (is_last) {
        emit_frame(j0 + n);
        emit_frame(j0 + n + 1);
    }
}

/* ---- Encoder ---- */
static int8_t g_enc[KT_MAX_TOK * KT_DP] __attribute__((aligned(16)));
static float g_es[KT_MAX_TOK] __attribute__((aligned(16)));

static void encode(const uint8_t *ids, int L, uint8_t *dur) {
    static float x[KW * KT_DP] __attribute__((aligned(16)));
    const int D = KT_DP;
    float mu[KT_DP] __attribute__((aligned(16)));
    memset(mu, 0, sizeof mu);
    int ask = 0, exc = 0, mark = -1;
    tts_run R = {g_hist, {0}, {0}};
    memset(g_hist, 0, sizeof g_hist);
    int in = 0, out = 0;

    for (int go = 0; go < 2; go++) {
        for (int i = 0; go ? out < L : i < L;) {
            const int m = go ? KT_F : 1;
            if (go) memset(x, 0, sizeof x);
            for (int k = 0; k < m; k++) {
                const int t = go ? in + k : i;
                if (t >= L) break;
                float *r = x + k * D;
                memcpy(r, g_emb[ids[t]], D * sizeof(float));
                if (t > mark || !t) {
                    mark = t;
                    while (mark < L - 1 && ids[mark] != ESP_PH_DOT && ids[mark] != ESP_PH_QUEST && ids[mark] != ESP_PH_EXCL) mark++;
                    ask = (ids[mark] == ESP_PH_QUEST);
                    exc = (ids[mark] == ESP_PH_EXCL);
                }
                const float a = ask ? kt_cxs[0] : 0.0f;
                const float b = exc ? kt_cxs[1] : 0.0f;
                const float n0 = t < 32 ? (1.0f - (float)t * 0.03125f) * kt_cxs[2] : 0.0f;
                const float n1 = L - 1 - t < 32 ? (1.0f - (float)(L - 1 - t) * 0.03125f) * kt_cxs[3] : 0.0f;
                const float n5 = ask && mark - t < 16 ? (1.0f - (float)(mark - t) * 0.0625f) * kt_cxs[5] : 0.0f;
                for (int c = 0; c < D; c++) r[c] += g_cx[5][c] * n5;
                for (int c = 0; c < D; c++) {
                    r[c] += g_cx[0][c] * a + g_cx[1][c] * b + g_cx[2][c] * n0 + g_cx[3][c] * n1;
                    if (go) r[c] += mu[c] * (g_cx[4][c] * kt_cxs[4]);
                    else mu[c] += r[c];
                }
            }
            if (!go) {
                i++;
                if (i == L) { const float invL = f_recip((float)L); for (int c = 0; c < D; c++) mu[c] *= invL; }
                continue;
            }
            in += m;
            const int n = push_stack(vl_enc_up, vl_enc_dn, vp_enc, vg_enc, kt_enc.n, &R, x, m, D, L);
            for (int j = 0; j < n && out < L; j++, out++) {
                const float *r = x + j * D;
                float ld[4] __attribute__((aligned(16)));
                lin_exec(&vl_dur, r, NULL, 1, D, ld, 4, 0, NULL);
                const int v = f_round(f_exp(ld[0]) - 1.0f);
                dur[out] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
                float a = 1e-20f;
                for (int c = 0; c < D; c++) { const float av = f_abs(r[c]); if (av > a) a = av; }
                g_es[out] = a * (1.0f / 127.0f);
                a = 127.0f * f_recip(a);
                for (int c = 0; c < D; c++) g_enc[out * D + c] = (int8_t)f_round(r[c] * a);
            }
        }
    }
}

static void questions(uint8_t *p, int n) {
    static const char T[] = "1\x1b\x2d\x18\0" "1\x1b\x25\x29\0" "1\x1b\x28\x18\x2b\0" "1\x1b\x09\x28\0" "1\x0e\x19\x32\0" "1\x0e\x09\x2c\0" "2\x1b\x25\x14\0" "3\x1d\x14\x0b\0" "3\x17\x15\x2c\0" "3\x0a\x2d\x18\0";
    int st = 1, wh = 0;
    for (int i = 0; i < n;) {
        const int v = p[i++];
        if (v == ESP_PH_DOT || v == ESP_PH_QUEST || v == ESP_PH_EXCL) {
            if (v == ESP_PH_QUEST && wh) p[i - 1] = ESP_PH_DOT;
            st = 1; wh = 0;
        } else if (v >= ESP_PH_COMMA && v < ESP_PH_QUEST) {
            st = 1; wh &= 1;
        } else if (v > ESP_PH_QUEST) {
            char w[8]; int k = 0;
            for (i--; i < n && p[i] > ESP_PH_QUEST; i++)
                if (p[i] != 48 && p[i] != 49 && k < 7) w[k++] = (char)p[i];
            if (!st) continue;
            w[k] = 0; st = 0;
            for (const char *t = T; *t; t += strlen(t) + 1) {
                const int m = (int)strlen(t + 1), c = *t - '0';
                if (memcmp(w, t + 1, (size_t)m) || !(k == m || (c < 3 && k == m + 1 && w[m] == (w[m - 1] == 24 ? 23 : 28)))) continue;
                if (c == 3) st = 1; else wh = c;
            }
        }
    }
}

/* ---- Streaming State Machine (Pull-based tile execution for duplex streaming + instant cancel) ---- */
static uint8_t  g_text_in[16384] __attribute__((aligned(16)));
static int16_t  g_pcm_out[8192]  __attribute__((aligned(16)));

#define TTS_MAX_IDS   4096
#define TTS_MAX_WORDS 1024

typedef struct {
    int32_t byte_start;
    int32_t byte_end;
    int32_t start_sample;
    int32_t end_sample;
} tts_word_timing;

typedef struct {
    int active;
    uint32_t seed;
    /* Piece-level state (text -> ids[TTS_MAX_IDS] -> <=256 token pieces) */
    uint8_t ids[TTS_MAX_IDS];
    uint16_t id_byte_start[TTS_MAX_IDS];
    uint16_t id_byte_end[TTS_MAX_IDS];
    tts_word_timing word_timings[TTS_MAX_WORDS];
    int word_count;
    int piece_sample_offset;
    int piece_total_samples;
    int piece_index;
    int total_ids, piece_a, piece_active;
    /* Frame-level state inside current piece */
    uint8_t dur[KT_MAX_TOK];
    float xa[KW * (KT_DP + 4)]             __attribute__((aligned(16)));
    float za[KW * MX(KT_DA, KT_DP + 4)]    __attribute__((aligned(16)));
    float xd[KW * KT_DD]                   __attribute__((aligned(16)));
    float f[(KW + 1) * NF]                 __attribute__((aligned(16)));
    float g[KW * NF]                       __attribute__((aligned(16)));
    float C[KW * KT_NC]                    __attribute__((aligned(16)));
    float qa[(KT_F / 2 + 3) * KT_DA]       __attribute__((aligned(16)));
    float lr[64];
    uint8_t vr[64];
    float job_C[(KW + 1) * KT_NC]          __attribute__((aligned(16)));
    int job_j, job_n;
    tts_run ra, rd;
    int T2, T, J, tok, r, in2, a_in, a_out, qn, d_in, d_out;
} tts_stream;

static tts_stream S;
static int g_initialized = 0;

static int start_next_piece(void) {
    while (S.piece_a < S.total_ids && S.ids[S.piece_a] == ESP_PH_SPACE) S.piece_a++;
    if (S.piece_a >= S.total_ids) { S.active = 0; S.piece_active = 0; return 0; }
    int e = S.total_ids;
    if (S.total_ids - S.piece_a > KT_MAX_TOK - 2) {
        e = S.piece_a + KT_MAX_TOK - 2;
        int f = 0, c = 0, s = 0;
        for (int i = S.piece_a + 20; i < e; i++) {
            if (S.ids[i] == ESP_PH_DOT || S.ids[i] == ESP_PH_QUEST || S.ids[i] == ESP_PH_EXCL) f = i + 1;
            if (S.ids[i] >= ESP_PH_COMMA && S.ids[i] <= ESP_PH_QUEST) c = i + 1;
            if (S.ids[i] == ESP_PH_SPACE) s = i + 1;
        }
        e = f ? f : c ? c : s ? s : e;
    }
    const int p_start = S.piece_a;
    uint8_t pc[KT_MAX_TOK];
    const int L = e - p_start + 2;
    pc[0] = 0;
    memcpy(pc + 1, S.ids + p_start, (size_t)(e - p_start));
    pc[L - 1] = 0;
    const uint32_t pseed = S.seed + (uint32_t)p_start;
    S.piece_a = e;

    encode(pc, L, S.dur);
    int T2 = 0;
    for (int i = 0; i < L; i++) T2 += S.dur[i];
    if (T2 < 8) return -2;

    /* Populate exact per-word 24 kHz sample timestamps from encoder durations (cold host pass).
     * Acoustic CTC durations lag true phonetic onset by ~4 half-rate frames (64 ms = 1536 samples);
     * subtracting that constant offset aligns predicted word bounds tightly with acoustic energy. */
    {
        const int base_sample = S.piece_sample_offset;
        const int ctc_lead = 4 * (2 * HOP); /* 1536 samples = 64 ms */
        int cum_t2 = S.dur[0];
        for (int k = 1; k < L - 1; k++) {
            const int tok_dur = S.dur[k];
            const int src_idx = p_start + (k - 1);
            const uint8_t ph = pc[k];
            const uint16_t bs = S.id_byte_start[src_idx];
            const uint16_t be = S.id_byte_end[src_idx];
            int s0 = base_sample + cum_t2 * (2 * HOP) - ctc_lead;
            int s1 = base_sample + (cum_t2 + tok_dur) * (2 * HOP) - ctc_lead;
            if (s0 < base_sample) s0 = base_sample;
            if (s1 < s0) s1 = s0;
            cum_t2 += tok_dur;

            if (ph <= ESP_PH_QUEST || bs == 0xFFFFu || be <= bs) continue;

            if (S.word_count > 0 &&
                S.word_timings[S.word_count - 1].byte_start == (int32_t)bs &&
                S.word_timings[S.word_count - 1].byte_end == (int32_t)be) {
                S.word_timings[S.word_count - 1].end_sample = s1;
            } else if (S.word_count < TTS_MAX_WORDS) {
                tts_word_timing *wt = &S.word_timings[S.word_count++];
                wt->byte_start = (int32_t)bs;
                wt->byte_end = (int32_t)be;
                wt->start_sample = s0;
                wt->end_sample = s1;
            }
        }
    }

    S.T2 = T2; S.T = 2 * T2; S.J = S.T + 1;
    S.piece_total_samples = S.piece_sample_offset + S.T * HOP;
    S.piece_sample_offset = S.piece_total_samples;
    S.piece_index++;
    memset(&S.ra, 0, sizeof S.ra); memset(&S.rd, 0, sizeof S.rd);
    S.ra.hist = g_hist;
    S.rd.hist = g_hist + KT_HISTA * KT_DA;
    memset(g_hist, 0, sizeof g_hist);
    memset(g_ola, 0, sizeof g_ola);
    memset(S.f, 0, sizeof S.f);
    memset(&Q, 0, sizeof Q);
    Q.rs = pseed ? pseed : 1u;
    Q.T = S.T;
    Q.n = S.T * HOP;
    Q.rest = is_mark(pc[L - 2]) ? KT_REST * HOP : 0;
    S.tok = S.r = S.in2 = S.a_in = S.a_out = S.qn = S.d_in = S.d_out = 0;
    S.job_j = 0; S.job_n = 0;
    S.piece_active = 1;
    return 1;
}

static int step_one_tile(void) {
    const int F2 = KT_F / 2;
    g_out_len = 0;
    while (S.active) {
        if (!S.piece_active) {
            int rc = start_next_piece();
            if (rc <= 0) return rc;
        }
        while (S.d_out < S.J) {
            int real = 0;
            for (; real < F2 && S.in2 + real < S.T2; real++) {
                float *u = S.xa + real * (KT_DP + 4);
                while (S.r >= S.dur[S.tok]) { S.tok++; S.r = 0; }
                const float ln = (float)S.dur[S.tok], rel = (float)S.r + 0.5f, q = f_recip(ln), s = g_es[S.tok];
                const int8_t *e = g_enc + S.tok * KT_DP;
                for (int c = 0; c < KT_DP; c++) u[c] = (float)e[c] * s;
                u[KT_DP] = rel * q;
                u[KT_DP + 1] = 1.0f - rel * q;
                u[KT_DP + 2] = f_log(ln) * (1.0f / 3.0f);
                u[KT_DP + 3] = rel < ln * 0.5f ? 1.0f : 0.0f;
                S.r++;
            }
            memset(S.za, 0, sizeof S.za);
            if (real) lin_exec(&vl_fin, S.xa, NULL, real, KT_DP + 4, S.za, KT_DA, 0, NULL);
            S.in2 += F2;
            int na = push_stack(vl_a_up, vl_a_dn, vp_a, vg_a, kt_a.n, &S.ra, S.za, F2, KT_DA, S.T2);
            if (na > S.T2 - S.a_in) na = S.T2 - S.a_in;
            if (na > 0) {
                float pv[4 * KW] __attribute__((aligned(16)));
                memcpy(S.qa + S.qn * KT_DA, S.za, (size_t)(na * KT_DA) * sizeof(float));
                lin_exec(&vl_pit, S.za, NULL, na, KT_DA, pv, 4, 0, NULL);
                for (int k = 0; k < 2 * na; k++) {
                    const int t = 2 * S.a_in + k;
                    S.lr[t & 63] = pv[2 * k];
                    S.vr[t & 63] = pv[2 * k + 1] > 0.0f;
                }
                S.a_in += na; S.qn += na;
            }
            na = (S.a_in == S.T2) ? S.qn : S.qn - 1;
            if (na > F2) na = F2;
            int nn = 0, rows = 0;
            for (int k = 0; k < 2 * na; k++) {
                const int t = 2 * S.a_out + k;
                float *v = S.f + (1 + nn) * NF, lf = S.lr[t & 63];
                const int on = S.vr[t & 63];
                nn++;
                if (on) {
                    static const uint8_t K5[5] = {1, 3, 4, 3, 1};
                    float a = 0.0f, b = 0.0f;
                    for (int q = -2; q <= 2; q++) {
                        if (t + q >= 0 && t + q < S.T && S.vr[(t + q) & 63]) {
                            a += (float)K5[q + 2] * S.lr[(t + q) & 63];
                            b += (float)K5[q + 2];
                        }
                    }
                    lf = a * f_recip(b);
                }
                hz[t & 255] = 200.0f * f_exp(lf * 0.693147182f);
                vu[t & 255] = (uint8_t)on;
                memcpy(v, S.qa + (k >> 1) * KT_DA, KT_DA * sizeof(float));
                v[KT_DA] = (k & 1) ? 1.0f : -1.0f;
                v[KT_DA + 1] = (float)on;
                for (int w = 0; w < KT_NW / 2; w++) {
                    float s = 0.0f, c = 0.0f;
                    if (on) f_sincos(lf * (float)(w + 1) * 1.57079633f, &s, &c);
                    v[KT_DA + 2 + w] = s;
                    v[KT_DA + 2 + KT_NW / 2 + w] = c;
                }
            }
            if (nn) {
                if (S.a_out == 0) memcpy(S.f, S.f + NF, NF * sizeof(float));
                S.a_out += na; S.qn -= na;
                memmove(S.qa, S.qa + na * KT_DA, (size_t)(S.qn * KT_DA) * sizeof(float));
                for (int k = 0; k < nn; k++, rows++)
                    for (int i = 0; i < NF; i++)
                        S.g[rows * NF + i] = 0.5f * (S.f[k * NF + i] + S.f[(k + 1) * NF + i]);
                memcpy(S.f, S.f + nn * NF, NF * sizeof(float));
                if (S.a_out == S.T2) { memcpy(S.g + rows * NF, S.f, NF * sizeof(float)); rows++; }
                lin_exec(&vl_cin, S.g, NULL, rows, NF, S.xd, KT_DD, 0, NULL);
            }
            S.d_in += rows;
            if (S.d_in >= S.J && rows < KT_F) {
                memset(S.xd + rows * KT_DD, 0, (size_t)((KT_F - rows) * KT_DD) * sizeof(float));
                rows = KT_F;
            }
            if (!rows) continue;
            int nd = push_stack(vl_d_up, vl_d_dn, vp_d, vg_d, kt_d.n, &S.rd, S.xd, rows, KT_DD, S.J);
            if (nd > S.J - S.d_out) nd = S.J - S.d_out;
            if (nd <= 0) continue;
            lin_exec(&vl_out, S.xd, NULL, nd, KT_DD, S.C, KT_NC, 0, NULL);

            memcpy(S.job_C + S.job_n * KT_NC, S.C, (size_t)(nd * KT_NC) * sizeof(float));
            S.job_n += nd;
            S.d_out += nd;
            const int is_last = (S.d_out == S.J);
            const int keep = is_last ? 0 : (S.job_n & 1);
            const int run_n = S.job_n - keep;
            if (run_n > 0) {
                synth_tile(S.job_j, S.job_C, run_n, is_last);
                S.job_j += run_n;
                if (keep) memcpy(S.job_C, S.job_C + run_n * KT_NC, KT_NC * sizeof(float));
                S.job_n = keep;
            }
            if (is_last) S.piece_active = 0;
            if (g_out_len > 0) return g_out_len;
        }
        S.piece_active = 0;
    }
    return 0;
}

/* ---- Exported WebAssembly API ---- */
#define EXPORT(name) __attribute__((export_name(#name)))

EXPORT(tts_init)
void tts_init(void) {
    if (g_initialized) return;
    unpack_all();
    init_math_tables();
    init_model_tables();
    g_initialized = 1;
}

EXPORT(tts_text_ptr)
uint8_t *tts_text_ptr(void) { return g_text_in; }

EXPORT(tts_pcm_ptr)
int16_t *tts_pcm_ptr(void) { return g_pcm_out; }

EXPORT(tts_word_count)
int tts_word_count(void) { return S.word_count; }

EXPORT(tts_word_timings_ptr)
const int32_t *tts_word_timings_ptr(void) { return &S.word_timings[0].byte_start; }

EXPORT(tts_total_samples)
int tts_total_samples(void) { return S.piece_total_samples; }

EXPORT(tts_piece_index)
int tts_piece_index(void) { return S.piece_index; }

EXPORT(tts_begin)
int tts_begin(int text_len, uint32_t seed) {
    tts_init();
    if (text_len <= 0 || text_len >= (int)sizeof g_text_in) return -1;
    g_text_in[text_len] = 0;
    int n = esp_g2p_text_to_ids_with_spans((const char *)g_text_in, S.ids, (int)sizeof S.ids, NULL,
                                           S.id_byte_start, S.id_byte_end);
    if (n < 3) { S.active = 0; S.word_count = 0; S.piece_total_samples = 0; return -1; }
    n--;
    if (n < TTS_MAX_IDS - 1 && !is_mark(S.ids[n - 1])) {
        S.id_byte_start[n] = 0xFFFFu;
        S.id_byte_end[n] = 0xFFFFu;
        S.ids[n++] = ESP_PH_DOT;
    }
    questions(S.ids, n);
    S.total_ids = n;
    S.piece_a = 1;
    S.piece_active = 0;
    S.word_count = 0;
    S.piece_sample_offset = 0;
    S.piece_total_samples = 0;
    S.piece_index = 0;
    S.seed = seed;
    S.active = 1;
    return 0;
}

EXPORT(tts_step)
int tts_step(void) {
    if (!S.active) return 0;
    g_out_hash_mode = 0;
    g_out_buf = g_pcm_out;
    g_out_cap = (int)(sizeof g_pcm_out / sizeof g_pcm_out[0]);
    return step_one_tile();
}

EXPORT(tts_cancel)
void tts_cancel(void) {
    S.active = 0;
    S.piece_active = 0;
}

EXPORT(tts_checksum)
uint32_t tts_checksum(int text_len, uint32_t seed, int *out_samples) {
    if (tts_begin(text_len, seed) < 0) { if (out_samples) *out_samples = 0; return 0; }
    g_out_hash_mode = 1;
    g_out_hash = 2166136261u;
    g_out_buf = NULL;
    g_out_cap = 0;
    int tot = 0;
    for (;;) {
        int n = step_one_tile();
        if (n <= 0) break;
        tot += n;
    }
    if (out_samples) *out_samples = tot;
    return g_out_hash;
}
