;; SPDX-License-Identifier: Apache-2.0
;; WASM SIMD TTS - Reusable Zero-Overhead Inline WAT Macros
;; Expanded at build time by scripts/wat-assemble.mjs so V8 TurboFan sees zero call
;; boundaries inside hot inner loops while source stays clean and DRY.

;; 4x4 transpose horizontal sum: reduces 4 partial accumulators (a0..a3) into a0 (clobbers a2)
;;@macro HSUM4(a0, a1, a2, a3)
(local.set ${a0} (i32x4.add
  (i8x16.shuffle 0 1 2 3 16 17 18 19 4 5 6 7 20 21 22 23 (local.get ${a0}) (local.get ${a1}))
  (i8x16.shuffle 8 9 10 11 24 25 26 27 12 13 14 15 28 29 30 31 (local.get ${a0}) (local.get ${a1}))))
(local.set ${a2} (i32x4.add
  (i8x16.shuffle 0 1 2 3 16 17 18 19 4 5 6 7 20 21 22 23 (local.get ${a2}) (local.get ${a3}))
  (i8x16.shuffle 8 9 10 11 24 25 26 27 12 13 14 15 28 29 30 31 (local.get ${a2}) (local.get ${a3}))))
(local.set ${a0} (i32x4.add
  (i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 (local.get ${a0}) (local.get ${a2}))
  (i8x16.shuffle 8 9 10 11 12 13 14 15 24 25 26 27 28 29 30 31 (local.get ${a0}) (local.get ${a2}))))
;;@endmacro

;; Paired 64-bit table lookup for 32-bit phase sine: out = s32_4(ph)
;; Uses SIMD address computation: (ph >> 22) * 4 + sin
;;@macro S32_4(ph, sin, idx, frac, p01, p23, a0, out)
(local.set ${idx} (i32x4.add (i32x4.shl (i32x4.shr_u (local.get ${ph}) (i32.const 22)) (i32.const 2)) (i32x4.splat (local.get ${sin}))))
(local.set ${frac} (f32x4.mul (f32x4.convert_i32x4_s (v128.and (local.get ${ph}) (v128.const i32x4 0x3FFFFF 0x3FFFFF 0x3FFFFF 0x3FFFFF)))
                              (v128.const f32x4 2.38418579e-7 2.38418579e-7 2.38418579e-7 2.38418579e-7)))
(local.set ${p01} (v128.load64_lane align=4 1 (i32x4.extract_lane 1 (local.get ${idx})) (v128.load64_zero align=4 (i32x4.extract_lane 0 (local.get ${idx})))))
(local.set ${p23} (v128.load64_lane align=4 1 (i32x4.extract_lane 3 (local.get ${idx})) (v128.load64_zero align=4 (i32x4.extract_lane 2 (local.get ${idx})))))
(local.set ${a0} (i8x16.shuffle 0 1 2 3 8 9 10 11 16 17 18 19 24 25 26 27 (local.get ${p01}) (local.get ${p23})))
(local.set ${out} (f32x4.add (local.get ${a0}) (f32x4.mul (f32x4.sub (i8x16.shuffle 4 5 6 7 12 13 14 15 20 21 22 23 28 29 30 31 (local.get ${p01}) (local.get ${p23})) (local.get ${a0})) (local.get ${frac}))))
;;@endmacro

;; Round 4 scaled floats to i32x4 via IEEE-754 magic 12582912.0 (round-to-nearest-even)
;;@macro QUANT_ROUND4(xp, byte_off, vinv, out)
(local.set ${out} (i32x4.sub
  (f32x4.add
    (f32x4.mul (v128.load offset=${byte_off} align=4 (i32.add (local.get ${xp}) (i32.shl (local.get $i) (i32.const 2)))) (local.get ${vinv}))
    (v128.const f32x4 12582912.0 12582912.0 12582912.0 12582912.0))
  (v128.const i32x4 0x4B400000 0x4B400000 0x4B400000 0x4B400000)))
;;@endmacro

;; Exact GELU gather + blend using Relaxed SIMD (relaxed_trunc + relaxed_laneselect)
;; Assumes `t = clamp(u*64 + 384, 0, 768)`, `ge_m = (u >= 6)`, `le_m = (u <= -6)`.
;;@macro GELU4_GATHER_RELAXED(u, t, ge_m, le_m, vx0, vx1, vw, gpair)
(local.set ${vx0} (i32x4.relaxed_trunc_f32x4_s (local.get ${t})))
(local.set ${t} (f32x4.sub (local.get ${t}) (f32x4.convert_i32x4_s (local.get ${vx0}))))
(local.set ${vx0} (i32x4.add (i32x4.shl (local.get ${vx0}) (i32.const 3)) (i32x4.splat (local.get ${gpair}))))
(local.set ${vw} (v128.load64_lane align=8 1 (i32x4.extract_lane 1 (local.get ${vx0})) (v128.load64_zero align=8 (i32x4.extract_lane 0 (local.get ${vx0})))))
(local.set ${vx1} (v128.load64_lane align=8 1 (i32x4.extract_lane 3 (local.get ${vx0})) (v128.load64_zero align=8 (i32x4.extract_lane 2 (local.get ${vx0})))))
(local.set ${u} (i32x4.relaxed_laneselect
  (local.get ${u})
  (v128.andnot
    (f32x4.add
      (i8x16.shuffle 0 1 2 3 8 9 10 11 16 17 18 19 24 25 26 27 (local.get ${vw}) (local.get ${vx1}))
      (f32x4.mul (local.get ${t}) (i8x16.shuffle 4 5 6 7 12 13 14 15 20 21 22 23 28 29 30 31 (local.get ${vw}) (local.get ${vx1}))))
    (local.get ${le_m}))
  (local.get ${ge_m})))
;;@endmacro

;; Exact GELU (Relaxed SIMD, single vector): bit-exact f32x4.relaxed_madd(u, 64, 384)
;;@macro GELU4_RELAXED(u, ge_m, le_m, t, vx0, vx1, vw, gpair)
(local.set ${ge_m} (f32x4.ge (local.get ${u}) (v128.const f32x4 6.0 6.0 6.0 6.0)))
(local.set ${le_m} (f32x4.le (local.get ${u}) (v128.const f32x4 -6.0 -6.0 -6.0 -6.0)))
(local.set ${t} (f32x4.pmin (f32x4.pmax (f32x4.relaxed_madd (local.get ${u}) (v128.const f32x4 64.0 64.0 64.0 64.0) (v128.const f32x4 384.0 384.0 384.0 384.0)) (v128.const f32x4 0.0 0.0 0.0 0.0)) (v128.const f32x4 768.0 768.0 768.0 768.0)))
;;@expand GELU4_GATHER_RELAXED(${u}, ${t}, ${ge_m}, ${le_m}, ${vx0}, ${vx1}, ${vw}, ${gpair})
;;@endmacro

;; Exact interleaved GELU pair (Relaxed SIMD) + absmax + store for y0/y1
;;@macro GELU4_PAIR_STORE_RELAXED()
(local.set $a10 (f32x4.ge (local.get $a00) (v128.const f32x4 6.0 6.0 6.0 6.0)))
(local.set $a11 (f32x4.ge (local.get $a01) (v128.const f32x4 6.0 6.0 6.0 6.0)))
(local.set $a20 (f32x4.le (local.get $a00) (v128.const f32x4 -6.0 -6.0 -6.0 -6.0)))
(local.set $a21 (f32x4.le (local.get $a01) (v128.const f32x4 -6.0 -6.0 -6.0 -6.0)))
(local.set $a30 (f32x4.pmin (f32x4.pmax (f32x4.relaxed_madd (local.get $a00) (v128.const f32x4 64.0 64.0 64.0 64.0) (v128.const f32x4 384.0 384.0 384.0 384.0)) (v128.const f32x4 0.0 0.0 0.0 0.0)) (v128.const f32x4 768.0 768.0 768.0 768.0)))
(local.set $a31 (f32x4.pmin (f32x4.pmax (f32x4.relaxed_madd (local.get $a01) (v128.const f32x4 64.0 64.0 64.0 64.0) (v128.const f32x4 384.0 384.0 384.0 384.0)) (v128.const f32x4 0.0 0.0 0.0 0.0)) (v128.const f32x4 768.0 768.0 768.0 768.0)))
;;@expand GELU4_GATHER_RELAXED($a00, $a30, $a10, $a20, $vx0, $vx1, $vw, $gpair)
(local.set $vm0 (f32x4.pmax (local.get $vm0) (f32x4.abs (local.get $a00))))
(v128.store align=4 (i32.add (local.get $y0) (local.get $o)) (local.get $a00))
;;@expand GELU4_GATHER_RELAXED($a01, $a31, $a11, $a21, $vx0, $vx1, $vw, $gpair)
(local.set $vm1 (f32x4.pmax (local.get $vm1) (f32x4.abs (local.get $a01))))
(v128.store align=4 (i32.add (local.get $y1) (local.get $o)) (local.get $a01))
;;@endmacro

;; Exact GELU (Standard SIMD128, single vector)
;;@macro GELU4_SIMD128(u, ge_m, le_m, t, vx0, vx1, vw, gpair)
(local.set ${ge_m} (f32x4.ge (local.get ${u}) (v128.const f32x4 6.0 6.0 6.0 6.0)))
(local.set ${le_m} (f32x4.le (local.get ${u}) (v128.const f32x4 -6.0 -6.0 -6.0 -6.0)))
(local.set ${t} (f32x4.mul
  (f32x4.add (f32x4.pmin (f32x4.pmax (local.get ${u}) (v128.const f32x4 -6.0 -6.0 -6.0 -6.0)) (v128.const f32x4 6.0 6.0 6.0 6.0))
             (v128.const f32x4 6.0 6.0 6.0 6.0))
  (v128.const f32x4 64.0 64.0 64.0 64.0)))
(local.set ${vx0} (i32x4.trunc_sat_f32x4_s (local.get ${t})))
(local.set ${t} (f32x4.sub (local.get ${t}) (f32x4.convert_i32x4_s (local.get ${vx0}))))
(local.set ${vx0} (i32x4.add (i32x4.shl (local.get ${vx0}) (i32.const 3)) (i32x4.splat (local.get ${gpair}))))
(local.set ${vw} (v128.load64_lane align=8 1 (i32x4.extract_lane 1 (local.get ${vx0})) (v128.load64_zero align=8 (i32x4.extract_lane 0 (local.get ${vx0})))))
(local.set ${vx1} (v128.load64_lane align=8 1 (i32x4.extract_lane 3 (local.get ${vx0})) (v128.load64_zero align=8 (i32x4.extract_lane 2 (local.get ${vx0})))))
(local.set ${u} (v128.bitselect
  (local.get ${u})
  (v128.andnot
    (f32x4.add
      (i8x16.shuffle 0 1 2 3 8 9 10 11 16 17 18 19 24 25 26 27 (local.get ${vw}) (local.get ${vx1}))
      (f32x4.mul (local.get ${t}) (i8x16.shuffle 4 5 6 7 12 13 14 15 20 21 22 23 28 29 30 31 (local.get ${vw}) (local.get ${vx1}))))
    (local.get ${le_m}))
  (local.get ${ge_m})))
;;@endmacro
