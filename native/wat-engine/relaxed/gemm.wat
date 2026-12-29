;; SPDX-License-Identifier: Apache-2.0
;; WASM SIMD TTS - Relaxed SIMD Panel-Packed 4x2 GEMM & Fused Up-Projection + Exact GELU
;; Uses `i32x4.relaxed_dot_i8x16_i7x16_add_s` (16 int8 MACs/instr) with strict <=13 v128
;; live-register budgets (zero XMM spills in V8 TurboFan).

;;@macro DOT4X2_RELAXED(w_off, is_init)
  ;;@repeat r = 0..3
    (local.set $vw (v128.load offset=${w_off + r * 16} align=16 (local.get $wp)))
    ;;@if is_init == 1
      (local.set $a${r}0 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx0) (local.get $vw) (v128.const i32x4 0 0 0 0)))
      (local.set $a${r}1 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx1) (local.get $vw) (v128.const i32x4 0 0 0 0)))
    ;;@else
      (local.set $a${r}0 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx0) (local.get $vw) (local.get $a${r}0)))
      (local.set $a${r}1 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx1) (local.get $vw) (local.get $a${r}1)))
    ;;@endif
  ;;@endrepeat
;;@endmacro

;; ============================================================================
;; 1. L1-Resident Panel-Packed Zero-Spill 4x2 GEMM (Relaxed SIMD)
;;    Outer loop over 4-output panels `o`, inner loop over frame pairs `j`:
;;    Each 640B..2.6KB weight panel stays 100% L1D-hot across all J frames.
;; ============================================================================
(func (export "gemm_4x2")
  (param $w_panel i32) (param $xq i32) (param $sx i32) (param $sumx i32)
  (param $sc i32) (param $bi i32) (param $Y i32)
  (param $opad i32) (param $J i32) (param $st i32) (param $ys i32) (param $wb i32)
  (local $j i32) (local $o i32) (local $ys4 i32) (local $opad4 i32) (local $panel_bytes i32)
  (local $wp_base i32) (local $wp i32) (local $x0 i32) (local $x1 i32)
  (local $x0e i32) (local $x0e4 i32)
  (local $y0 i32) (local $scp i32) (local $bip i32)
  (local $bx0 i32) (local $bx1 i32) (local $sx0 f32) (local $sx1 f32)
  (local $a00 v128) (local $a01 v128) (local $a10 v128) (local $a11 v128)
  (local $a20 v128) (local $a21 v128) (local $a30 v128) (local $a31 v128)
  (local $vx0 v128) (local $vx1 v128) (local $vw v128)

  (local.set $ys4 (i32.shl (local.get $ys) (i32.const 2)))
  (local.set $opad4 (i32.shl (local.get $opad) (i32.const 2)))
  (local.set $panel_bytes (i32.shl (local.get $st) (i32.const 2)))
  (local.set $wp_base (local.get $w_panel))
  (local.set $scp (local.get $sc))
  (local.set $bip (local.get $bi))
  (local.set $o (i32.const 0))

  (loop $o_loop
    (local.set $j (i32.const 0))
    (local.set $y0 (i32.add (local.get $Y) (local.get $o)))
    (block $j2_done
      (loop $j2_loop
        (br_if $j2_done (i32.gt_s (i32.add (local.get $j) (i32.const 2)) (local.get $J)))
        (local.set $sx0 (f32.load (i32.add (local.get $sx) (i32.shl (local.get $j) (i32.const 2)))))
        (local.set $sx1 (f32.load offset=4 (i32.add (local.get $sx) (i32.shl (local.get $j) (i32.const 2)))))
        (local.set $bx0 (i32.mul (local.get $wb) (i32.load (i32.add (local.get $sumx) (i32.shl (local.get $j) (i32.const 2))))))
        (local.set $bx1 (i32.mul (local.get $wb) (i32.load offset=4 (i32.add (local.get $sumx) (i32.shl (local.get $j) (i32.const 2))))))
        (local.set $x0 (i32.add (local.get $xq) (i32.mul (local.get $j) (local.get $st))))
        (local.set $x1 (i32.add (local.get $x0) (local.get $st)))
        (local.set $x0e (i32.add (local.get $x0) (local.get $st)))
        (local.set $x0e4 (i32.sub (local.get $x0e) (i32.const 64)))
        (local.set $wp (local.get $wp_base))
        (local.set $a00 (v128.const i32x4 0 0 0 0)) (local.set $a01 (v128.const i32x4 0 0 0 0))
        (local.set $a10 (v128.const i32x4 0 0 0 0)) (local.set $a11 (v128.const i32x4 0 0 0 0))
        (local.set $a20 (v128.const i32x4 0 0 0 0)) (local.set $a21 (v128.const i32x4 0 0 0 0))
        (local.set $a30 (v128.const i32x4 0 0 0 0)) (local.set $a31 (v128.const i32x4 0 0 0 0))

        (block $k4_done
          (loop $k4_loop
            (br_if $k4_done (i32.gt_u (local.get $x0) (local.get $x0e4)))
            ;;@repeat s = 0..3
              (local.set $vx0 (v128.load offset=${s * 16} align=16 (local.get $x0)))
              (local.set $vx1 (v128.load offset=${s * 16} align=16 (local.get $x1)))
              ;;@expand DOT4X2_RELAXED(${s * 64}, 0)
            ;;@endrepeat
            (local.set $x0 (i32.add (local.get $x0) (i32.const 64)))
            (local.set $x1 (i32.add (local.get $x1) (i32.const 64)))
            (local.set $wp (i32.add (local.get $wp) (i32.const 256)))
            (br $k4_loop)
          )
        )
        (block $kr_done
          (loop $kr_loop
            (br_if $kr_done (i32.ge_u (local.get $x0) (local.get $x0e)))
            (local.set $vx0 (v128.load offset=0 align=16 (local.get $x0)))
            (local.set $vx1 (v128.load offset=0 align=16 (local.get $x1)))
            ;;@expand DOT4X2_RELAXED(0, 0)
            (local.set $x0 (i32.add (local.get $x0) (i32.const 16)))
            (local.set $x1 (i32.add (local.get $x1) (i32.const 16)))
            (local.set $wp (i32.add (local.get $wp) (i32.const 64)))
            (br $kr_loop)
          )
        )

        ;;@expand HSUM4($a00, $a10, $a20, $a30)
        ;;@expand HSUM4($a01, $a11, $a21, $a31)

        (local.set $vw (v128.load align=16 (local.get $scp)))
        (local.set $vx0 (v128.load align=16 (local.get $bip)))
        (v128.store align=4 (local.get $y0)
          (f32x4.add
            (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a00) (i32x4.splat (local.get $bx0)))) (f32x4.mul (f32x4.splat (local.get $sx0)) (local.get $vw)))
            (local.get $vx0)))
        (v128.store align=4 (i32.add (local.get $y0) (local.get $ys4))
          (f32x4.add
            (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a01) (i32x4.splat (local.get $bx1)))) (f32x4.mul (f32x4.splat (local.get $sx1)) (local.get $vw)))
            (local.get $vx0)))

        (local.set $y0 (i32.add (local.get $y0) (i32.shl (local.get $ys4) (i32.const 1))))
        (local.set $j (i32.add (local.get $j) (i32.const 2)))
        (br $j2_loop)
      )
    )

    ;; Odd J tail (reuses same L1-hot panel)
    (if (i32.lt_s (local.get $j) (local.get $J))
      (then
        (local.set $sx0 (f32.load (i32.add (local.get $sx) (i32.shl (local.get $j) (i32.const 2)))))
        (local.set $bx0 (i32.mul (local.get $wb) (i32.load (i32.add (local.get $sumx) (i32.shl (local.get $j) (i32.const 2))))))
        (local.set $x0 (i32.add (local.get $xq) (i32.mul (local.get $j) (local.get $st))))
        (local.set $x0e (i32.add (local.get $x0) (local.get $st)))
        (local.set $wp (local.get $wp_base))
        (local.set $a00 (v128.const i32x4 0 0 0 0)) (local.set $a10 (v128.const i32x4 0 0 0 0))
        (local.set $a20 (v128.const i32x4 0 0 0 0)) (local.set $a30 (v128.const i32x4 0 0 0 0))
        (loop $k1_loop
          (local.set $vx0 (v128.load offset=0 align=16 (local.get $x0)))
          ;;@repeat r = 0..3
          (local.set $a${r}0 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx0) (v128.load offset=${r * 16} align=16 (local.get $wp)) (local.get $a${r}0)))
          ;;@endrepeat
          (local.set $x0 (i32.add (local.get $x0) (i32.const 16)))
          (local.set $wp (i32.add (local.get $wp) (i32.const 64)))
          (br_if $k1_loop (i32.lt_u (local.get $x0) (local.get $x0e)))
        )
        ;;@expand HSUM4($a00, $a10, $a20, $a30)
        (v128.store align=4 (local.get $y0)
          (f32x4.add
            (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a00) (i32x4.splat (local.get $bx0)))) (f32x4.mul (f32x4.splat (local.get $sx0)) (v128.load align=16 (local.get $scp))))
            (v128.load align=16 (local.get $bip))))
      )
    )

    (local.set $wp_base (i32.add (local.get $wp_base) (local.get $panel_bytes)))
    (local.set $scp (i32.add (local.get $scp) (i32.const 16)))
    (local.set $bip (i32.add (local.get $bip) (i32.const 16)))
    (local.set $o (i32.add (local.get $o) (i32.const 16)))
    (br_if $o_loop (i32.lt_u (local.get $o) (local.get $opad4)))
  )
)

;; ============================================================================
;; 2. Fused Zero-Spill 4x2 lin(up) -> exact branchless GELU -> per-frame absmax
;;    * Zero-branch completely unrolled K=160 fast path (decoder d_up)
;;    * Bit-exact f32x4.relaxed_madd(u, 64, 384) + interleaved GELU(u0)/(u1)
;; ============================================================================
(func (export "gemm_up_gelu_max")
  (param $w_panel i32) (param $xq i32) (param $sx i32) (param $sumx i32)
  (param $sc i32) (param $bi i32) (param $Y i32) (param $out_max i32)
  (param $gpair i32)
  (param $opad i32) (param $J i32) (param $st i32) (param $ys i32) (param $wb i32)
  (local $j i32) (local $o i32) (local $ys4 i32) (local $opad4 i32)
  (local $wp i32) (local $x0b i32) (local $x1b i32) (local $x0 i32) (local $x1 i32)
  (local $x0e i32) (local $x0e4 i32)
  (local $y0 i32) (local $y1 i32) (local $scp i32) (local $bip i32)
  (local $bx0 i32) (local $bx1 i32) (local $sx0 f32) (local $sx1 f32)
  (local $a00 v128) (local $a01 v128) (local $a10 v128) (local $a11 v128)
  (local $a20 v128) (local $a21 v128) (local $a30 v128) (local $a31 v128)
  (local $vx0 v128) (local $vx1 v128) (local $vw v128)
  (local $vm0 v128) (local $vm1 v128)

  (local.set $ys4 (i32.shl (local.get $ys) (i32.const 2)))
  (local.set $opad4 (i32.shl (local.get $opad) (i32.const 2)))
  (local.set $j (i32.const 0))

  (block $j2_done
    (loop $j2_loop
      (br_if $j2_done (i32.gt_s (i32.add (local.get $j) (i32.const 2)) (local.get $J)))
      (local.set $sx0 (f32.load (i32.add (local.get $sx) (i32.shl (local.get $j) (i32.const 2)))))
      (local.set $sx1 (f32.load offset=4 (i32.add (local.get $sx) (i32.shl (local.get $j) (i32.const 2)))))
      (local.set $bx0 (i32.mul (local.get $wb) (i32.load (i32.add (local.get $sumx) (i32.shl (local.get $j) (i32.const 2))))))
      (local.set $bx1 (i32.mul (local.get $wb) (i32.load offset=4 (i32.add (local.get $sumx) (i32.shl (local.get $j) (i32.const 2))))))
      (local.set $x0b (i32.add (local.get $xq) (i32.mul (local.get $j) (local.get $st))))
      (local.set $x1b (i32.add (local.get $x0b) (local.get $st)))
      (local.set $x0e (i32.add (local.get $x0b) (local.get $st)))
      (local.set $x0e4 (i32.sub (local.get $x0e) (i32.const 64)))
      (local.set $y0 (i32.add (local.get $Y) (i32.mul (local.get $j) (local.get $ys4))))
      (local.set $y1 (i32.add (local.get $y0) (local.get $ys4)))
      (local.set $vm0 (v128.const f32x4 1e-20 1e-20 1e-20 1e-20))
      (local.set $vm1 (v128.const f32x4 1e-20 1e-20 1e-20 1e-20))
      (local.set $wp (local.get $w_panel))
      (local.set $scp (local.get $sc))
      (local.set $bip (local.get $bi))
      (local.set $o (i32.const 0))

      (if (i32.eq (local.get $st) (i32.const 160))
        (then
          ;; Zero-branch completely unrolled K=160 fast path (10 x 16 bytes)
          (loop $o160_loop
            ;;@repeat s = 0..9
              (local.set $vx0 (v128.load offset=${s * 16} align=16 (local.get $x0b)))
              (local.set $vx1 (v128.load offset=${s * 16} align=16 (local.get $x1b)))
              ;;@if s == 0
                ;;@expand DOT4X2_RELAXED(0, 1)
              ;;@else
                ;;@expand DOT4X2_RELAXED(${s * 64}, 0)
              ;;@endif
            ;;@endrepeat
            (local.set $wp (i32.add (local.get $wp) (i32.const 640)))

            ;;@expand HSUM4($a00, $a10, $a20, $a30)
            ;;@expand HSUM4($a01, $a11, $a21, $a31)

            (local.set $vw (v128.load align=16 (local.get $scp)))
            (local.set $vx1 (v128.load align=16 (local.get $bip)))
            (local.set $a00 (f32x4.add (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a00) (i32x4.splat (local.get $bx0)))) (f32x4.mul (f32x4.splat (local.get $sx0)) (local.get $vw))) (local.get $vx1)))
            (local.set $a01 (f32x4.add (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a01) (i32x4.splat (local.get $bx1)))) (f32x4.mul (f32x4.splat (local.get $sx1)) (local.get $vw))) (local.get $vx1)))

            ;;@expand GELU4_PAIR_STORE_RELAXED()

            (local.set $scp (i32.add (local.get $scp) (i32.const 16)))
            (local.set $bip (i32.add (local.get $bip) (i32.const 16)))
            (local.set $o (i32.add (local.get $o) (i32.const 16)))
            (br_if $o160_loop (i32.lt_u (local.get $o) (local.get $opad4)))
          )
        )
        (else
          ;; General st path (e.g. K=128 in encoder / acoustic stack)
          (loop $o_loop
            (local.set $a00 (v128.const i32x4 0 0 0 0)) (local.set $a01 (v128.const i32x4 0 0 0 0))
            (local.set $a10 (v128.const i32x4 0 0 0 0)) (local.set $a11 (v128.const i32x4 0 0 0 0))
            (local.set $a20 (v128.const i32x4 0 0 0 0)) (local.set $a21 (v128.const i32x4 0 0 0 0))
            (local.set $a30 (v128.const i32x4 0 0 0 0)) (local.set $a31 (v128.const i32x4 0 0 0 0))
            (local.set $x0 (local.get $x0b))
            (local.set $x1 (local.get $x1b))
            (block $k4_done
              (loop $k4_loop
                (br_if $k4_done (i32.gt_u (local.get $x0) (local.get $x0e4)))
                ;;@repeat s = 0..3
                  (local.set $vx0 (v128.load offset=${s * 16} align=16 (local.get $x0)))
                  (local.set $vx1 (v128.load offset=${s * 16} align=16 (local.get $x1)))
                  ;;@expand DOT4X2_RELAXED(${s * 64}, 0)
                ;;@endrepeat
                (local.set $x0 (i32.add (local.get $x0) (i32.const 64)))
                (local.set $x1 (i32.add (local.get $x1) (i32.const 64)))
                (local.set $wp (i32.add (local.get $wp) (i32.const 256)))
                (br $k4_loop)
              )
            )
            (block $kr_done
              (loop $kr_loop
                (br_if $kr_done (i32.ge_u (local.get $x0) (local.get $x0e)))
                (local.set $vx0 (v128.load offset=0 align=16 (local.get $x0)))
                (local.set $vx1 (v128.load offset=0 align=16 (local.get $x1)))
                ;;@expand DOT4X2_RELAXED(0, 0)
                (local.set $x0 (i32.add (local.get $x0) (i32.const 16)))
                (local.set $x1 (i32.add (local.get $x1) (i32.const 16)))
                (local.set $wp (i32.add (local.get $wp) (i32.const 64)))
                (br $kr_loop)
              )
            )
            ;;@expand HSUM4($a00, $a10, $a20, $a30)
            ;;@expand HSUM4($a01, $a11, $a21, $a31)
            (local.set $vw (v128.load align=16 (local.get $scp)))
            (local.set $vx1 (v128.load align=16 (local.get $bip)))
            (local.set $a00 (f32x4.add (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a00) (i32x4.splat (local.get $bx0)))) (f32x4.mul (f32x4.splat (local.get $sx0)) (local.get $vw))) (local.get $vx1)))
            (local.set $a01 (f32x4.add (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a01) (i32x4.splat (local.get $bx1)))) (f32x4.mul (f32x4.splat (local.get $sx1)) (local.get $vw))) (local.get $vx1)))

            ;;@expand GELU4_PAIR_STORE_RELAXED()

            (local.set $scp (i32.add (local.get $scp) (i32.const 16)))
            (local.set $bip (i32.add (local.get $bip) (i32.const 16)))
            (local.set $o (i32.add (local.get $o) (i32.const 16)))
            (br_if $o_loop (i32.lt_u (local.get $o) (local.get $opad4)))
          )
        )
      )

      (f32.store (i32.add (local.get $out_max) (i32.shl (local.get $j) (i32.const 2))) (call $hmax_f32x4 (local.get $vm0)))
      (f32.store offset=4 (i32.add (local.get $out_max) (i32.shl (local.get $j) (i32.const 2))) (call $hmax_f32x4 (local.get $vm1)))
      (local.set $j (i32.add (local.get $j) (i32.const 2)))
      (br $j2_loop)
    )
  )

  ;; Odd J tail
  (if (i32.lt_s (local.get $j) (local.get $J))
    (then
      (local.set $sx0 (f32.load (i32.add (local.get $sx) (i32.shl (local.get $j) (i32.const 2)))))
      (local.set $bx0 (i32.mul (local.get $wb) (i32.load (i32.add (local.get $sumx) (i32.shl (local.get $j) (i32.const 2))))))
      (local.set $x0b (i32.add (local.get $xq) (i32.mul (local.get $j) (local.get $st))))
      (local.set $x0e (i32.add (local.get $x0b) (local.get $st)))
      (local.set $y0 (i32.add (local.get $Y) (i32.mul (local.get $j) (local.get $ys4))))
      (local.set $vm0 (v128.const f32x4 1e-20 1e-20 1e-20 1e-20))
      (local.set $wp (local.get $w_panel))
      (local.set $scp (local.get $sc))
      (local.set $bip (local.get $bi))
      (local.set $o (i32.const 0))
      (loop $o1_loop
        (local.set $a00 (v128.const i32x4 0 0 0 0)) (local.set $a10 (v128.const i32x4 0 0 0 0))
        (local.set $a20 (v128.const i32x4 0 0 0 0)) (local.set $a30 (v128.const i32x4 0 0 0 0))
        (local.set $x0 (local.get $x0b))
        (loop $k1_loop
          (local.set $vx0 (v128.load offset=0 align=16 (local.get $x0)))
          ;;@repeat r = 0..3
          (local.set $a${r}0 (i32x4.relaxed_dot_i8x16_i7x16_add_s (local.get $vx0) (v128.load offset=${r * 16} align=16 (local.get $wp)) (local.get $a${r}0)))
          ;;@endrepeat
          (local.set $x0 (i32.add (local.get $x0) (i32.const 16)))
          (local.set $wp (i32.add (local.get $wp) (i32.const 64)))
          (br_if $k1_loop (i32.lt_u (local.get $x0) (local.get $x0e)))
        )
        ;;@expand HSUM4($a00, $a10, $a20, $a30)
        (local.set $a00 (f32x4.add
          (f32x4.mul (f32x4.convert_i32x4_s (i32x4.sub (local.get $a00) (i32x4.splat (local.get $bx0)))) (f32x4.mul (f32x4.splat (local.get $sx0)) (v128.load align=16 (local.get $scp))))
          (v128.load align=16 (local.get $bip))))
        ;;@expand GELU4_RELAXED($a00, $a10, $a20, $a30, $vx0, $vx1, $vw, $gpair)
        (local.set $vm0 (f32x4.pmax (local.get $vm0) (f32x4.abs (local.get $a00))))
        (v128.store align=4 (i32.add (local.get $y0) (local.get $o)) (local.get $a00))
        (local.set $scp (i32.add (local.get $scp) (i32.const 16)))
        (local.set $bip (i32.add (local.get $bip) (i32.const 16)))
        (local.set $o (i32.add (local.get $o) (i32.const 16)))
        (br_if $o1_loop (i32.lt_u (local.get $o) (local.get $opad4)))
      )
      (f32.store (i32.add (local.get $out_max) (i32.shl (local.get $j) (i32.const 2))) (call $hmax_f32x4 (local.get $vm0)))
    )
  )
)
