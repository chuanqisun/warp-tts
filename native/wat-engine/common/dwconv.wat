;; SPDX-License-Identifier: Apache-2.0
;; WASM SIMD TTS - Fused Transposed Depthwise Conv + Exact LayerNorm + Affine + Absmax
;; Shared across Standard SIMD128 and Relaxed SIMD builds.
;; Features specialized zero-branch k=7 unroll with fused exact-order mean reduction.

(func (export "dwconv_norm_affine")
  (param $x_base i32) (param $w_raw i32) (param $ts i32) (param $g i32) (param $bi i32)
  (param $t_out i32) (param $out_max i32)
  (param $J i32) (param $D i32) (param $k i32) (param $dD i32)
  (local $j i32) (local $i i32) (local $n i32) (local $D4 i32) (local $dD4 i32)
  (local $tp i32) (local $rp i32) (local $rpn i32) (local $wpn i32)
  (local $r1 i32) (local $r2 i32) (local $r3 i32) (local $r4 i32) (local $r5 i32) (local $r6 i32)
  (local $p i32) (local $wp i32)
  (local $rD f32) (local $mu f32) (local $vv f32)
  (local $v v128) (local $inv v128) (local $vm v128)

  (local.set $D4 (i32.shl (local.get $D) (i32.const 2)))
  (local.set $dD4 (i32.shl (local.get $dD) (i32.const 2)))
  (local.set $rD (call $f_recip (f32.convert_i32_s (local.get $D))))
  (local.set $j (i32.const 0))

  (block $j_done
    (loop $j_loop
      (br_if $j_done (i32.ge_s (local.get $j) (local.get $J)))
      (local.set $tp (i32.add (local.get $t_out) (i32.mul (local.get $j) (local.get $D4))))
      (local.set $rp (i32.add (local.get $x_base) (i32.mul (local.get $j) (local.get $D4))))

      (local.set $mu (f32.const 0.0))
      (if (i32.eq (local.get $k) (i32.const 7))
        (then
          ;; Specialized fully unrolled k=7 path (all decoder blocks) with fused exact-order mean
          (local.set $r1 (i32.add (local.get $rp) (local.get $dD4)))
          (local.set $r2 (i32.add (local.get $r1) (local.get $dD4)))
          (local.set $r3 (i32.add (local.get $r2) (local.get $dD4)))
          (local.set $r4 (i32.add (local.get $r3) (local.get $dD4)))
          (local.set $r5 (i32.add (local.get $r4) (local.get $dD4)))
          (local.set $r6 (i32.add (local.get $r5) (local.get $dD4)))
          (local.set $i (i32.const 0))
          (loop $c7_loop
            (local.set $wp (i32.add (local.get $w_raw) (local.get $i)))
            (local.set $v (f32x4.mul (v128.load offset=0    align=16 (local.get $wp)) (v128.load align=16 (i32.add (local.get $rp) (local.get $i)))))
            (local.set $v (f32x4.add (local.get $v) (f32x4.mul (v128.load offset=640  align=16 (local.get $wp)) (v128.load align=16 (i32.add (local.get $r1) (local.get $i))))))
            (local.set $v (f32x4.add (local.get $v) (f32x4.mul (v128.load offset=1280 align=16 (local.get $wp)) (v128.load align=16 (i32.add (local.get $r2) (local.get $i))))))
            (local.set $v (f32x4.add (local.get $v) (f32x4.mul (v128.load offset=1920 align=16 (local.get $wp)) (v128.load align=16 (i32.add (local.get $r3) (local.get $i))))))
            (local.set $v (f32x4.add (local.get $v) (f32x4.mul (v128.load offset=2560 align=16 (local.get $wp)) (v128.load align=16 (i32.add (local.get $r4) (local.get $i))))))
            (local.set $v (f32x4.add (local.get $v) (f32x4.mul (v128.load offset=3200 align=16 (local.get $wp)) (v128.load align=16 (i32.add (local.get $r5) (local.get $i))))))
            (local.set $v (f32x4.add (local.get $v) (f32x4.mul (v128.load offset=3840 align=16 (local.get $wp)) (v128.load align=16 (i32.add (local.get $r6) (local.get $i))))))
            (local.set $v (f32x4.mul (local.get $v) (v128.load align=16 (i32.add (local.get $ts) (local.get $i)))))
            (v128.store align=16 (i32.add (local.get $tp) (local.get $i)) (local.get $v))
            ;;@repeat lane = 0..3
            (local.set $mu (f32.add (local.get $mu) (f32x4.extract_lane ${lane} (local.get $v))))
            ;;@endrepeat
            (local.set $i (i32.add (local.get $i) (i32.const 16)))
            (br_if $c7_loop (i32.lt_u (local.get $i) (local.get $D4)))
          )
        )
        (else
          (local.set $i (i32.const 0))
          (loop $c_loop
            (local.set $v (f32x4.mul
              (v128.load align=16 (i32.add (local.get $w_raw) (local.get $i)))
              (v128.load align=16 (i32.add (local.get $rp) (local.get $i)))))
            (local.set $n (i32.const 1))
            (local.set $rpn (i32.add (local.get $rp) (local.get $dD4)))
            (local.set $wpn (i32.add (local.get $w_raw) (i32.const 640)))
            (loop $k_loop
              (local.set $v (f32x4.add (local.get $v)
                (f32x4.mul
                  (v128.load align=16 (i32.add (local.get $wpn) (local.get $i)))
                  (v128.load align=16 (i32.add (local.get $rpn) (local.get $i))))))
              (local.set $rpn (i32.add (local.get $rpn) (local.get $dD4)))
              (local.set $wpn (i32.add (local.get $wpn) (i32.const 640)))
              (local.set $n (i32.add (local.get $n) (i32.const 1)))
              (br_if $k_loop (i32.lt_s (local.get $n) (local.get $k)))
            )
            (local.set $v (f32x4.mul (local.get $v) (v128.load align=16 (i32.add (local.get $ts) (local.get $i)))))
            (v128.store align=16 (i32.add (local.get $tp) (local.get $i)) (local.get $v))
            ;;@repeat lane = 0..3
            (local.set $mu (f32.add (local.get $mu) (f32x4.extract_lane ${lane} (local.get $v))))
            ;;@endrepeat
            (local.set $i (i32.add (local.get $i) (i32.const 16)))
            (br_if $c_loop (i32.lt_u (local.get $i) (local.get $D4)))
          )
        )
      )
      (local.set $mu (f32.mul (local.get $mu) (local.get $rD)))

      ;; SIMD subtract mean + square with exact left-to-right variance reduction
      (local.set $inv (f32x4.splat (local.get $mu)))
      (local.set $vv (f32.const 0.0))
      (local.set $i (i32.const 0))
      (loop $var_loop
        (local.set $p (i32.add (local.get $tp) (local.get $i)))
        (local.set $v (f32x4.sub (v128.load align=16 (local.get $p)) (local.get $inv)))
        (v128.store align=16 (local.get $p) (local.get $v))
        (local.set $v (f32x4.mul (local.get $v) (local.get $v)))
        ;;@repeat lane = 0..3
        (local.set $vv (f32.add (local.get $vv) (f32x4.extract_lane ${lane} (local.get $v))))
        ;;@endrepeat
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br_if $var_loop (i32.lt_u (local.get $i) (local.get $D4)))
      )

      (local.set $inv (f32x4.splat (call $f_rsqrt (f32.add (f32.mul (local.get $vv) (local.get $rD)) (f32.const 1e-6)))))
      (local.set $vm (v128.const f32x4 1e-20 1e-20 1e-20 1e-20))
      (local.set $i (i32.const 0))
      (loop $af_loop
        (local.set $v (f32x4.add
          (f32x4.mul
            (f32x4.mul (v128.load align=16 (i32.add (local.get $tp) (local.get $i))) (local.get $inv))
            (v128.load align=16 (i32.add (local.get $g) (local.get $i))))
          (v128.load align=16 (i32.add (local.get $bi) (local.get $i)))))
        (local.set $vm (f32x4.pmax (local.get $vm) (f32x4.abs (local.get $v))))
        (v128.store align=16 (i32.add (local.get $tp) (local.get $i)) (local.get $v))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br_if $af_loop (i32.lt_u (local.get $i) (local.get $D4)))
      )
      (f32.store (i32.add (local.get $out_max) (i32.shl (local.get $j) (i32.const 2))) (call $hmax_f32x4 (local.get $vm)))
      (local.set $j (i32.add (local.get $j) (i32.const 1)))
      (br $j_loop)
    )
  )
)
