;; SPDX-License-Identifier: Apache-2.0
;; WASM SIMD TTS - Vectorized int8 Quantization + Row Sum (Relaxed SIMD path)

(func (export "quant")
  (param $X i32) (param $known_max i32) (param $xq i32) (param $sx i32) (param $sumx i32)
  (param $J i32) (param $n i32) (param $xs i32) (param $st i32)
  (local $j i32) (local $i i32) (local $xp i32) (local $qp i32) (local $xs4 i32) (local $sx_sum i32) (local $qi i32)
  (local $m f32) (local $inv f32) (local $a f32)
  (local $vm v128) (local $vinv v128) (local $vsum v128)
  (local $i0 v128) (local $i1 v128) (local $i2 v128) (local $i3 v128)

  (local.set $xs4 (i32.shl (local.get $xs) (i32.const 2)))
  (local.set $j (i32.const 0))

  (block $j_done
    (loop $j_loop
      (br_if $j_done (i32.ge_s (local.get $j) (local.get $J)))
      (local.set $xp (i32.add (local.get $X) (i32.mul (local.get $j) (local.get $xs4))))
      (local.set $qp (i32.add (local.get $xq) (i32.mul (local.get $j) (local.get $st))))
      (if (local.get $known_max)
        (then
          (local.set $m (f32.load (i32.add (local.get $known_max) (i32.shl (local.get $j) (i32.const 2)))))
          (if (f32.lt (local.get $m) (f32.const 1e-20)) (then (local.set $m (f32.const 1e-20))))
        )
        (else
          (local.set $vm (v128.const f32x4 1e-20 1e-20 1e-20 1e-20))
          (local.set $i (i32.const 0))
          (block $m4_done
            (loop $m4_loop
              (br_if $m4_done (i32.gt_s (i32.add (local.get $i) (i32.const 4)) (local.get $n)))
              (local.set $vm (f32x4.pmax (local.get $vm) (f32x4.abs (v128.load align=4 (i32.add (local.get $xp) (i32.shl (local.get $i) (i32.const 2)))))))
              (local.set $i (i32.add (local.get $i) (i32.const 4)))
              (br $m4_loop)
            )
          )
          (local.set $m (call $hmax_f32x4 (local.get $vm)))
          (block $mt_done
            (loop $mt_loop
              (br_if $mt_done (i32.ge_s (local.get $i) (local.get $n)))
              (local.set $a (f32.abs (f32.load (i32.add (local.get $xp) (i32.shl (local.get $i) (i32.const 2))))))
              (if (f32.gt (local.get $a) (local.get $m)) (then (local.set $m (local.get $a))))
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br $mt_loop)
            )
          )
        )
      )
      (local.set $inv (f32.mul (f32.const 127.0) (call $f_recip (local.get $m))))
      (local.set $vinv (f32x4.splat (local.get $inv)))
      (f32.store (i32.add (local.get $sx) (i32.shl (local.get $j) (i32.const 2))) (f32.mul (local.get $m) (f32.const 0.007874015748031496)))

      (local.set $vsum (v128.const i32x4 0 0 0 0))
      (local.set $i (i32.const 0))
      (block $q16_done
        (loop $q16_loop
          (br_if $q16_done (i32.gt_s (i32.add (local.get $i) (i32.const 16)) (local.get $n)))
          ;;@repeat q = 0..3
          ;;@expand QUANT_ROUND4($xp, ${q * 16}, $vinv, $i${q})
          ;;@endrepeat
          (local.set $vsum (i32x4.add (local.get $vsum) (i32x4.add (i32x4.add (local.get $i0) (local.get $i1)) (i32x4.add (local.get $i2) (local.get $i3)))))
          (v128.store align=16 (i32.add (local.get $qp) (local.get $i))
            (i8x16.narrow_i16x8_s (i16x8.narrow_i32x4_s (local.get $i0) (local.get $i1))
                                  (i16x8.narrow_i32x4_s (local.get $i2) (local.get $i3))))
          (local.set $i (i32.add (local.get $i) (i32.const 16)))
          (br $q16_loop)
        )
      )
      (local.set $sx_sum (call $hsum_i32x4 (local.get $vsum)))
      (block $qt_done
        (loop $qt_loop
          (br_if $qt_done (i32.ge_s (local.get $i) (local.get $n)))
          (local.set $qi (i32.extend8_s (i32.reinterpret_f32 (f32.add (f32.mul (f32.load (i32.add (local.get $xp) (i32.shl (local.get $i) (i32.const 2)))) (local.get $inv)) (f32.const 12582912.0)))))
          (i32.store8 (i32.add (local.get $qp) (local.get $i)) (local.get $qi))
          (local.set $sx_sum (i32.add (local.get $sx_sum) (local.get $qi)))
          (local.set $i (i32.add (local.get $i) (i32.const 1)))
          (br $qt_loop)
        )
      )
      (block $zp_done
        (loop $zp_loop
          (br_if $zp_done (i32.ge_s (local.get $i) (local.get $st)))
          (i32.store8 (i32.add (local.get $qp) (local.get $i)) (i32.const 0))
          (local.set $i (i32.add (local.get $i) (i32.const 1)))
          (br $zp_loop)
        )
      )
      (i32.store (i32.add (local.get $sumx) (i32.shl (local.get $j) (i32.const 2))) (local.get $sx_sum))
      (local.set $j (i32.add (local.get $j) (i32.const 1)))
      (br $j_loop)
    )
  )
)
