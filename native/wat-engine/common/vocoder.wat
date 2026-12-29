;; SPDX-License-Identifier: Apache-2.0
;; WASM SIMD TTS - Vocoder Spectral Synthesis & Voiced Source Excitation Kernels
;; Shared across Standard SIMD128 and Relaxed SIMD builds.

(func (export "spectral_unvoiced")
  (param $aN i32) (param $s2 i32) (param $s3 i32) (param $yr i32) (param $yi i32) (param $nb i32)
  (local $b i32) (local $end i32)
  (local $kf v128) (local $ki v128) (local $r v128) (local $p v128) (local $mn v128)
  (local.set $end (i32.shl (local.get $nb) (i32.const 2)))
  (local.set $b (i32.const 0))
  (loop $lp
    ;; Inlined f_exp4(aN[b])
    (local.set $kf (f32x4.mul (v128.load align=16 (i32.add (local.get $aN) (local.get $b))) (v128.const f32x4 1.44269504 1.44269504 1.44269504 1.44269504)))
    (local.set $ki (i32x4.sub (f32x4.add (local.get $kf) (v128.const f32x4 12582912.0 12582912.0 12582912.0 12582912.0)) (v128.const i32x4 0x4B400000 0x4B400000 0x4B400000 0x4B400000)))
    (local.set $r (f32x4.mul (f32x4.sub (local.get $kf) (f32x4.convert_i32x4_s (local.get $ki))) (v128.const f32x4 0.693147182 0.693147182 0.693147182 0.693147182)))
    (local.set $p (f32x4.add (v128.const f32x4 0.0416666679 0.0416666679 0.0416666679 0.0416666679) (f32x4.mul (local.get $r) (v128.const f32x4 0.00833333377 0.00833333377 0.00833333377 0.00833333377))))
    (local.set $p (f32x4.add (v128.const f32x4 0.166666672 0.166666672 0.166666672 0.166666672) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $p (f32x4.add (v128.const f32x4 0.5 0.5 0.5 0.5) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $p (f32x4.add (v128.const f32x4 1.0 1.0 1.0 1.0) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $p (f32x4.add (v128.const f32x4 1.0 1.0 1.0 1.0) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $mn (f32x4.mul (local.get $p) (i32x4.shl (i32x4.add (local.get $ki) (v128.const i32x4 127 127 127 127)) (i32.const 23))))
    (v128.store align=16 (i32.add (local.get $yr) (local.get $b)) (f32x4.mul (local.get $mn) (v128.load align=16 (i32.add (local.get $s2) (local.get $b)))))
    (v128.store align=16 (i32.add (local.get $yi) (local.get $b)) (f32x4.mul (local.get $mn) (v128.load align=16 (i32.add (local.get $s3) (local.get $b)))))
    (local.set $b (i32.add (local.get $b) (i32.const 16)))
    (br_if $lp (i32.lt_u (local.get $b) (local.get $end)))
  )
)

(func (export "spectral_voiced")
  (param $aN i32) (param $aH i32) (param $ph i32)
  (param $s0 i32) (param $s1 i32) (param $s2 i32) (param $s3 i32)
  (param $yr i32) (param $yi i32) (param $sin i32) (param $nb i32)
  (local $b i32) (local $end i32)
  (local $kf v128) (local $ki v128) (local $r v128) (local $p v128)
  (local $mn v128) (local $mh v128) (local $sh v128) (local $idx v128) (local $frac v128)
  (local $p01 v128) (local $p23 v128) (local $vs v128) (local $vc v128) (local $vs0 v128) (local $vs1 v128)
  (local.set $end (i32.shl (local.get $nb) (i32.const 2)))
  (local.set $b (i32.const 0))
  (loop $lp
    ;; Interleaved f_exp4(aN[b]) & f_exp4(aH[b]) -> mn, mh (2x ILP on Horner chain)
    (local.set $kf (f32x4.mul (v128.load align=16 (i32.add (local.get $aN) (local.get $b))) (v128.const f32x4 1.44269504 1.44269504 1.44269504 1.44269504)))
    (local.set $vs (f32x4.mul (v128.load align=16 (i32.add (local.get $aH) (local.get $b))) (v128.const f32x4 1.44269504 1.44269504 1.44269504 1.44269504)))
    (local.set $ki (i32x4.sub (f32x4.add (local.get $kf) (v128.const f32x4 12582912.0 12582912.0 12582912.0 12582912.0)) (v128.const i32x4 0x4B400000 0x4B400000 0x4B400000 0x4B400000)))
    (local.set $vc (i32x4.sub (f32x4.add (local.get $vs) (v128.const f32x4 12582912.0 12582912.0 12582912.0 12582912.0)) (v128.const i32x4 0x4B400000 0x4B400000 0x4B400000 0x4B400000)))
    (local.set $r  (f32x4.mul (f32x4.sub (local.get $kf) (f32x4.convert_i32x4_s (local.get $ki))) (v128.const f32x4 0.693147182 0.693147182 0.693147182 0.693147182)))
    (local.set $vs (f32x4.mul (f32x4.sub (local.get $vs) (f32x4.convert_i32x4_s (local.get $vc))) (v128.const f32x4 0.693147182 0.693147182 0.693147182 0.693147182)))
    (local.set $p  (f32x4.add (v128.const f32x4 0.0416666679 0.0416666679 0.0416666679 0.0416666679) (f32x4.mul (local.get $r)  (v128.const f32x4 0.00833333377 0.00833333377 0.00833333377 0.00833333377))))
    (local.set $mh (f32x4.add (v128.const f32x4 0.0416666679 0.0416666679 0.0416666679 0.0416666679) (f32x4.mul (local.get $vs) (v128.const f32x4 0.00833333377 0.00833333377 0.00833333377 0.00833333377))))
    (local.set $p  (f32x4.add (v128.const f32x4 0.166666672 0.166666672 0.166666672 0.166666672) (f32x4.mul (local.get $r)  (local.get $p))))
    (local.set $mh (f32x4.add (v128.const f32x4 0.166666672 0.166666672 0.166666672 0.166666672) (f32x4.mul (local.get $vs) (local.get $mh))))
    (local.set $p  (f32x4.add (v128.const f32x4 0.5 0.5 0.5 0.5) (f32x4.mul (local.get $r)  (local.get $p))))
    (local.set $mh (f32x4.add (v128.const f32x4 0.5 0.5 0.5 0.5) (f32x4.mul (local.get $vs) (local.get $mh))))
    (local.set $p  (f32x4.add (v128.const f32x4 1.0 1.0 1.0 1.0) (f32x4.mul (local.get $r)  (local.get $p))))
    (local.set $mh (f32x4.add (v128.const f32x4 1.0 1.0 1.0 1.0) (f32x4.mul (local.get $vs) (local.get $mh))))
    (local.set $p  (f32x4.add (v128.const f32x4 1.0 1.0 1.0 1.0) (f32x4.mul (local.get $r)  (local.get $p))))
    (local.set $mh (f32x4.add (v128.const f32x4 1.0 1.0 1.0 1.0) (f32x4.mul (local.get $vs) (local.get $mh))))
    (local.set $mn (f32x4.mul (local.get $p)  (i32x4.shl (i32x4.add (local.get $ki) (v128.const i32x4 127 127 127 127)) (i32.const 23))))
    (local.set $mh (f32x4.mul (local.get $mh) (i32x4.shl (i32x4.add (local.get $vc) (v128.const i32x4 127 127 127 127)) (i32.const 23))))

    ;; Phase -> 32-bit fixed-point angle, then paired-load sin & cos
    (local.set $sh (i32x4.shl (i32x4.sub
      (f32x4.add (f32x4.mul (v128.load align=16 (i32.add (local.get $ph) (local.get $b)))
                            (v128.const f32x4 10430.3784 10430.3784 10430.3784 10430.3784))
                 (v128.const f32x4 12582912.0 12582912.0 12582912.0 12582912.0))
      (v128.const i32x4 0x4B400000 0x4B400000 0x4B400000 0x4B400000)) (i32.const 16)))

    ;;@expand S32_4($sh, $sin, $idx, $frac, $p01, $p23, $vs0, $vs)
    (local.set $vs (f32x4.mul (local.get $vs) (local.get $mh)))

    (local.set $sh (i32x4.add (local.get $sh) (v128.const i32x4 0x40000000 0x40000000 0x40000000 0x40000000)))
    (local.set $idx (i32x4.add (i32x4.shl (i32x4.shr_u (local.get $sh) (i32.const 22)) (i32.const 2)) (i32x4.splat (local.get $sin))))
    (local.set $p01 (v128.load64_lane align=4 1 (i32x4.extract_lane 1 (local.get $idx)) (v128.load64_zero align=4 (i32x4.extract_lane 0 (local.get $idx)))))
    (local.set $p23 (v128.load64_lane align=4 1 (i32x4.extract_lane 3 (local.get $idx)) (v128.load64_zero align=4 (i32x4.extract_lane 2 (local.get $idx)))))
    (local.set $vs0 (i8x16.shuffle 0 1 2 3 8 9 10 11 16 17 18 19 24 25 26 27 (local.get $p01) (local.get $p23)))
    (local.set $vc (f32x4.mul (f32x4.add (local.get $vs0) (f32x4.mul (f32x4.sub (i8x16.shuffle 4 5 6 7 12 13 14 15 20 21 22 23 28 29 30 31 (local.get $p01) (local.get $p23)) (local.get $vs0)) (local.get $frac))) (local.get $mh)))

    (local.set $vs0 (v128.load align=16 (i32.add (local.get $s0) (local.get $b))))
    (local.set $vs1 (v128.load align=16 (i32.add (local.get $s1) (local.get $b))))
    (v128.store align=16 (i32.add (local.get $yr) (local.get $b))
      (f32x4.add (f32x4.mul (local.get $mn) (v128.load align=16 (i32.add (local.get $s2) (local.get $b))))
                 (f32x4.sub (f32x4.mul (local.get $vc) (local.get $vs0)) (f32x4.mul (local.get $vs) (local.get $vs1)))))
    (v128.store align=16 (i32.add (local.get $yi) (local.get $b))
      (f32x4.add (f32x4.mul (local.get $mn) (v128.load align=16 (i32.add (local.get $s3) (local.get $b))))
                 (f32x4.add (f32x4.mul (local.get $vc) (local.get $vs1)) (f32x4.mul (local.get $vs) (local.get $vs0)))))
    (local.set $b (i32.add (local.get $b) (i32.const 16)))
    (br_if $lp (i32.lt_u (local.get $b) (local.get $end)))
  )
)

;; SIMD Voiced Source Excitation Generator (4 samples/iter, paired s32_4 + 64-bit packed stores)
(func (export "source_hop_voiced")
  (param $r_sh i32) (param $r_sn i32) (param $hop i32) (param $sin i32)
  (param $ph_rs i32) (param $s i32) (param $s1 i32) (param $wi i32) (param $K i32)
  (param $rK f32) (param $f0 f32) (param $df f32) (param $u0 f32) (param $du f32)
  (result i32)
  (local $ph i32) (local $rs i32) (local $r0 i32) (local $r1 i32) (local $r2 i32) (local $r3 i32) (local $idx i32)
  (local $vK v128) (local $vK1 v128) (local $vKpair v128) (local $vrK v128)
  (local $vf0 v128) (local $vdf v128) (local $vu0 v128) (local $vdu v128)
  (local $vw v128) (local $dph v128) (local $vph v128) (local $vh v128)
  (local $p v128) (local $vidx v128) (local $frac v128) (local $p01 v128) (local $p23 v128) (local $a0 v128)
  (local $vd v128) (local $vs1 v128) (local $vs2 v128) (local $vy v128) (local $outi v128)

  (local.set $ph (i32.load offset=0 (local.get $ph_rs)))
  (local.set $rs (i32.load offset=4 (local.get $ph_rs)))
  (local.set $vK (i32x4.splat (local.get $K)))
  (local.set $vK1 (i32x4.splat (i32.add (local.get $K) (i32.const 1))))
  (local.set $vKpair (f32x4.splat (f32.convert_i32_s (i32.shr_s (i32.mul (local.get $K) (i32.add (local.get $K) (i32.const 1))) (i32.const 1)))))
  (local.set $vrK (f32x4.splat (local.get $rK)))
  (local.set $vf0 (f32x4.splat (local.get $f0)))
  (local.set $vdf (f32x4.splat (local.get $df)))
  (local.set $vu0 (f32x4.splat (local.get $u0)))
  (local.set $vdu (f32x4.splat (local.get $du)))

  (block $done
    (loop $lp
      (br_if $done (i32.gt_s (i32.add (local.get $s) (i32.const 4)) (local.get $s1)))
      (br_if $done (i32.gt_s (i32.add (local.get $wi) (i32.const 4)) (i32.const 192)))

      (local.set $vw (v128.load align=16 (i32.add (local.get $hop) (i32.shl (local.get $wi) (i32.const 2)))))
      (local.set $wi (i32.add (local.get $wi) (i32.const 4)))
      (if (i32.eq (local.get $wi) (i32.const 192)) (then (local.set $wi (i32.const 0))))

      ;; dph = round(max(40, f0 + df*w) * 2796.20264) << 6
      (local.set $dph (i32x4.shl (i32x4.sub
        (f32x4.add (f32x4.mul (f32x4.pmax (v128.const f32x4 40.0 40.0 40.0 40.0) (f32x4.add (local.get $vf0) (f32x4.mul (local.get $vdf) (local.get $vw))))
                              (v128.const f32x4 2796.20264 2796.20264 2796.20264 2796.20264))
                   (v128.const f32x4 12582912.0 12582912.0 12582912.0 12582912.0))
        (v128.const i32x4 0x4B400000 0x4B400000 0x4B400000 0x4B400000)) (i32.const 6)))

      ;; SIMD prefix sum of dph + splat(ph)
      (local.set $dph (i32x4.add (local.get $dph) (i8x16.shuffle 0 1 2 3 16 17 18 19 20 21 22 23 24 25 26 27 (v128.const i32x4 0 0 0 0) (local.get $dph))))
      (local.set $dph (i32x4.add (local.get $dph) (i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 (v128.const i32x4 0 0 0 0) (local.get $dph))))
      (local.set $vph (i32x4.add (i32x4.splat (local.get $ph)) (local.get $dph)))
      (local.set $ph (i32x4.extract_lane 3 (local.get $vph)))
      (local.set $vh (i32x4.shr_u (local.get $vph) (i32.const 1)))

      ;; Dirichlet kernel sines: vd = sin(h), vs1 = sin(h*K), vs2 = sin(h*(K+1))
      ;;@expand S32_4($vh, $sin, $vidx, $frac, $p01, $p23, $a0, $vd)
      (local.set $p (i32x4.mul (local.get $vh) (local.get $vK)))
      ;;@expand S32_4($p, $sin, $vidx, $frac, $p01, $p23, $a0, $vs1)
      (local.set $p (i32x4.mul (local.get $vh) (local.get $vK1)))
      ;;@expand S32_4($p, $sin, $vidx, $frac, $p01, $p23, $a0, $vs2)

      ;; Inlined f_recip4(vd)
      (local.set $vy (i32x4.sub (v128.const i32x4 0x7EF311C7 0x7EF311C7 0x7EF311C7 0x7EF311C7) (local.get $vd)))
      ;;@repeat nr = 0..2
      (local.set $vy (f32x4.mul (local.get $vy) (f32x4.sub (v128.const f32x4 2.0 2.0 2.0 2.0) (f32x4.mul (local.get $vd) (local.get $vy)))))
      ;;@endrepeat

      ;; va = bitselect(vs1*vs2*recip(vd), vph*1.46291804e-9*Kpair, vd > 1e-3)
      (local.set $a0 (v128.bitselect
        (f32x4.mul (f32x4.mul (local.get $vs1) (local.get $vs2)) (local.get $vy))
        (f32x4.mul (f32x4.mul (f32x4.convert_i32x4_s (local.get $vph)) (v128.const f32x4 1.46291804e-9 1.46291804e-9 1.46291804e-9 1.46291804e-9)) (local.get $vKpair))
        (f32x4.gt (local.get $vd) (v128.const f32x4 1e-3 1e-3 1e-3 1e-3))))

      ;; outi = round(va * (rK * (u0 + du*w)) * 0.5)
      (local.set $outi (i32x4.sub
        (f32x4.add
          (f32x4.mul
            (f32x4.mul (local.get $a0) (f32x4.mul (local.get $vrK) (f32x4.add (local.get $vu0) (f32x4.mul (local.get $vdu) (local.get $vw)))))
            (v128.const f32x4 0.5 0.5 0.5 0.5))
          (v128.const f32x4 12582912.0 12582912.0 12582912.0 12582912.0))
        (v128.const i32x4 0x4B400000 0x4B400000 0x4B400000 0x4B400000)))

      (local.set $idx (i32.and (local.get $s) (i32.const 4095)))
      (if (i32.le_s (i32.add (local.get $idx) (i32.const 4)) (i32.const 4096))
        (then
          (v128.store64_lane align=2 0 (i32.add (local.get $r_sh) (i32.shl (local.get $idx) (i32.const 1)))
            (i16x8.narrow_i32x4_s (local.get $outi) (local.get $outi)))
          (local.set $r0 (i32.add (i32.mul (local.get $rs) (i32.const 1664525)) (i32.const 1013904223)))
          (local.set $r1 (i32.add (i32.mul (local.get $r0) (i32.const 1664525)) (i32.const 1013904223)))
          (local.set $r2 (i32.add (i32.mul (local.get $r1) (i32.const 1664525)) (i32.const 1013904223)))
          (local.set $r3 (i32.add (i32.mul (local.get $r2) (i32.const 1664525)) (i32.const 1013904223)))
          (local.set $rs (local.get $r3))
          (i64.store align=2 (i32.add (local.get $r_sn) (i32.shl (local.get $idx) (i32.const 1)))
            (i64.or
              (i64.or
                (i64.extend_i32_u (i32.shr_u (local.get $r0) (i32.const 16)))
                (i64.shl (i64.extend_i32_u (i32.shr_u (local.get $r1) (i32.const 16))) (i64.const 16)))
              (i64.or
                (i64.shl (i64.extend_i32_u (i32.shr_u (local.get $r2) (i32.const 16))) (i64.const 32))
                (i64.shl (i64.extend_i32_u (i32.shr_u (local.get $r3) (i32.const 16))) (i64.const 48)))))
        )
        (else
          ;;@repeat lane = 0..3
          (i32.store16 (i32.add (local.get $r_sh) (i32.shl (i32.and (i32.add (local.get $s) (i32.const ${lane})) (i32.const 4095)) (i32.const 1))) (i32x4.extract_lane ${lane} (local.get $outi)))
          ;;@endrepeat
          ;;@repeat lane = 0..3
          (local.set $rs (i32.add (i32.mul (local.get $rs) (i32.const 1664525)) (i32.const 1013904223)))
          (i32.store16 (i32.add (local.get $r_sn) (i32.shl (i32.and (i32.add (local.get $s) (i32.const ${lane})) (i32.const 4095)) (i32.const 1))) (i32.shr_s (local.get $rs) (i32.const 16)))
          ;;@endrepeat
        )
      )
      (local.set $s (i32.add (local.get $s) (i32.const 4)))
      (br $lp)
    )
  )
  (i32.store offset=0 (local.get $ph_rs) (local.get $ph))
  (i32.store offset=4 (local.get $ph_rs) (local.get $rs))
  (local.get $s)
)
