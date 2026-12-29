// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Unit tests for the zero-overhead WAT module & macro assembler

import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
// @ts-expect-error ESM build script without d.ts
import { assembleWat } from '../scripts/wat-assemble.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');

describe('WAT zero-overhead module & macro assembler', () => {
  it('assembles relaxed.wat and simd128.wat cleanly with all directives expanded', () => {
    for (const entry of ['native/wat-engine/relaxed.wat', 'native/wat-engine/simd128.wat']) {
      const out: string = assembleWat(resolve(ROOT, entry));
      expect(out).toContain('(module');
      expect(out).toContain('(export "gemm_4x2")');
      expect(out).toContain('(export "gemm_up_gelu_max")');
      expect(out).toContain('(export "quant")');
      expect(out).toContain('(export "dwconv_norm_affine")');
      expect(out).toContain('(export "fftn")');
      expect(out).toContain('(export "fft4")');
      expect(out).toContain('(export "spectral_unvoiced")');
      expect(out).toContain('(export "spectral_voiced")');
      expect(out).toContain('(export "source_hop_voiced")');
      // Zero leftover macro directives or unexpanded template expressions
      expect(out).not.toMatch(/;;@(?:include|macro|endmacro|expand|repeat|endrepeat|if|else|endif)\b/);
      expect(out).not.toMatch(/\$\{[^}]+\}/);
    }
  });

  it('expands nested repeats, conditionals, arithmetic offsets, and detects circular includes', () => {
    const dir = mkdtempSync(join(tmpdir(), 'velox-wat-asm-'));
    try {
      writeFileSync(
        join(dir, 'macros.wat'),
        [
          ';;@macro STEP(base, init)',
          '  ;;@repeat r = 0..1',
          '    ;;@if init == 1',
          '      (init_${r} offset=${base + r * 16})',
          '    ;;@else',
          '      (acc_${r} offset=${base + r * 16})',
          '    ;;@endif',
          '  ;;@endrepeat',
          ';;@endmacro',
        ].join('\n'),
      );
      writeFileSync(
        join(dir, 'main.wat'),
        [
          ';;@include "macros.wat"',
          ';;@repeat s = 0..1',
          '  ;;@if s == 0',
          '    ;;@expand STEP(${s * 64}, 1)',
          '  ;;@else',
          '    ;;@expand STEP(${s * 64}, 0)',
          '  ;;@endif',
          ';;@endrepeat',
        ].join('\n'),
      );

      const expanded: string = assembleWat(join(dir, 'main.wat'));
      expect(expanded).toContain('(init_0 offset=0)');
      expect(expanded).toContain('(init_1 offset=16)');
      expect(expanded).toContain('(acc_0 offset=64)');
      expect(expanded).toContain('(acc_1 offset=80)');

      // Verify cycle detection
      writeFileSync(join(dir, 'a.wat'), ';;@include "b.wat"\n');
      writeFileSync(join(dir, 'b.wat'), ';;@include "a.wat"\n');
      expect(() => assembleWat(join(dir, 'a.wat'))).toThrow(/circular include/i);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
