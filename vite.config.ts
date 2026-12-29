import { defineConfig } from 'vite';
import { resolve } from 'node:path';

export default defineConfig({
  build: {
    lib: {
      entry: resolve(__dirname, 'src/index.ts'),
      formats: ['es'],
      fileName: 'index',
    },
    assetsInlineLimit: 0,
    target: 'esnext',
    sourcemap: true,
  },
  worker: {
    format: 'es',
  },
});
