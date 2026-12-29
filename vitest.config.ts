import { defineConfig } from 'vitest/config';
import { resolve } from 'node:path';

export default defineConfig({
  resolve: {
    alias: {
      'warp-tts': resolve(__dirname, 'src/index.ts'),
    },
  },
});
