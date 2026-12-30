import { resolve } from 'node:path';
import { defineConfig, transformWithEsbuild, type Plugin } from 'vite';

/** Minify the inline AudioWorklet processor source string during production builds. */
function minifyWorkletPlugin(): Plugin {
  return {
    name: 'minify-worklet-code',
    enforce: 'pre',
    apply: 'build',
    async transform(code, id) {
      if (!id.endsWith('worklet-processor.ts')) return null;
      const match = code.match(/export const PCM_WORKLET_CODE(?::\s*string)?\s*=\s*\/\* js \*\/\s*`([\s\S]*?)`;/);
      if (!match) return null;
      const body = match[1].replace(/\$\{PCM_WORKLET_NAME\}/g, 'warp-pcm-processor');
      const min = await transformWithEsbuild(body, 'worklet.js', {
        loader: 'js',
        minify: true,
        target: 'es2022',
      });
      return {
        code:
          `export const PCM_WORKLET_NAME = 'warp-pcm-processor';\n` +
          `export const PCM_WORKLET_CODE = ${JSON.stringify(min.code.trim())};\n`,
        map: { mappings: '' },
      };
    },
  };
}

export default defineConfig({
  plugins: [minifyWorkletPlugin()],
  build: {
    lib: {
      entry: {
        index: resolve(__dirname, 'src/index.ts'),
        engine: resolve(__dirname, 'src/engine-entry.ts'),
        player: resolve(__dirname, 'src/audio-player.ts'),
        'worker-client': resolve(__dirname, 'src/worker-client.ts'),
      },
      formats: ['es'],
    },
    assetsInlineLimit: 0,
    target: 'esnext',
    sourcemap: true,
  },
  worker: {
    format: 'es',
  },
});
