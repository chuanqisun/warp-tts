import { defineConfig, type Plugin } from 'vite';
import { resolve, join } from 'node:path';
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync } from 'node:fs';

const WASM_DIR = resolve(__dirname, '../dist-wasm');

function veloxWasmPlugin(): Plugin {
  return {
    name: 'velox-wasm-assets',
    configureServer(server) {
      server.middlewares.use('/wasm/', (req, res, next) => {
        const clean = (req.url ?? '').split('?')[0].replace(/^\/+/, '');
        if (!clean || clean.includes('..') || !clean.endsWith('.wasm')) {
          next();
          return;
        }
        const filePath = join(WASM_DIR, clean);
        if (!existsSync(filePath)) {
          res.statusCode = 404;
          res.end('Not found');
          return;
        }
        res.setHeader('Content-Type', 'application/wasm');
        res.setHeader('Cache-Control', 'no-cache');
        res.end(readFileSync(filePath));
      });
    },
    closeBundle() {
      const outDir = resolve(__dirname, 'dist/wasm');
      mkdirSync(outDir, { recursive: true });
      for (const file of readdirSync(WASM_DIR)) {
        if (file.endsWith('.wasm')) {
          copyFileSync(join(WASM_DIR, file), join(outDir, file));
        }
      }
    },
  };
}

export default defineConfig({
  plugins: [veloxWasmPlugin()],
  resolve: {
    alias: {
      'velox-tts': resolve(__dirname, '../src/index.ts'),
    },
  },
  server: {
    fs: {
      allow: [resolve(__dirname, '..')],
    },
  },
  worker: {
    format: 'es',
  },
  build: {
    target: 'esnext',
    assetsInlineLimit: 0,
  },
});
