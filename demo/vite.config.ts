import { defineConfig, type Plugin } from 'vite';
import { resolve, join } from 'node:path';
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync } from 'node:fs';

const WASM_DIR = resolve(__dirname, '../dist-wasm');
const BUTTON_SOUNDS_DIR = resolve(__dirname, 'node_modules/button-sounds/assets');

const CURATED_SOUNDS = [
  'hi75-knob.mp3',
  'guitar-toggle-on.mp3',
  'guitar-toggle-off.mp3',
  'raddy-medium.mp3',
  'kvm-switch.mp3',
  'camera-latch.mp3',
  'lock-open.mp3',
  'lock-closed.mp3',
  'hi75-soft.mp3',
  'hi75-space.mp3',
] as const;

function buttonSoundsPlugin(): Plugin {
  return {
    name: 'button-sounds-assets',
    configureServer(server) {
      server.middlewares.use('/sounds/btn/', (req, res, next) => {
        const clean = (req.url ?? '').split('?')[0].replace(/^\/+/, '');
        if (!clean || clean.includes('..') || !clean.endsWith('.mp3')) {
          next();
          return;
        }
        const filePath = join(BUTTON_SOUNDS_DIR, clean);
        if (!existsSync(filePath)) {
          res.statusCode = 404;
          res.end('Not found');
          return;
        }
        res.setHeader('Content-Type', 'audio/mpeg');
        res.setHeader('Cache-Control', 'public, max-age=3600');
        res.end(readFileSync(filePath));
      });
    },
    closeBundle() {
      if (!existsSync(BUTTON_SOUNDS_DIR)) return;
      const outDir = resolve(__dirname, 'dist/sounds/btn');
      mkdirSync(outDir, { recursive: true });
      for (const file of CURATED_SOUNDS) {
        const src = join(BUTTON_SOUNDS_DIR, file);
        if (existsSync(src)) {
          copyFileSync(src, join(outDir, file));
        }
      }
    },
  };
}

function wasmAssetsPlugin(): Plugin {
  return {
    name: 'wasm-assets',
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
  plugins: [wasmAssetsPlugin(), buttonSoundsPlugin()],
  resolve: {
    alias: {
      'warp-tts': resolve(__dirname, '../src/index.ts'),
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
