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

function resolveBase(): string {
  const raw = process.env.VITE_BASE?.trim();
  if (!raw || raw === '/') return '/';
  if (raw === './') return './';
  const trimmed = raw.replace(/^\/+|\/+$/g, '');
  return trimmed ? `/${trimmed}/` : '/';
}

const BASE_PATH = resolveBase();

function buttonSoundsPlugin(): Plugin {
  let middlewareBase = '/';
  let buildOutDir = resolve(__dirname, 'dist');

  return {
    name: 'button-sounds-assets',
    configResolved(config) {
      middlewareBase = config.base === './' ? '/' : config.base;
      buildOutDir = resolve(config.root, config.build.outDir);
    },
    configureServer(server) {
      server.middlewares.use(`${middlewareBase}sounds/btn/`, (req, res, next) => {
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
      if (!existsSync(BUTTON_SOUNDS_DIR)) {
        throw new Error(`Missing button-sounds assets directory: ${BUTTON_SOUNDS_DIR}`);
      }
      const outDir = resolve(buildOutDir, 'sounds/btn');
      mkdirSync(outDir, { recursive: true });
      for (const file of CURATED_SOUNDS) {
        const src = join(BUTTON_SOUNDS_DIR, file);
        if (!existsSync(src)) {
          throw new Error(`Missing curated button sound asset: ${src}`);
        }
        copyFileSync(src, join(outDir, file));
      }
    },
  };
}

function wasmAssetsPlugin(): Plugin {
  let middlewareBase = '/';
  let buildOutDir = resolve(__dirname, 'dist');

  return {
    name: 'wasm-assets',
    configResolved(config) {
      middlewareBase = config.base === './' ? '/' : config.base;
      buildOutDir = resolve(config.root, config.build.outDir);
    },
    configureServer(server) {
      server.middlewares.use(`${middlewareBase}wasm/`, (req, res, next) => {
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
      if (!existsSync(WASM_DIR)) {
        throw new Error(`Missing WASM assets directory: ${WASM_DIR}`);
      }
      const wasmFiles = readdirSync(WASM_DIR).filter((file) => file.endsWith('.wasm'));
      if (wasmFiles.length === 0) {
        throw new Error(`No .wasm files found in ${WASM_DIR}`);
      }
      const outDir = resolve(buildOutDir, 'wasm');
      mkdirSync(outDir, { recursive: true });
      for (const file of wasmFiles) {
        copyFileSync(join(WASM_DIR, file), join(outDir, file));
      }
    },
  };
}

export default defineConfig({
  base: BASE_PATH,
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
