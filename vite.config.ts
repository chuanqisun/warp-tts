import { resolve } from "node:path";
import { defineConfig, minify, type Plugin } from "vite";

/** Minify the inline AudioWorklet processor source string during production builds. */
function minifyWorkletPlugin(): Plugin {
  return {
    name: "minify-worklet-code",
    enforce: "pre",
    apply: "build",
    async transform(code, id) {
      if (!id.endsWith("worklet-processor.ts")) return null;
      const match = code.match(/export const PCM_WORKLET_CODE(?::\s*string)?\s*=\s*\/\* js \*\/\s*`([\s\S]*?)`;/);
      if (!match) return null;
      const body = match[1].replace(/\$\{PCM_WORKLET_NAME\}/g, "warp-pcm-processor");
      const min = await minify("worklet.js", body, { compress: true, mangle: true });
      if (min.errors.length > 0) {
        throw new Error(min.errors.map((e) => e.message).join("\n"));
      }
      return {
        code: `export const PCM_WORKLET_NAME = 'warp-pcm-processor';\n` + `export const PCM_WORKLET_CODE = ${JSON.stringify(min.code.trim())};\n`,
        map: { mappings: "" },
      };
    },
  };
}

export default defineConfig({
  plugins: [minifyWorkletPlugin()],
  build: {
    lib: {
      entry: {
        index: resolve(import.meta.dirname, "src/index.ts"),
        engine: resolve(import.meta.dirname, "src/engine-entry.ts"),
        player: resolve(import.meta.dirname, "src/audio-player.ts"),
        "worker-client": resolve(import.meta.dirname, "src/worker-client.ts"),
      },
      formats: ["es"],
    },
    assetsInlineLimit: 0,
    target: "esnext",
    sourcemap: true,
  },
  worker: {
    format: "es",
  },
});
