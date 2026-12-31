import { defineConfig } from "vitest/config";
import { resolve } from "node:path";

export default defineConfig({
  resolve: {
    alias: [
      { find: "warp-tts/engine", replacement: resolve(import.meta.dirname, "src/engine-entry.ts") },
      { find: "warp-tts/player", replacement: resolve(import.meta.dirname, "src/audio-player.ts") },
      { find: "warp-tts/worker", replacement: resolve(import.meta.dirname, "src/worker-client.ts") },
      { find: "warp-tts", replacement: resolve(import.meta.dirname, "src/index.ts") },
    ],
  },
});
