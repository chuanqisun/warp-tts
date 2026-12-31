import { defineConfig } from "vitest/config";
import { resolve } from "node:path";

export default defineConfig({
  resolve: {
    alias: [
      { find: "warp-tts/engine", replacement: resolve(__dirname, "src/engine-entry.ts") },
      { find: "warp-tts/player", replacement: resolve(__dirname, "src/audio-player.ts") },
      { find: "warp-tts/worker", replacement: resolve(__dirname, "src/worker-client.ts") },
      { find: "warp-tts", replacement: resolve(__dirname, "src/index.ts") },
    ],
  },
});
