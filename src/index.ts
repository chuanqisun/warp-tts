// SPDX-License-Identifier: Apache-2.0
// Root barrel `warp-tts`: re-exports focused conflict-free subpaths (`engine`, `audio`, `worker`).

export * from "./engine-entry.js";
export * from "./audio.js";
export { WorkerSynthesizer, type WorkerSynthesizerOptions } from "./worker-client.js";
