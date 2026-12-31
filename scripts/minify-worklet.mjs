// SPDX-License-Identifier: Apache-2.0
// Post-tsc pass: minify only the inline PCM_WORKLET_CODE JS string in dist/worklet-processor.js
// while preserving clean, bundler-transparent ESM modules and static asset URLs.

import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { minify } from "vite";

const file = resolve(import.meta.dirname, "../dist/worklet-processor.js");
const mod = await import(pathToFileURL(file).href);
const min = await minify("worklet.js", mod.PCM_WORKLET_CODE, { compress: true, mangle: true });
if (min.errors.length > 0) {
  throw new Error(min.errors.map((e) => e.message).join("\n"));
}
writeFileSync(
  file,
  `export const PCM_WORKLET_NAME = ${JSON.stringify(mod.PCM_WORKLET_NAME)};\nexport const PCM_WORKLET_CODE = ${JSON.stringify(min.code.trim())};\n`,
);
