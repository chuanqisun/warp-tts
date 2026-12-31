# Changelog

## Unreleased

- Fixed: Auto-resume iOS Safari `"interrupted"` `AudioContext` states in `Speaker.unlock()`, `enqueue()`, and `Timeline` seeks while guarding against `"closed"` contexts

## v0.2.0

- Changed: Unified the public API and subpaths (`./engine`, `./audio`, `./worker`, `./worker-host`) with `warp-stt` using conflict-free naming (`Synthesizer`, `WorkerSynthesizer`, `SynthesisSession`, `Speaker`, `Timeline`, `getTtsCapabilities`, `TTS_SAMPLE_RATE`, `SpeechWord`)
- Added: Zero-config static WASM bundling across Vite, Node, and `esm.sh`, plus shared-`AudioContext` worklet caching (`WeakSet`) and suspended-context recovery in `Speaker.enqueue()` and `Timeline` seeks
- Fixed: `WorkerSynthesizer` bundling (removed broken `/assets/worker-*.js` root path and inlined TypeScript fallback), worker leaks on init failure, and hanging streams after worker crashes

## v0.1.2

- Fixed: Audio session type issue with iOS

## v0.1.1

- Chore: Dependency updates

## v0.1.0

- Chore: Dependency updates

## v0.0.4

- Changed: Ported kanti tiny `v1.0.1`
- Changed: Simplified engine orchestration
- Fixed: Ring buffer overflow for long synthesis
- Fixed: Handling varying input rates

## v0.0.3

- Changed: Demo web page UI polish

## v0.0.2

- Changed: API refactor

## v0.0.1

- Added: Initial release
