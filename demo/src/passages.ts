// SPDX-License-Identifier: Apache-2.0
// Curated editorial passages for real-time Intl.Segmenter word scrubbing

export interface DemoPassage {
  id: string;
  label: string;
  title: string;
  body: string;
}

export const PASSAGES: readonly DemoPassage[] = [
  {
    id: 'velox',
    label: 'WebAssembly SIMD',
    title: 'Lossless Real-Time Speech Scrubbing at 300× Real Time',
    body: `Hover over any word in this passage to start reading smoothly with full sentence prosody, then glide your cursor ahead to feel elastic scrubbing in action. Every sentence and word boundary is parsed with the native Intl.Segmenter API and synthesized by a hand-written WebAssembly Relaxed SIMD engine running completely inside your browser.

When your cursor glides one to four words ahead of the live voice, nothing gets chopped off. Instead, a pitch-preserving WSOLA time-scaler inside the AudioWorklet smoothly accelerates speech to catch up to your cursor while keeping vocal timbre completely natural, then eases right back to normal speed as soon as it meets you.

Sweep backward, leap across paragraphs, or click any word to jump instantaneously. Exact encoder word timestamps snap every jump to the quietest phonetic valley between words and blend over an eighteen millisecond equal-power crossfade, while the next sentence pre-warms silently in the background cache for zero millisecond handoffs.`,
  },
  {
    id: 'voyager',
    label: 'Spaceflight',
    title: 'Signals Across the Heliopause',
    body: `In nineteen seventy-seven, two robotic spacecraft departed Earth on a grand tour of the outer solar system. Armed with plutonium radioisotope generators and less memory than a modern wristwatch, they photographed volcanic moons around Jupiter, charted the braided rings of Saturn, and pressed outward into interstellar space.

Today, radio whispers traveling at the speed of light still take more than twenty-two hours to cross the dark gulf between Voyager One and the dish antennas of the Deep Space Network. Each faint carrier wave arrives with a fraction of a billionth of a watt, yet patient mathematics extracts clear telemetry from thermal noise.

Hover over any phrase to jump forward or backward through the story. Notice how questions rise naturally at the end: how far can an instrument endure beyond the edge of the sun's magnetic bubble?`,
  },
  {
    id: 'prosody',
    label: 'Prosody & Rhythm',
    title: 'Pacing, Punctuation, and Crisp Articulation',
    body: `Short words snap! Longer polysyllabic vocabulary—like synchronization, reverberation, and electroacoustics—stretches smoothly across syllables while preserving natural stress patterns.

Numbers and everyday phrases flow cleanly too: at 7:45 on Tuesday morning, three hundred forty-two engineers tested forty-eight kilohertz audio pipelines without a single dropped sample. Can a compact offline synthesizer sound clear, lively, and responsive? Hover back across the comma, pause at the colon, and listen to how punctuation shapes intonation in real time.`,
  },
];
