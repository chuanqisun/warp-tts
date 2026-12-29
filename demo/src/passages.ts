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
    title: 'Scrubbing Neural Speech Without Friction',
    body: `Hover over any word to start speaking with natural sentence prosody, then glide forward or backward to scrub in real time. Every word and sentence boundary is parsed with the native Intl.Segmenter API and synthesized by a hand-written WebAssembly Relaxed SIMD engine running completely inside your browser.

Move a few words ahead and a pitch-preserving WSOLA time-scaler smoothly accelerates the voice to catch your cursor without chopping a single syllable. Sweep across multiple lines, or leap straight from the first word to the very last word: the entire passage pre-warms silently at three hundred times real time into one continuous audio timeline, so the playhead hyper-warps across every intervening sentence in under two hundred milliseconds and lands cleanly on your target word.

On mobile, tap any word to listen, swipe vertically to scroll freely, or slide horizontally—and hold briefly—to scrub across lines with zero scroll conflict.`,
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
