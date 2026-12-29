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
    title: 'Scrubbing Speech at Three Hundred Times Real Time',
    body: `Move your cursor across any word in this passage to hear neural speech synthesized directly inside your browser. Every single word boundary you touch is segmented with the native Intl.Segmenter API, streamed into a hand-written WebAssembly Relaxed SIMD engine, and piped out as twenty-four kilohertz audio through a lock-free AudioWorklet ring buffer.

Because synthesis runs over three hundred times faster than real time on modern hardware, the first audio tile arrives in roughly one millisecond. Glide smoothly across a sentence to read aloud in sequence, or dart back and forth between distant paragraphs to scrub speech like tape on a mixing console. When you jump to a new word, the previous utterance cancels between sixty-four millisecond tiles with a four millisecond click-free fade, so nothing ever queues up behind your cursor.

There is no cloud server, no network round-trip, and no heavyweight runtime. The entire neural acoustic model, grapheme-to-phoneme lexicon, and hand-tuned WebAssembly kernels fit in roughly two hundred sixty-seven kilobytes compressed over the wire.`,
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
