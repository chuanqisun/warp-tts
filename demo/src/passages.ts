// SPDX-License-Identifier: Apache-2.0
// Editorial passages highlighting real-time neural speech synthesis, prosody, and scrubbable audio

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
    title: 'Real-Time Scrubbable Neural Speech',
    body: `Traditionally, neural text-to-speech behaves like a batch renderer: send text away, wait for an audio file, and listen strictly from start to finish. When speech synthesis crosses three hundred times real time inside a local WebAssembly SIMD engine, audio stops feeling like a static recording and becomes a live, scrubbable medium.

The entire acoustic model fits in roughly two hundred sixty kilobytes compressed—combining a compact English grapheme-to-phoneme lexicon, four-bit quantized ConvNeXt layers, and a harmonic-plus-noise spectral vocoder running at twenty-four kilohertz. Every phoneme duration predicted by the encoder maps directly onto exact sample offsets along a continuous acoustic timeline, preserving natural sentence coarticulation while keeping every word instantly addressable.

Because synthesis runs completely offline with sub-millisecond time to first audio, voice can accelerate cleanly through intervening words, skim across lines while preserving vocal pitch, or leap across an entire document without network latency or server compute.`,
  },
  {
    id: 'voyager',
    label: 'Spaceflight',
    title: 'Signals Across the Heliopause',
    body: `In nineteen seventy-seven, two robotic spacecraft departed Earth on a grand tour of the outer solar system. Armed with plutonium radioisotope generators and less memory than a modern wristwatch, they photographed volcanic moons around Jupiter, charted the braided rings of Saturn, and pressed outward into interstellar space.

Today, radio whispers traveling at the speed of light still take more than twenty-two hours to cross the dark gulf between Voyager One and the dish antennas of the Deep Space Network. Each faint carrier wave arrives with a fraction of a billionth of a watt, yet patient mathematics extracts clear telemetry from thermal noise.

Even after nearly half a century in deep vacuum, their thrusters still fire on command from Earth. How far can an instrument endure beyond the edge of the sun's magnetic bubble?`,
  },
  {
    id: 'prosody',
    label: 'Prosody & Rhythm',
    title: 'Pacing, Punctuation, and Crisp Articulation',
    body: `Short words snap! Longer polysyllabic vocabulary—like synchronization, reverberation, and electroacoustics—stretches smoothly across syllables while preserving natural stress patterns.

Numbers and everyday phrases flow cleanly too: at 7:45 on Tuesday morning, three hundred forty-two engineers tested forty-eight kilohertz audio pipelines without a single dropped sample. Can a compact offline synthesizer sound clear, lively, and responsive? Every comma introduces a gentle breath, every colon builds anticipation, and rising cadence turns a closing clause into an unmistakable question.`,
  },
];
