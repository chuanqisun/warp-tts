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
    body: `Conventional neural speech engines work like batch renderers. They send text to a remote server, return a static audio file, and force listeners to play words strictly from start to finish. When a local WebAssembly SIMD engine synthesizes speech at three hundred times real time, however, audio sheds that static mold and becomes a live, scrubbable medium.

This speed comes from a compact architecture that compresses into two hundred sixty kilobytes. Its pipeline pairs a lightweight English lexicon with four-bit quantized ConvNeXt layers and a twenty-four kilohertz harmonic-plus-noise vocoder. Because the encoder predicts exact durations for every phoneme, each spoken word aligns directly to a continuous acoustic timeline. Full sentence coarticulation remains intact, yet every word stays immediately addressable.

Offline execution also eliminates network round trips and delivers the first audio frame in under one millisecond. With an entire passage ready in memory, speech can accelerate smoothly across nearby words, skim across lines without distorting vocal pitch, or leap across paragraphs without interruption. Voice no longer lags behind reading; it responds at the speed of thought.`,
  },
  {
    id: 'voyager',
    label: 'Spaceflight',
    title: 'Signals Across the Heliopause',
    body: `In nineteen seventy-seven, two robotic probes left Earth on a grand tour of the outer planets. Carrying plutonium power sources and less memory than a modern wristwatch, they photographed volcanic moons around Jupiter, charted the braided rings of Saturn, and pressed outward into interstellar space.

Today, those distant craft still call home across the dark gulf beyond the solar system. Their radio signals travel at the speed of light, yet each transmission takes more than twenty-two hours to reach the dish antennas of the Deep Space Network. Every carrier wave arrives with a fraction of a billionth of a watt, so patient mathematics must lift clear telemetry out of thermal noise.

Nearly five decades after launch, their thrusters still answer commands sent from Earth. As power slowly fades in the cold vacuum, one quiet question remains: how far can an instrument endure beyond the edge of the sun's magnetic bubble?`,
  },
  {
    id: 'prosody',
    label: 'Prosody & Rhythm',
    title: 'Pacing, Punctuation, and Crisp Articulation',
    body: `Short words snap! Longer polysyllabic terms, such as synchronization, reverberation, and electroacoustics, stretch smoothly across vowels while preserving natural stress patterns.

Everyday numbers and timestamps follow the same acoustic rhythm. At 7:45 on Tuesday morning, three hundred forty-two engineers tested forty-eight kilohertz audio pipelines without a single dropped sample. Because punctuation guides intonation across every phrase, commas invite a gentle breath, colons build quiet anticipation, and rising cadence turns a closing clause into an unmistakable question: can a compact offline synthesizer sound clear, lively, and natural?`,
  },
];
