// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Two-Way (Duplex) Text-to-Audio Streaming Session with Instant Cancellation

import {
  DEFAULT_SEED,
  type AudioChunk,
  type DuplexMode,
  type DuplexOptions,
  type StreamingSynthesizer,
} from './types.js';

const HARD_BREAK_RE = /[.!?;:\n]+(?:\s+|$)/;
const SOFT_COMMA_RE = /,\s+/;

/**
 * Full-duplex streaming session:
 * - **Input side (text stream):** `push(chunk)`, `replace(text)`, `flush()`, `end()`, `pipeFrom()`, or Web Streams `writable`.
 * - **Output side (audio stream):** `for await (const chunk of session)` or Web Streams `readable` (`ReadableStream<AudioChunk>`).
 * - **Cancellation:** `cancel()` aborts in-flight synthesis + queued text immediately while keeping the session reusable; `close()` terminates the session.
 */
export class VeloxDuplexSession implements AsyncIterable<AudioChunk> {
  readonly readable: ReadableStream<AudioChunk>;
  readonly writable: WritableStream<string>;

  private readonly synth: StreamingSynthesizer;
  private readonly baseSeed: number;
  private readonly mode: DuplexMode;
  private readonly minWords: number;
  private readonly maxBufferChars: number;
  private readonly flushDelayMs: number;
  private readonly onCancel?: () => void;

  private textBuffer = '';
  private readonly queue: string[] = [];
  private generation = 0;
  private utteranceSeq = 0;
  private currentAbort: AbortController | null = null;
  private flushTimer: ReturnType<typeof setTimeout> | null = null;
  private pumping = false;
  private ended = false;
  private closed = false;
  private streamController: ReadableStreamDefaultController<AudioChunk> | null = null;
  private readonly externalSignal?: AbortSignal;
  private readonly onExternalAbort: () => void;

  constructor(synth: StreamingSynthesizer, options: DuplexOptions = {}) {
    this.synth = synth;
    this.baseSeed = (options.seed ?? DEFAULT_SEED) >>> 0;
    this.mode = options.mode ?? 'stream';
    this.minWords = options.minWords ?? (this.mode === 'scrub' ? 1 : 4);
    this.maxBufferChars = options.maxBufferChars ?? 140;
    this.flushDelayMs = options.flushDelayMs ?? (this.mode === 'scrub' ? 0 : 80);
    this.onCancel = options.onCancel;
    this.externalSignal = options.signal;

    this.readable = new ReadableStream<AudioChunk>({
      start: (controller) => {
        this.streamController = controller;
        if (this.closed) {
          try {
            controller.close();
          } catch {
            // already closed
          }
        }
      },
      cancel: () => {
        this.close();
      },
    });

    this.writable = new WritableStream<string>({
      write: (chunk) => {
        this.push(chunk);
      },
      close: () => {
        this.end();
      },
      abort: () => {
        this.close();
      },
    });

    this.onExternalAbort = () => this.close();
    if (this.externalSignal) {
      if (this.externalSignal.aborted) {
        this.close();
      } else {
        this.externalSignal.addEventListener('abort', this.onExternalAbort, { once: true });
      }
    }
  }

  /**
   * Push incremental text (single word, token fragment, or full clause) into the duplex stream.
   */
  push(textChunk: string): void {
    if (this.closed || this.ended || !textChunk) return;
    this.textBuffer += textChunk;
    this.drainReadyPhrases();

    if (this.textBuffer.trim().length > 0 && this.flushDelayMs > 0) {
      this.scheduleFlush();
    } else if (this.textBuffer.trim().length > 0 && this.mode === 'scrub' && this.flushDelayMs === 0) {
      this.flush();
    }
  }

  /**
   * Atomically cancel any in-flight/queued speech and immediately begin speaking `text`.
   * Ideal for real-time word-hover scrubbing where moving the cursor preempts previous audio.
   */
  replace(text: string): void {
    if (this.closed || this.ended) return;
    this.cancel();
    const clean = text.trim();
    if (!clean) return;
    this.enqueuePhrase(clean);
  }

  /**
   * Immediately flush any buffered partial text into the synthesis queue.
   */
  flush(): void {
    this.clearFlushTimer();
    if (this.closed) return;
    const remainder = this.textBuffer.trim();
    this.textBuffer = '';
    if (remainder) {
      this.enqueuePhrase(remainder);
    }
  }

  /**
   * Cancel in-flight synthesis and discard all queued/buffered text immediately.
   * The duplex session remains open for subsequent `push()` or `replace()` calls.
   */
  cancel(): void {
    this.clearFlushTimer();
    this.generation++;
    this.textBuffer = '';
    this.queue.length = 0;

    if (this.currentAbort) {
      this.currentAbort.abort();
      this.currentAbort = null;
    }
    this.synth.cancel();
    this.onCancel?.();
  }

  /**
   * Signal that no more text will arrive. Flushes remaining buffered text and closes
   * the output audio stream cleanly once all queued utterances finish.
   */
  end(): void {
    if (this.closed || this.ended) return;
    this.ended = true;
    this.flush();
    this.maybeFinish();
  }

  /**
   * Immediately cancel all work and permanently close the duplex session.
   */
  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.ended = true;
    this.cancel();
    if (this.externalSignal) {
      this.externalSignal.removeEventListener('abort', this.onExternalAbort);
    }
    this.closeReadable();
  }

  /**
   * Pipe an AsyncIterable or ReadableStream of text chunks into this duplex session.
   * Calls `end()` automatically when the source completes (unless cancelled/closed).
   */
  async pipeFrom(source: AsyncIterable<string> | ReadableStream<string>): Promise<void> {
    if (typeof (source as ReadableStream<string>).getReader === 'function') {
      const reader = (source as ReadableStream<string>).getReader();
      try {
        while (!this.closed) {
          const { value, done } = await reader.read();
          if (done) break;
          if (value) this.push(value);
        }
      } finally {
        reader.releaseLock();
      }
    } else {
      for await (const chunk of source as AsyncIterable<string>) {
        if (this.closed) break;
        if (chunk) this.push(chunk);
      }
    }
    if (!this.closed) {
      this.end();
    }
  }

  async *[Symbol.asyncIterator](): AsyncGenerator<AudioChunk, void, void> {
    const reader = this.readable.getReader();
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        yield value;
      }
    } finally {
      reader.releaseLock();
    }
  }

  private scheduleFlush(): void {
    this.clearFlushTimer();
    this.flushTimer = setTimeout(() => {
      this.flushTimer = null;
      this.flush();
    }, this.flushDelayMs);
  }

  private clearFlushTimer(): void {
    if (this.flushTimer !== null) {
      clearTimeout(this.flushTimer);
      this.flushTimer = null;
    }
  }

  private drainReadyPhrases(): void {
    while (this.textBuffer.length > 0) {
      // 1. Sentence or strong clause break (. ! ? ; : \n)
      const hardMatch = HARD_BREAK_RE.exec(this.textBuffer);
      if (hardMatch) {
        const cut = hardMatch.index + hardMatch[0].length;
        const phrase = this.textBuffer.slice(0, cut).trim();
        this.textBuffer = this.textBuffer.slice(cut);
        if (phrase) this.enqueuePhrase(phrase);
        continue;
      }

      // 2. Comma break once we have at least 2 words
      const commaMatch = SOFT_COMMA_RE.exec(this.textBuffer);
      if (commaMatch) {
        const cut = commaMatch.index + commaMatch[0].length;
        const candidate = this.textBuffer.slice(0, cut).trim();
        if (countWords(candidate) >= 2) {
          this.textBuffer = this.textBuffer.slice(cut);
          this.enqueuePhrase(candidate);
          continue;
        }
      }

      // 3. Word-count or max-length flush at the latest whitespace boundary
      const lastSpace = findLastWhitespace(this.textBuffer);
      if (lastSpace > 0) {
        const head = this.textBuffer.slice(0, lastSpace).trim();
        const words = countWords(head);
        if (words >= this.minWords || head.length >= this.maxBufferChars) {
          this.textBuffer = this.textBuffer.slice(lastSpace + 1);
          if (head) this.enqueuePhrase(head);
          continue;
        }
      } else if (this.textBuffer.length >= this.maxBufferChars) {
        const phrase = this.textBuffer.trim();
        this.textBuffer = '';
        if (phrase) this.enqueuePhrase(phrase);
        continue;
      }

      break;
    }

    if (this.textBuffer.trim().length === 0) {
      this.clearFlushTimer();
    }
  }

  private enqueuePhrase(phrase: string): void {
    if (this.closed) return;
    // Skip punctuation-only or whitespace-only chunks that have no speakable tokens
    if (!/[\p{L}\p{N}]/u.test(phrase)) return;
    if (this.mode === 'scrub') {
      // In scrub mode, incoming words replace any queued backlog for minimal latency
      this.queue.length = 0;
    }
    this.queue.push(phrase);
    if (!this.pumping) {
      void this.pump();
    }
  }

  private async pump(): Promise<void> {
    if (this.pumping) return;
    this.pumping = true;
    try {
      while (!this.closed && this.queue.length > 0) {
        const phrase = this.queue.shift()!;
        const myGen = this.generation;
        const abort = new AbortController();
        this.currentAbort = abort;
        const seed = (this.baseSeed + this.utteranceSeq++) >>> 0;

        try {
          for await (const chunk of this.synth.synthesizeStream(phrase, {
            seed,
            signal: abort.signal,
          })) {
            if (this.closed || myGen !== this.generation || abort.signal.aborted) {
              break;
            }
            if (this.streamController) {
              try {
                this.streamController.enqueue(chunk);
              } catch {
                // Stream was cancelled by downstream consumer
                this.close();
                return;
              }
            }
          }
        } catch (err) {
          if (!abort.signal.aborted && !this.closed) {
            this.streamController?.error(err);
            this.closed = true;
            return;
          }
        } finally {
          if (this.currentAbort === abort) {
            this.currentAbort = null;
          }
        }
      }
    } finally {
      this.pumping = false;
      if (!this.closed && this.queue.length > 0) {
        void this.pump();
      } else {
        this.maybeFinish();
      }
    }
  }

  private maybeFinish(): void {
    if (this.ended && !this.pumping && this.queue.length === 0 && this.textBuffer.trim().length === 0) {
      this.clearFlushTimer();
      this.closeReadable();
    }
  }

  private closeReadable(): void {
    if (!this.streamController) return;
    const ctrl = this.streamController;
    this.streamController = null;
    try {
      ctrl.close();
    } catch {
      // Already closed or errored
    }
  }
}

function countWords(s: string): number {
  const trimmed = s.trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).length;
}

function findLastWhitespace(s: string): number {
  for (let i = s.length - 1; i >= 0; i--) {
    const c = s.charCodeAt(i);
    if (c === 32 || c === 9 || c === 10 || c === 13) return i;
  }
  return -1;
}
