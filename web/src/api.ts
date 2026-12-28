// The shape of POST /api/speak's response: see src/vocal_synthesis/web.py.

export type Source = "cmudict" | "heteronym" | "letter_to_arpabet";

export type Word = { word: string; tag: string; phonemes: string[]; source: Source };
export type Punctuation = { punctuation: string };

export type Segment = {
  phoneme: string; // "" for a pause
  stress: 0 | 1 | 2 | null;
  start_ms: number;
  end_ms: number;
};

export type SpeakResponse = {
  text: string;
  normalized: string[];
  words: (Word | Punctuation)[];
  arpabet: string[];
  segments: Segment[];
  sample_rate: number;
  duration_ms: number;
  wav_base64: string;
  spectrogram: { frames: number; bins: number; hop_ms: number; max_hz: number; data_base64: string };
};

export const MAX_TEXT_LENGTH = 400; // matches web.py

// The desktop app (src/vocal_synthesis/desktop.py) opens the page with ?desktop=1. There, links open in the
// browser instead of replacing the app, text has no length limit, and the text box is set smaller.
export const DESKTOP = new URLSearchParams(window.location.search).has("desktop");

export function isWord(item: Word | Punctuation): item is Word {
  return "word" in item;
}

export async function speak(text: string): Promise<SpeakResponse> {
  let response: Response;
  try {
    response = await fetch("/api/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
  } catch {
    throw new Error("Couldn't reach the synthesizer. Check your connection and try again.");
  }
  const payload = await response.json().catch(() => null);
  if (!response.ok || payload === null) {
    throw new Error(payload?.error ?? `The synthesizer returned an error (${response.status}). Try again.`);
  }
  return payload as SpeakResponse;
}

export function base64ToBytes(base64: string): Uint8Array {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

// The samples in a 16-bit mono WAV, as -1..1. web.py writes a plain 44-byte header.
export function wavSamples(wav: Uint8Array): Float32Array {
  const view = new DataView(wav.buffer, wav.byteOffset + 44, wav.byteLength - 44);
  const samples = new Float32Array(view.byteLength >> 1);
  for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(i * 2, true) / 32768;
  return samples;
}
