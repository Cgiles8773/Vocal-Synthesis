import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { base64ToBytes, type SpeakResponse } from "./api";

// Horizontal scale: enough room that a 60 ms phoneme still has a readable label. Longer sentences scroll.
const MIN_PX_PER_SECOND = 240;
// Browsers can't draw a canvas much wider than 32,000 pixels. Very long text (the desktop app has no limit)
// squeezes to fit instead of going blank.
const MAX_CANVAS_PIXELS = 32_000;
const SPECTROGRAM_HEIGHT = 220;
const WAVEFORM_HEIGHT = 56;
const KHZ_MARKS = [2, 4, 6];

// Heatmap from quiet to loud: deep blue (the background, matching --deep in styles.css) through cyan and
// yellow to a near-white orange, so formants show as hot bands on blue.
const HEAT_STOPS: [number, [number, number, number]][] = [
  [0.0, [10, 24, 72]],
  [0.3, [24, 74, 178]],
  [0.5, [22, 170, 196]],
  [0.7, [244, 210, 60]],
  [0.87, [240, 118, 34]],
  [1.0, [255, 238, 220]],
];
const HEAT = heatTable();

type Props = {
  response: SpeakResponse;
  samples: Float32Array;
  currentMs: number;
  onSeek: (ms: number) => void;
};

export function Voiceprint({ response, samples, currentMs, onSeek }: Props) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const spectrogramRef = useRef<HTMLCanvasElement>(null);
  const waveformRef = useRef<HTMLCanvasElement>(null);
  const [viewWidth, setViewWidth] = useState(0);

  useLayoutEffect(() => {
    const element = scrollRef.current;
    if (!element) return;
    const observer = new ResizeObserver(() => setViewWidth(element.clientWidth));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const duration = response.duration_ms;
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(
    viewWidth,
    Math.min(Math.round((duration / 1000) * MIN_PX_PER_SECOND), Math.floor(MAX_CANVAS_PIXELS / ratio)),
  );
  const image = useMemo(() => spectrogramImage(response.spectrogram), [response]);

  useEffect(() => {
    const canvas = spectrogramRef.current;
    if (!canvas || !width) return;
    const context = setup(canvas, width, SPECTROGRAM_HEIGHT);
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = "high";
    // The spectrogram's frames cover slightly less than the whole sound (the last partial window is dropped).
    const covered = (response.spectrogram.frames * response.spectrogram.hop_ms) / duration;
    context.drawImage(image, 0, 0, width * Math.min(covered, 1), SPECTROGRAM_HEIGHT);
  }, [image, width, duration, response]);

  useEffect(() => {
    const canvas = waveformRef.current;
    if (!canvas || !width) return;
    const context = setup(canvas, width, WAVEFORM_HEIGHT);
    context.fillStyle = "#7fa6e8"; // light blue on the --deep panel, the same in both themes
    const middle = WAVEFORM_HEIGHT / 2;
    const perPixel = samples.length / width;
    for (let x = 0; x < width; x++) {
      let low = 0;
      let high = 0;
      const end = Math.min(samples.length, Math.floor((x + 1) * perPixel));
      for (let i = Math.floor(x * perPixel); i < end; i++) {
        if (samples[i] < low) low = samples[i];
        if (samples[i] > high) high = samples[i];
      }
      context.fillRect(x, middle - high * middle, 1, Math.max(1, (high - low) * middle));
    }
  }, [samples, width]);

  // Keep the playhead in view while playing a sentence too long to fit.
  const playheadX = (currentMs / duration) * width;
  useEffect(() => {
    const element = scrollRef.current;
    if (!element || currentMs === 0) return;
    if (playheadX < element.scrollLeft || playheadX > element.scrollLeft + element.clientWidth - 40) {
      element.scrollLeft = playheadX - 40;
    }
  }, [playheadX, currentMs]);

  const seek = (event: React.MouseEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    onSeek(((event.clientX - box.left) / box.width) * duration);
  };

  const spoken = response.segments.filter((s) => s.phoneme !== "").map((s) => s.phoneme);

  return (
    <figure className="voiceprint">
      <div className="voiceprint-axis" aria-hidden="true">
        {KHZ_MARKS.map((khz) => (
          <span
            key={khz}
            style={{ top: WAVEFORM_HEIGHT + SPECTROGRAM_HEIGHT * (1 - (khz * 1000) / response.spectrogram.max_hz) }}
          >
            {khz} kHz
          </span>
        ))}
      </div>
      <div className="voiceprint-scroll" ref={scrollRef}>
        <div
          className="voiceprint-track"
          style={{ width }}
          onClick={seek}
          role="img"
          aria-label={`Waveform and spectrogram of the sound, ${(duration / 1000).toFixed(1)} seconds: ${spoken.join(" ")}`}
        >
          <canvas ref={waveformRef} className="waveform" />
          <canvas ref={spectrogramRef} className="spectrogram" />
          <ol className="phonemes" aria-hidden="true">
            {response.segments.map((segment, i) =>
              segment.phoneme === "" ? null : (
                <li
                  key={i}
                  className={segment.stress === 1 ? "stressed" : undefined}
                  style={{
                    left: (segment.start_ms / duration) * width,
                    width: ((segment.end_ms - segment.start_ms) / duration) * width,
                  }}
                >
                  {segment.phoneme}
                </li>
              ),
            )}
          </ol>
          {currentMs > 0 && <div className="playhead" style={{ left: playheadX }} />}
        </div>
      </div>
    </figure>
  );
}

function setup(canvas: HTMLCanvasElement, width: number, height: number): CanvasRenderingContext2D {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  const context = canvas.getContext("2d")!;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  return context;
}

// The color for each level 0-255, interpolated between HEAT_STOPS. A curve (power 1.4) keeps the quiet
// background calm so the formants stand out.
function heatTable(): [number, number, number][] {
  const table: [number, number, number][] = [];
  for (let level = 0; level < 256; level++) {
    const t = Math.pow(level / 255, 1.4);
    let i = 0;
    while (i < HEAT_STOPS.length - 2 && t > HEAT_STOPS[i + 1][0]) i++;
    const [t0, c0] = HEAT_STOPS[i];
    const [t1, c1] = HEAT_STOPS[i + 1];
    const f = Math.min(1, Math.max(0, (t - t0) / (t1 - t0)));
    table.push([0, 1, 2].map((c) => Math.round(c0[c] + (c1[c] - c0[c]) * f)) as [number, number, number]);
  }
  return table;
}

// The response's frames x bins levels (0-255) -> a bins-tall, frames-wide canvas, low frequencies at the bottom.
function spectrogramImage(spectrogram: SpeakResponse["spectrogram"]): HTMLCanvasElement {
  const { frames, bins } = spectrogram;
  const levels = base64ToBytes(spectrogram.data_base64);
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(frames, 1);
  canvas.height = bins;
  const context = canvas.getContext("2d")!;
  const image = context.createImageData(canvas.width, bins);
  for (let frame = 0; frame < frames; frame++) {
    for (let bin = 0; bin < bins; bin++) {
      const color = HEAT[levels[frame * bins + bin]];
      const pixel = ((bins - 1 - bin) * canvas.width + frame) * 4;
      image.data[pixel] = color[0];
      image.data[pixel + 1] = color[1];
      image.data[pixel + 2] = color[2];
      image.data[pixel + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
  return canvas;
}
