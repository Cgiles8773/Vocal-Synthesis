import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { base64ToBytes, DESKTOP, MAX_TEXT_LENGTH, speak, wavSamples, type SpeakResponse } from "./api";
import { Stages } from "./Stages";
import { Voiceprint } from "./Voiceprint";

const GITHUB_URL = "https://github.com/Cgiles8773/Vocal-Synthesis";
const PORTFOLIO_URL = "https://collin-giles-portfolio.vercel.app/";
const EXTERNAL = DESKTOP ? { target: "_blank", rel: "noreferrer" } : {};
// After this long without an answer, say why: the first request starts the function and loads the models.
const SLOW_MS = 2500;

type Status = "idle" | "loading" | "slow" | "error";
type Theme = "light" | "dark";

const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");

// The theme showing now: the visitor's choice (data-theme, set from localStorage by index.html) or the system's.
function currentTheme(): Theme {
  const chosen = document.documentElement.dataset.theme;
  if (chosen === "light" || chosen === "dark") return chosen;
  return darkQuery.matches ? "dark" : "light";
}

// Follows the system until the visitor picks a theme; their pick is remembered for later visits.
function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(currentTheme);
  useEffect(() => {
    const follow = () => setTheme(currentTheme());
    darkQuery.addEventListener("change", follow);
    return () => darkQuery.removeEventListener("change", follow);
  }, []);
  const toggle = () => {
    const next: Theme = theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("theme", next);
    } catch {
      // Storage can be blocked (private browsing); the choice then lasts until the page closes.
    }
    setTheme(next);
  };
  return [theme, toggle];
}

export function App() {
  const [text, setText] = useState("");
  const [response, setResponse] = useState<SpeakResponse | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState("");
  const [playing, setPlaying] = useState(false);
  const [currentMs, setCurrentMs] = useState(0);
  const audioRef = useRef<HTMLAudioElement>(null);
  const autoplay = useRef(false);
  const [theme, toggleTheme] = useTheme();

  // A ready-made example (web/public/example.json), so there's something to see before the first request.
  useEffect(() => {
    fetch("/example.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((example: SpeakResponse | null) => {
        if (!example) return;
        setResponse((current) => current ?? example);
        setText((current) => current || example.text);
      })
      .catch(() => {});
  }, []);

  const wav = useMemo(() => (response ? base64ToBytes(response.wav_base64) : null), [response]);
  const samples = useMemo(() => (wav ? wavSamples(wav) : null), [wav]);
  const [audioUrl, setAudioUrl] = useState("");
  useEffect(() => {
    if (!wav) return;
    const url = URL.createObjectURL(new Blob([wav.slice()], { type: "audio/wav" }));
    setAudioUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [wav]);

  // Play what was just generated, once it's loaded into the audio element.
  useEffect(() => {
    setCurrentMs(0);
    setPlaying(false);
    if (autoplay.current && audioRef.current) {
      autoplay.current = false;
      audioRef.current.play().catch(() => {});
    }
  }, [audioUrl]);

  // Follow the audio for the playhead, smoothly while playing.
  useEffect(() => {
    if (!playing) return;
    let frame = 0;
    const tick = () => {
      if (audioRef.current) setCurrentMs(audioRef.current.currentTime * 1000);
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing]);

  const submit = useCallback(async () => {
    const trimmed = text.trim();
    if (!trimmed || status === "loading" || status === "slow") return;
    setStatus("loading");
    setError("");
    const slow = setTimeout(() => setStatus((s) => (s === "loading" ? "slow" : s)), SLOW_MS);
    try {
      const result = await speak(trimmed);
      autoplay.current = true;
      setResponse(result);
      setStatus("idle");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setStatus("error");
    } finally {
      clearTimeout(slow);
    }
  }, [text, status]);

  const togglePlay = () => {
    const audio = audioRef.current;
    if (!audio) return;
    if (audio.paused) audio.play().catch(() => {});
    else audio.pause();
  };

  const seek = (ms: number) => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.currentTime = Math.max(0, ms / 1000);
    setCurrentMs(ms);
    if (audio.paused) audio.play().catch(() => {});
  };

  const busy = status === "loading" || status === "slow";
  const remaining = MAX_TEXT_LENGTH - text.length;

  return (
    <>
    <header className="banner">
      <p>Developed by Collin Giles</p>
      {/* Online, visitors arrive from the portfolio; in the app, they may not have seen it yet. */}
      <a href={PORTFOLIO_URL} {...EXTERNAL}>
        {DESKTOP ? "Check out my portfolio" : "Back to portfolio"}
      </a>
    </header>
    <main>
      <div className="masthead">
        <h1>Vocal Synthesis</h1>
        <p>
          A text-to-speech engine built from first principles: no recordings and no neural networks. Every
          sound is computed from a model of the human voice, the way 1980s synthesizers like DECtalk did it.
        </p>
        <nav>
          <a href={GITHUB_URL} {...EXTERNAL}>
            Source code on GitHub
          </a>
          <button type="button" className="theme-toggle" onClick={toggleTheme}>
            {theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
          </button>
        </nav>
      </div>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <label htmlFor="text" className="visually-hidden">
          Text to speak
        </label>
        <textarea
          id="text"
          value={text}
          maxLength={DESKTOP ? undefined : MAX_TEXT_LENGTH}
          rows={2}
          placeholder="Type a sentence to hear it."
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit();
            }
          }}
        />
        <div className="composer-row">
          <button type="submit" className="speak" disabled={busy || !text.trim()}>
            {busy ? "Speaking…" : "Speak"}
          </button>
          <p className="hint" aria-live="polite">
            {status === "slow"
              ? "Working on it. The first sentence takes a few seconds while the dictionary and models load, and long text takes longer."
              : !DESKTOP && remaining < 60
                ? `${remaining} characters left`
                : "Press Enter to speak. Try a question, a number or a word you made up."}
          </p>
        </div>
        {status === "error" && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
      </form>

      {response && samples && (
        <section className="result" aria-label="The sound">
          <div className="transport">
            <button type="button" onClick={togglePlay} aria-pressed={playing}>
              {playing ? "Pause" : "Play"}
            </button>
            <a className="download" href={audioUrl} download={fileName(response.text)}>
              Download WAV
            </a>
            <span className="duration">{(response.duration_ms / 1000).toFixed(1)} seconds</span>
          </div>
          <Voiceprint response={response} samples={samples} currentMs={currentMs} onSeek={seek} />
          <audio
            ref={audioRef}
            src={audioUrl}
            preload="auto"
            onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            onEnded={() => {
              setPlaying(false);
              setCurrentMs(0);
            }}
          />
        </section>
      )}

      {response && (
        <section className="pipeline" aria-labelledby="pipeline-title">
          <h2 id="pipeline-title">From text to sound</h2>
          <Stages response={response} />
        </section>
      )}
    </main>
    </>
  );
}

function fileName(text: string): string {
  const slug = text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 40);
  return `${slug || "speech"}.wav`;
}
