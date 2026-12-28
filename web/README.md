# Web demo and desktop app
## About
The demo page, its backend and the Windows app were written via Claude Code, directed by [Collin Giles](https://github.com/Cgiles8773).

## What is it?
One page ([live here](https://vocalsynthesis-six.vercel.app)) that shows the whole pipeline: type a sentence, hear it, and see every step from text to sound.

- **Voiceprint:** the waveform over a spectrogram (a heatmap of loudness by time and frequency, where the formants show up as bright bands), with each phoneme labelled underneath. Click anywhere on it to play from there.
- **From text to sound:** the normalized text; each word with its part-of-speech tag, its ARPAbet and where that came from (the dictionary, the dictionary with the reading picked by the tag, or guessed from the spelling); and the phonemes as the synthesizer receives them.
- Play, download as WAV, and light and dark themes.

The same page runs in two places:

| | Online | Desktop app |
|---|---|---|
| Runs the pipeline on | A Vercel serverless function (`api/speak.py`) | Your computer |
| Page served by | Vercel | A local server on `127.0.0.1`, shown in a native window |
| Text limit | 400 characters (Vercel limits each response to 4.5 MB) | None |

## How it works
The page sends the text to `POST /api/speak`, and `build_response()` in [`src/vocal_synthesis/web.py`](../src/vocal_synthesis/web.py) runs the pipeline and returns every stage as JSON: the normalized words, each word's tag and pronunciation, each phoneme's timing, the WAV (base64) and the spectrogram (one byte per time and frequency cell). The page draws everything itself from that one response.

[`server.py`](../src/vocal_synthesis/server.py) handles the HTTP side for every setup: Vercel uses `SpeakHandler`, and the local server (`LocalHandler`, or `DesktopHandler` without the text limit) also serves the built page. [`desktop.py`](../src/vocal_synthesis/desktop.py) starts that server on a free port and opens it in a window with [pywebview](https://pywebview.flowrl.com/), which uses the Edge WebView2 engine built into Windows 10 and 11. The page knows it's in the app from `?desktop=1` in its address: links then open in the browser, and the text box is set smaller.

The page opens with [`public/example.json`](public/example.json), a response saved ahead of time, so there's something to see before the first request (which takes a few seconds online while the function starts and loads the models).

| File | What it does |
|---|---|
| `src/App.tsx` | The text box, playback and theme |
| `src/Voiceprint.tsx` | Draws the waveform, the spectrogram and the phoneme labels |
| `src/Stages.tsx` | The four pipeline steps, in plain language |
| `src/api.ts` | The response's types, the request, and decoding the WAV and spectrogram |
| `src/styles.css` | The look: a phonetics lab notebook, with the voiceprint as its one loud element |

## Running it
**The desktop app, from source** (from the project root):
```
python -m pip install -e ".[desktop]"
cd web && npm ci && npm run build && cd ..
python -m vocal_synthesis.desktop
```

**Developing the page**, with changes showing as you save. In one terminal, from the project root:
```
python -m vocal_synthesis.server       # the pipeline on http://127.0.0.1:8000
```
In another:
```
cd web
npm ci
npm run dev                            # the page on http://localhost:5173, forwarding /api to port 8000
```

After changing the synthesizer, regenerate the example the page opens with:
```
python -c "import json, sys; sys.path.insert(0, 'src'); from vocal_synthesis.web import build_response; open('web/public/example.json', 'w').write(json.dumps(build_response('They refuse to take out the refuse on May 4th.')))"
```

## Building the Windows app
```
python -m pip install -e ".[build]"
python scripts/build_exe.py            # add --clean after upgrading Python or packages
```
This builds the page, then packages Python, the pipeline, the page, CMUdict and both trained models into one file, `dist/Vocal Synthesis.exe` (about 43 MB). Close the app first if it's running, since a running `.exe` can't be replaced. Publish it by attaching it to a [GitHub release](https://github.com/Cgiles8773/Vocal-Synthesis/releases) rather than committing it.

Building takes a few minutes, most of it PyInstaller working out which modules to include. Build from a virtual environment with only this project installed: the fewer packages it has to look through, the faster it goes. To try changes, run `python -m vocal_synthesis.desktop` instead, which opens in seconds.

## Deploying to Vercel
Create a Vercel project from the repository with the **root directory left as the repository root**. [`vercel.json`](../vercel.json) does the rest: it builds the page from `web/` and deploys [`api/speak.py`](../api/speak.py) as a Python function, with the dependencies from `pyproject.toml`. The trained models and CMUdict are committed because Vercel can't train or download them.
