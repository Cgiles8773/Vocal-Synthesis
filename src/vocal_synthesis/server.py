"""The HTTP side of the web demo, shared by every way of running it:

  - on Vercel, api/speak.py serves SpeakHandler as the /api/speak function
  - on your computer, LocalHandler serves the built page (web/dist) and
    /api/speak together: the desktop app (desktop.py) shows it in a window,
    and `python -m vocal_synthesis.server` serves it for development

The pipeline (vocal_synthesis.web) is imported on first use, since loading
CMUdict and the models takes a few seconds; load_web() can start that early.
"""

import json
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Requests larger than this are refused before reading them: the text is capped at a few hundred characters.
MAX_BODY_BYTES = 10_000
SPEAK_PATH = "/api/speak"
DEV_PORT = 8000

_web = None
_web_lock = threading.Lock()


def bundle_root() -> Path:
    """Where the data files are: the repo root when running from source (or on
    Vercel), or the folder PyInstaller unpacks the .exe into."""
    frozen = getattr(sys, "_MEIPASS", None)
    return Path(frozen) if frozen else Path(__file__).resolve().parents[2]


def web_dist() -> Path:
    """The built page (npm run build in web/)."""
    return bundle_root() / "web" / "dist"


def load_web():
    """Import vocal_synthesis.web, loading CMUdict and both models, once.
    Safe to call from several threads: the first does the work, the rest wait."""
    global _web
    with _web_lock:
        if _web is None:
            import nltk

            # CMUdict ships with the repo (nltk_data/), since Vercel and the .exe can't run nltk.download.
            nltk.data.path.insert(0, str(bundle_root() / "nltk_data"))
            from . import web

            _web = web
    return _web


class SpeakHandler(BaseHTTPRequestHandler):
    """POST /api/speak {"text": "..."} -> every stage of the pipeline as JSON
    (web.build_response), or {"error": "..."} with a 4xx or 500 status."""

    # Online, text is capped at web.MAX_TEXT_LENGTH; DesktopHandler lifts both limits.
    limit_text = True
    max_body_bytes = MAX_BODY_BYTES

    def do_POST(self):
        if self.path.split("?")[0] != SPEAK_PATH:
            return self.reply(404, {"error": "Not found."})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > self.max_body_bytes:
                return self.reply(413, {"error": "That's too much text."})
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return self.reply(400, {"error": "The request wasn't valid JSON."})
            text = body.get("text") if isinstance(body, dict) else None
            if not isinstance(text, str):
                return self.reply(400, {"error": 'Send JSON like {"text": "Hello."}'})
            web = load_web()
            try:
                limit = web.MAX_TEXT_LENGTH if self.limit_text else None
                return self.reply(200, web.build_response(text, max_length=limit))
            except web.TextError as error:
                return self.reply(400, {"error": str(error)})
        except Exception:
            if sys.stderr:  # None in the windowed .exe
                traceback.print_exc()  # on Vercel, this shows in the function logs
            return self.reply(500, {"error": "Something went wrong making that sound."})

    def reply(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        if sys.stderr:  # None in the windowed .exe, where writing to it would crash
            super().log_message(format, *args)


class LocalHandler(SpeakHandler, SimpleHTTPRequestHandler):
    """SpeakHandler plus the built page: GET serves files from web/dist."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(web_dist()), **kwargs)


class DesktopHandler(LocalHandler):
    """LocalHandler for the desktop app: no limit on the text, since it runs on the
    visitor's own computer (long text just takes longer)."""

    limit_text = False
    max_body_bytes = 10_000_000


def make_server(port: int = 0, handler: type[LocalHandler] = LocalHandler) -> ThreadingHTTPServer:
    """A local server for the page and /api/speak, on 127.0.0.1 only (nothing
    outside this computer can reach it). Port 0 picks any free port. The default
    handler keeps the online text limit, so the dev server behaves like Vercel."""
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server


def main() -> None:
    server = make_server(DEV_PORT)
    if (web_dist() / "index.html").exists():
        print(f"Serving the page and {SPEAK_PATH} on http://127.0.0.1:{DEV_PORT} (Ctrl+C to stop)")
    else:
        print(f"Serving {SPEAK_PATH} on http://127.0.0.1:{DEV_PORT} (Ctrl+C to stop).")
        print("For the page, run `npm run dev` in web/ (or `npm run build` to serve it from here).")
    threading.Thread(target=load_web, daemon=True).start()
    server.serve_forever()


if __name__ == "__main__":
    main()

