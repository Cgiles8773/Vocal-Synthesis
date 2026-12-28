"""POST /api/speak {"text": "..."} -> every stage of the pipeline as JSON
(vocal_synthesis.web.build_response).

On Vercel this file is a serverless function (the `handler` class). Locally,
`python api/speak.py` serves it on http://127.0.0.1:8000, which the web page's
dev server (web/, `npm run dev`) forwards /api requests to.
"""

import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The package lives in src/, and Vercel doesn't install it, only its dependencies.
sys.path.insert(0, str(ROOT / "src"))

import nltk  # noqa: E402

# CMUdict ships with the repo (nltk_data/), since Vercel can't run nltk.download.
nltk.data.path.insert(0, str(ROOT / "nltk_data"))

from vocal_synthesis.web import TextError, build_response  # noqa: E402

# Larger request bodies are refused before reading them: the text is capped at a few hundred characters.
MAX_BODY_BYTES = 10_000


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                return self.reply(413, {"error": "That's too much text."})
            body = json.loads(self.rfile.read(length) or b"{}")
            text = body.get("text") if isinstance(body, dict) else None
            if not isinstance(text, str):
                return self.reply(400, {"error": 'Send JSON like {"text": "Hello."}'})
            return self.reply(200, build_response(text))
        except TextError as error:
            return self.reply(400, {"error": str(error)})
        except json.JSONDecodeError:
            return self.reply(400, {"error": "The request wasn't valid JSON."})
        except Exception:
            traceback.print_exc()  # shows in the Vercel function logs
            return self.reply(500, {"error": "Something went wrong making that sound."})

    def reply(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    address = ("127.0.0.1", 8000)
    print(f"Serving /api/speak on http://{address[0]}:{address[1]} (Ctrl+C to stop)")
    ThreadingHTTPServer(address, handler).serve_forever()
