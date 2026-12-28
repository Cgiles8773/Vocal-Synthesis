"""POST /api/speak {"text": "..."} -> every stage of the pipeline as JSON.

On Vercel this file is a serverless function: Vercel looks for the `handler`
class. The work is done by vocal_synthesis.server.SpeakHandler, which the
desktop app uses too. Locally, `python api/speak.py` serves it on
http://127.0.0.1:8000 (the same as `python -m vocal_synthesis.server`), which
the page's dev server (`npm run dev` in web/) forwards /api requests to.
"""

import sys
from pathlib import Path

# The package lives in src/, and Vercel doesn't install it, only its dependencies.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vocal_synthesis.server import SpeakHandler, main  # noqa: E402


class handler(SpeakHandler):
    pass


if __name__ == "__main__":
    main()
