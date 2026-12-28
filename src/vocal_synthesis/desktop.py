"""The desktop app: the web demo's page in its own window, with everything
running on this computer (nothing is sent anywhere), and no limit on how much
text it will say.

A local server (server.DesktopHandler) serves the built page and /api/speak on
a free port of 127.0.0.1, and pywebview shows it in a native window, using the
Edge WebView2 engine built into Windows 10 and 11. CMUdict and the models
start loading as soon as the app opens, so they're usually ready by the time
the first sentence is typed.

From source: build the page once (`npm ci` and `npm run build` in web/), then
`python -m vocal_synthesis.desktop`. As an .exe: see scripts/build_exe.py.
"""

import os
import sys
import threading
from pathlib import Path

from .server import DesktopHandler, load_web, make_server, web_dist

TITLE = "Vocal Synthesis"
# Matches --paper in web/src/styles.css, so the window doesn't flash white while the page loads.
BACKGROUND = "#ECEEEC"


def storage_path() -> str:
    """Where the window keeps the page's saved settings (the theme choice)."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return str(Path(base) / "VocalSynthesis" / "webview")


def main() -> None:
    # A windowed .exe has no console: give print and logging somewhere harmless to write.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")

    if not (web_dist() / "index.html").exists():
        sys.exit(f"The page hasn't been built yet: run `npm ci` and `npm run build` in web/ first.\n(Looked in {web_dist()})")

    import webview

    server = make_server(handler=DesktopHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=load_web, daemon=True).start()

    # Links to GitHub and the portfolio open in the browser rather than replacing the app (see App.tsx's
    # desktop flag), and Download WAV saves to the Downloads folder.
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    webview.settings["ALLOW_DOWNLOADS"] = True
    port = server.server_address[1]
    webview.create_window(
        TITLE,
        f"http://127.0.0.1:{port}/?desktop=1",
        width=1180,
        height=880,
        min_size=(480, 600),
        background_color=BACKGROUND,
        text_select=True,
    )
    webview.start(private_mode=False, storage_path=storage_path())
    server.shutdown()


if __name__ == "__main__":
    main()
