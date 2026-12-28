"""Build the desktop app as one Windows .exe: dist/Vocal Synthesis.exe.

    python -m pip install -e ".[build]"
    python scripts/build_exe.py            # reuses PyInstaller's cache from earlier builds
    python scripts/build_exe.py --clean    # starts from scratch (after upgrading Python or packages)

Steps:
  1. build the page (npm ci and npm run build in web/)
  2. draw the app icon
  3. package Python, the pipeline, the page, CMUdict and both trained models
     with PyInstaller

The result runs on Windows 10 and 11 with nothing else installed: it uses the
Edge WebView2 engine Windows already has. Attach it to a GitHub release rather
than committing it (it's tens of MB).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
DIST = ROOT / "dist"
NAME = "Vocal Synthesis"

# Bundled next to the code, at the paths the code looks for them (server.bundle_root, MODEL_PATH in
# pos_tagger.py and letter_to_arpabet.py).
DATA = [
    ("web/dist", "web/dist"),
    ("nltk_data", "nltk_data"),
    ("src/vocal_synthesis/pos_tagger/data/pos_tagger_model.npz", "vocal_synthesis/pos_tagger/data"),
    ("src/vocal_synthesis/letter_to_arpabet/data/letter_to_arpabet_model.npz", "vocal_synthesis/letter_to_arpabet/data"),
]
# Installed alongside nltk or numpy on a typical machine but never used by the app; leaving them out keeps
# the .exe smaller.
EXCLUDE = ["matplotlib", "scipy", "pandas", "sklearn", "IPython", "pytest", "PIL", "tkinter"]


def build_page() -> None:
    npm = shutil.which("npm")
    if npm is None:
        sys.exit("npm wasn't found: install Node.js (https://nodejs.org) to build the page.")
    # Installs packages only when they're missing: npm ci deletes node_modules first, which fails while a dev
    # server (npm run dev) has files in it open.
    if not (ROOT / "web" / "node_modules").exists():
        subprocess.run([npm, "ci"], cwd=ROOT / "web", check=True)
    subprocess.run([npm, "run", "build"], cwd=ROOT / "web", check=True)


def draw_icon(path: Path) -> None:
    """The favicon's four bars (web/public/favicon.svg), as a Windows .ico."""
    from PIL import Image, ImageDraw

    size = 256
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    scale = size / 32
    draw.rounded_rectangle((0, 0, size - 1, size - 1), radius=6 * scale, fill="#ECEEEC")
    for x, y, height, color in [(5, 13, 6, "#1D2226"), (10, 8, 16, "#1D2226"), (15, 4, 24, "#1D2226"),
                                (20, 10, 12, "#1D2226"), (25, 14, 4, "#2546C8")]:
        draw.rounded_rectangle(
            (x * scale, y * scale, (x + 3) * scale, (y + height) * scale), radius=1 * scale, fill=color
        )
    image.save(path, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def check_tools() -> None:
    """Stop early, with the fix, if the build tools aren't installed in this Python."""
    import importlib.util

    missing = [name for name, module in [("pyinstaller", "PyInstaller"), ("pillow", "PIL"), ("pywebview", "webview")]
               if importlib.util.find_spec(module) is None]
    if missing:
        sys.exit(
            f"Missing {', '.join(missing)} in this Python ({sys.executable}).\n"
            'Install the build tools with:  python -m pip install -e ".[build]"'
        )


def main() -> None:
    check_tools()
    build_page()
    BUILD.mkdir(exist_ok=True)
    icon = BUILD / "icon.ico"
    draw_icon(icon)

    # PyInstaller needs a script, not a module with relative imports, as its starting point.
    entry = BUILD / "vocal_synthesis_app.py"
    entry.write_text("from vocal_synthesis.desktop import main\n\nmain()\n")

    # PyInstaller's own hook for nltk bundles every NLTK data folder on this machine. This empty one takes its
    # place: the app only needs CMUdict, which DATA bundles from the repo.
    hooks = BUILD / "hooks"
    hooks.mkdir(exist_ok=True)
    (hooks / "hook-nltk.py").write_text("# Data comes from scripts/build_exe.py's DATA instead.\n")

    args = [
        str(entry),
        "--name", NAME,
        "--onefile",
        "--windowed",
        "--noconfirm",
        "--icon", str(icon),
        "--paths", str(ROOT / "src"),
        "--additional-hooks-dir", str(hooks),
        "--workpath", str(BUILD / "pyinstaller"),
        "--specpath", str(BUILD),
        "--distpath", str(DIST),
    ]
    for source, destination in DATA:
        if not (ROOT / source).exists():
            sys.exit(f"Missing {source}: see the README for how to create it.")
        args += ["--add-data", f"{ROOT / source}{os.pathsep}{destination}"]
    for module in EXCLUDE:
        args += ["--exclude-module", module]
    if "--clean" in sys.argv[1:]:
        args.append("--clean")

    import PyInstaller.__main__

    PyInstaller.__main__.run(args)
    exe = DIST / f"{NAME}.exe"
    print(f"\nBuilt {exe} ({exe.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
