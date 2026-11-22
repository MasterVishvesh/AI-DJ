"""Print which optional packages and system tools are available.

Missing entries are normal until the step that needs them.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

from aidj.config import project_root

# name -> the step that is allowed to install it
OPTIONAL_PACKAGES: dict[str, str] = {
    "torch": "Step 2, beats",
    "beat_this": "Step 2, beats",
    "madmom": "only if beat tests fail",
    "essentia": "only if key tests fail",
    "demucs": "Step 5, stems",
    "transformers": "Step 6, embeddings",
    "faiss": "only if NumPy search is too slow",
    "pyrubberband": "Step 7, tempo change",
    "pedalboard": "only if SciPy filters are not enough",
    "sounddevice": "Step 9, live playback",
    "fastapi": "Step 10, API",
    "uvicorn": "Step 10, API",
    "sklearn": "Step 11, learning (librosa may already pull this in)",
}

SYSTEM_TOOLS: tuple[str, ...] = ("ffmpeg", "rubberband")


def package_available(name: str) -> bool:
    """Return True when the named module can be imported."""
    return importlib.util.find_spec(name) is not None


def main() -> int:
    """Print a readable environment report and always exit successfully."""
    print(f"Python {sys.version.split()[0]}")
    print(f"Executable: {sys.executable}")
    print()
    print("Optional packages:")
    for name, when in OPTIONAL_PACKAGES.items():
        state = "available" if package_available(name) else "missing"
        print(f"  {name:<16} {state:<12} {when}")
    print()
    print("System tools:")
    for tool in SYSTEM_TOOLS:
        found = shutil.which(tool)
        if found:
            print(f"  {tool:<16} available    {found}")
        else:
            print(f"  {tool:<16} missing      not on PATH")
    bundled = _bundled_rubberband()
    if bundled is None:
        print("  bundled rubberband missing")
    else:
        print(f"  bundled rubberband {bundled}")
    print()
    print("ffmpeg is needed from Step 1 to open mp3 files.")
    print(
        "Rubber Band is GPL-licensed, with a separate paid commercial license. "
        "For this personal project, unzip the Windows CLI from"
    )
    print("https://breakfastquay.com/files/releases/rubberband-4.0.0-gpl-executable-windows.zip")
    print("into tools/rubberband. Do not commit those binaries.")
    print("The tempo code finds tools/rubberband/**/rubberband.exe even when it is not on PATH.")
    return 0


def _bundled_rubberband() -> Path | None:
    """The Rubber Band executable shipped inside the repo, if it has been unzipped."""
    root = project_root() / "tools" / "rubberband"
    if not root.is_dir():
        return None
    found = sorted(root.rglob("rubberband.exe"))
    return found[0] if found else None


if __name__ == "__main__":
    raise SystemExit(main())
