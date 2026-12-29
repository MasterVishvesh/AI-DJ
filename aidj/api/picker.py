"""Native file dialogs opened by the local server, so the page gets real paths."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

KINDS = ("folder", "playlist", "songs")
_open = threading.Lock()


class PickerBusy(RuntimeError):
    """Another file dialog is already open."""


def pick(kind: str, start: str = "") -> list[str]:
    """Open a system dialog and return the chosen paths. Cancel returns an empty list."""
    if kind not in KINDS:
        raise ValueError(f"unknown picker: {kind}")
    if not _open.acquire(blocking=False):
        raise PickerBusy("a file dialog is already open")
    try:
        from aidj.session.playlist import AUDIO_SUFFIXES

        folder = _start_folder(start)
        pattern = " ".join(f"*{suffix}" for suffix in sorted(AUDIO_SUFFIXES))
        result = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).resolve()), kind, folder, pattern],
            capture_output=True,
            text=True,
            encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
        if result.returncode != 0:
            logger.error("file dialog failed: %s", result.stderr.strip())
            raise RuntimeError("could not open the file dialog")
        chosen = [str(Path(item)) for item in json.loads(result.stdout or "[]")]
        logger.info("file dialog %s chose %s", kind, chosen)
        return chosen
    finally:
        _open.release()


def _start_folder(start: str) -> str:
    """The folder the dialog opens in."""
    if not start:
        return ""
    path = Path(start)
    if path.is_dir():
        return str(path.resolve())
    if path.parent.is_dir():
        return str(path.parent.resolve())
    return ""


def _show(kind: str, start: str, pattern: str) -> list[str]:
    """Run one tkinter dialog in this process."""
    import tkinter
    from tkinter import filedialog

    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    root.update()
    _bring_forward(root)
    options: dict[str, object] = {"parent": root}
    if start:
        options["initialdir"] = start
    try:
        if kind == "folder":
            chosen = filedialog.askdirectory(
                title="Choose a playlist folder", mustexist=True, **options
            )
            return [chosen] if chosen else []
        if kind == "playlist":
            chosen = filedialog.askopenfilename(
                title="Choose a playlist file",
                filetypes=[("Playlists", "*.m3u *.m3u8 *.txt")],
                **options,
            )
            return [chosen] if chosen else []
        files = filedialog.askopenfilenames(
            title="Add songs", filetypes=[("Audio", pattern)], **options
        )
        return list(files or [])
    finally:
        root.destroy()


def _bring_forward(root: object) -> None:
    """Let the dialog take keyboard focus on Windows."""
    if sys.platform != "win32":
        return
    import ctypes

    user32 = ctypes.windll.user32
    handle = int(root.wm_frame(), 16)  # type: ignore[attr-defined]
    foreground = user32.GetForegroundWindow()
    current = ctypes.windll.kernel32.GetCurrentThreadId()
    other = user32.GetWindowThreadProcessId(foreground, None)
    attached = other and other != current and user32.AttachThreadInput(other, current, True)
    user32.SetForegroundWindow(handle)
    if attached:
        user32.AttachThreadInput(other, current, False)


if __name__ == "__main__":
    sys.stdout.write(json.dumps(_show(sys.argv[1], sys.argv[2], sys.argv[3])))
