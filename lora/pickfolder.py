"""The computer's own folder window, opened from the page. It runs as a separate process, because
the page's server can't show windows itself. Run directly, it shows the window (Windows, Linux)."""
import os, subprocess, sys, threading
from pathlib import Path
from common import ROOT

PROMPT = "Choose the folder of documents"
MAC = """on run argv
  activate
  try
    if (count of argv) > 1 then
      set f to choose folder with prompt (item 1 of argv) default location (POSIX file (item 2 of argv))
    else
      set f to choose folder with prompt (item 1 of argv)
    end if
    return POSIX path of f
  on error number -128
    return ""
  end try
end run"""
_open = threading.Lock()


def pick_folder(start=""):
    """The chosen folder, or "" if the window was cancelled. Raises RuntimeError if it can't be shown."""
    start = start.strip().strip('"')
    folder = ROOT / Path(start).expanduser()                     # a short path is inside LoRA Studio's folder
    start = str(folder.resolve()) if start and folder.is_dir() else ""
    if not _open.acquire(blocking=False):
        raise RuntimeError("The folder window is already open. Look behind the browser.")
    try:
        if sys.platform == "darwin":
            cmd = ["osascript", "-e", MAC, PROMPT]
        else:
            cmd = [sys.executable, str(Path(__file__).resolve())]
        r = subprocess.run(cmd + ([start] if start else []), capture_output=True, encoding="utf-8", timeout=600,
                           env=os.environ | {"PYTHONIOENCODING": "utf-8"},
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        return ""
    except OSError as e:
        raise RuntimeError("The folder window couldn't open. Paste the folder's path instead.") from e
    finally:
        _open.release()
    if r.returncode:
        print(r.stderr, file=sys.stderr)
        raise RuntimeError("The folder window couldn't open. Paste the folder's path instead.")
    path = r.stdout.strip("\r\n")
    if not path:
        return ""
    folder = Path(path).resolve()
    for up in folder.parents:                                    # inside LoRA Studio's folder, keep the short path: a
        if up.samefile(ROOT):                                    # rescan then keeps its choices, on any computer
            return str(folder.relative_to(up))
    return str(folder)


def show(start=""):
    import tkinter
    from tkinter import filedialog
    if sys.platform == "win32":                                  # sharp text on high-resolution screens
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)                            # in front of the browser
    print(filedialog.askdirectory(parent=root, title=PROMPT, initialdir=start or None, mustexist=True) or "")
    root.destroy()


if __name__ == "__main__":
    show(*sys.argv[1:2])
