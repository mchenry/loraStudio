"""Which version of LoRA Studio is running, for the page header, as in opStudio: the folder's git commit
(read straight from .git, so git itself isn't needed), or a fingerprint of the code outside a git checkout."""
import hashlib
from pathlib import Path
from common import ROOT


def commit():
    git = ROOT / ".git"
    try:
        if git.is_file():                                   # a worktree: ".git" names the real folder
            git = (ROOT / git.read_text(encoding="utf-8").strip().removeprefix("gitdir:").strip()).resolve()
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head[:7]
        ref = head.removeprefix("ref:").strip()
        common = git / "commondir"                          # worktrees keep branches in the main .git
        shared = (git / common.read_text(encoding="utf-8").strip()).resolve() if common.is_file() else git
        if (shared / ref).is_file():
            return (shared / ref).read_text(encoding="utf-8").strip()[:7]
        for line in (shared / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(f" {ref}"):
                return line[:7]
    except OSError:
        pass
    return ""


def code_id():
    h = hashlib.sha1()
    for f in sorted(p for p in Path(__file__).resolve().parent.iterdir() if p.suffix in (".py", ".html")):
        h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:7]


def label():
    return commit() or f"dev {code_id()}"
