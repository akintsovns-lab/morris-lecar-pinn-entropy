"""No shipped text file may contain an absolute path of a local machine (home folders, mounts, temporary folders)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "env", "_old"}
BINARY_EXT = (".npz", ".npy", ".png", ".pdf", ".pyc", ".zip", ".gz")
# patterns are assembled at run time so that this file does not match itself
PATTERNS = ["/" + "home/", "/" + "Users/", "/" + "mnt/", "/" + "tmp/", "/" + "root/", "C:" + "\\", "C:" + "/"]


def shipped_text_files():
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            p = os.path.join(d, f)
            if f.endswith(BINARY_EXT):
                continue
            raw = open(p, "rb").read()
            if b"\0" in raw:
                continue
            yield os.path.relpath(p, ROOT), raw.decode("utf-8", errors="replace")


def test_no_absolute_paths():
    hits = []
    for rel, text in shipped_text_files():
        for pat in PATTERNS:
            if pat in text:
                hits.append(f"{rel}: {pat!r}")
    assert not hits, "absolute paths found:\n" + "\n".join(hits)
