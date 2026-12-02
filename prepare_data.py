import hashlib
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SOURCE = "https://www.gutenberg.org/ebooks/1342"
DOWNLOAD = "https://raw.githubusercontent.com/GITenberg/Pride-and-Prejudice_1342/master/1342-0.txt"


def source_text(content):
    text = content.decode("utf-8-sig")
    start = re.search(r"(?im)^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$", text)
    if start is None:
        raise ValueError("Gutenberg start marker missing")
    end = re.search(r"(?im)^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$", text)
    if end is None or end.start() < start.end():
        raise ValueError("Gutenberg end marker missing")
    return text[start.end():end.start()].strip()


if __name__ == "__main__":
    file = DATA / "pride_and_prejudice.txt"
    raw = file.read_bytes()
    book = source_text(raw)
    manifest = {
        "datasets": [{
            "name": "Pride and Prejudice",
            "version": "Project Gutenberg ebook #1342",
            "source": SOURCE,
            "download": DOWNLOAD,
            "selection": "English UTF-8 text between Gutenberg start and end markers",
            "records": 1,
            "files": [{"path": "data/pride_and_prejudice.txt", "bytes": len(raw),
                       "sha256": hashlib.sha256(raw).hexdigest()}],
            "selected_characters": len(book),
        }]
    }
    (DATA / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
