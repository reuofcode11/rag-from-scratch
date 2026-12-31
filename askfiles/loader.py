"""Load documents (.txt, .md, .pdf) and split them into chunks."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import CHUNK_OVERLAP, CHUNK_WORDS
from .utils import warn


@dataclass
class Chunk:
    source: str                 # file name the chunk came from
    position: int               # chunk number inside that file
    text: str
    page: Optional[int] = None  # page number (PDF files only)


def read_pdf(path):
    """Return [(page_number, text), ...]. Returns [] (with a warning) if the PDF can't be read."""
    try:
        from pypdf import PdfReader
    except ImportError:
        warn(f"skipping {path.name}: install 'pypdf' to read PDF files.")
        return []
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            warn(f"skipping {path.name}: the PDF is password protected.")
            return []
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                pages.append((number, page.extract_text() or ""))
            except Exception as error:  # pypdf raises many different error types
                warn(f"{path.name} page {number} could not be read ({error}).")
        if not any(text.strip() for _, text in pages):
            warn(f"{path.name} has no extractable text (scanned PDF?).")
        return pages
    except Exception as error:
        warn(f"skipping {path.name}: cannot read PDF ({error}).")
        return []


def unmarked_utf16(data):
    """Return "utf-16-le" or "utf-16-be" for UTF-16 without a byte order mark, else None.

    Spaces, digits and newlines give such a file many zero bytes, all on the same
    side of their pairs. A stray zero byte or two in another encoding does not.
    """
    zeros = [i % 2 for i, byte in enumerate(data) if byte == 0]
    if len(data) % 2 or len(zeros) < 2 or len(zeros) * 50 < len(data):
        return None
    odd = sum(zeros) / len(zeros)
    if odd >= 0.9:
        return "utf-16-le"
    return "utf-16-be" if odd <= 0.1 else None


def read_text_file(path, name):
    """Decode a text file without silently dropping characters."""
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    encoding = unmarked_utf16(data)
    if encoding:
        warn(f"{name} looks like UTF-16 without a marker. Check the result.")
        return data.decode(encoding, errors="replace")
    text = data.decode("utf-8-sig", errors="replace")
    bad = text.count("\ufffd")
    if not bad:
        return text
    good = sum(ord(char) > 127 for char in text) - bad
    if bad > good:  # most non-English characters failed: the usual older Arabic Windows encoding
        warn(f"{name} is not UTF-8; reading it as Windows-1256. Check the result.")
        return data.decode("cp1256", errors="replace")
    warn(f"{name} has {bad} unreadable characters.")
    return text


def load_documents(folder):
    """Return {file_name: [(page_or_None, text), ...]} for every supported, readable file."""
    folder = Path(folder)
    docs = {}
    for path in sorted(folder.rglob("*")):
        suffix = path.suffix.lower()
        if not path.is_file() or suffix not in {".txt", ".md", ".pdf"}:
            continue
        name = str(path.relative_to(folder))
        if suffix == ".pdf":
            pages = read_pdf(path)
        else:
            try:
                pages = [(None, read_text_file(path, name))]
            except OSError as error:
                warn(f"skipping {name}: cannot read file ({error}).")
                continue
        pages = [(page, text) for page, text in pages if text.strip()]
        if pages:
            docs[name] = pages
    return docs


LIST_LINE = re.compile(r"\s*([-*•]|\d+[.)])\s")


def split_words(text):
    """Split into words, keeping the line breaks around list items.

    The break is stored in front of the word that starts the line, so it does not
    count as a word and ordinary paragraphs are unchanged.
    """
    words, after_item = [], False
    for line in text.splitlines():
        found = line.split()
        if not found:
            continue
        is_item = bool(LIST_LINE.match(line))
        continues = after_item and not is_item and line[0].isspace()  # an indented line belongs to its item
        if words and (is_item or after_item) and not continues:
            found[0] = "\n" + found[0]
        words += found
        after_item = is_item or continues
    return words


def join_words(words):
    return " ".join(words).replace(" \n", "\n").lstrip("\n")


def chunk_text(text, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    """Split text into chunks of `size` words; neighbours share `overlap` words."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = split_words(text)
    if not words:
        return []
    if len(words) <= size:
        return [join_words(words)]
    chunks, step = [], size - overlap
    for start in range(0, len(words), step):
        chunks.append(join_words(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def build_chunks(docs, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    """Chunk every page separately, so each chunk knows its page number."""
    chunks = []
    for name, pages in docs.items():
        position = 0
        for page, text in pages:
            for piece in chunk_text(text, size, overlap):
                chunks.append(Chunk(name, position, piece, page))
                position += 1
    return chunks


def describe(chunk):
    """Human-readable citation: 'file.pdf, page 3' or just 'file.txt'."""
    return f"{chunk.source}, page {chunk.page}" if chunk.page else chunk.source
