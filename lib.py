"""Shared chunking, BM25, and embedding helpers for the local hybrid search index."""
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Folder to index - override with LOCAL_SEARCH_CONTENT_ROOT to point this at
# any directory of markdown files. This tool has no built-in tie to any
# particular project; the default below is just this author's own setup.
CONTENT_ROOT = Path(
    os.environ.get("LOCAL_SEARCH_CONTENT_ROOT", str(Path.home() / ".knowledge-base-sync" / "mirror"))
)

INDEX_DIR = Path(os.environ.get("LOCAL_SEARCH_INDEX_DIR", str(PROJECT_ROOT / "index")))
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# Folders under CONTENT_ROOT to leave out of the index: one path prefix per
# line, relative to CONTENT_ROOT (e.g. "notes/archive/"); "#" comments and
# blank lines ignored. Per machine, so git-ignored; missing file = index all.
EXCLUDE_FILE = PROJECT_ROOT / "exclude.conf"

CHUNK_TARGET_CHARS = 800
CHUNK_OVERLAP_CHARS = 100

# LKS_CHUNK_CONTEXT=1, read by build_index.py: store the file path, the file's
# title and the section heading with each chunk. Off by default. Without it a
# chunk doesn't say which file it is from, and the later windows of a long
# section lose their heading. Switching it re-embeds every chunk once.
CHUNK_CONTEXT = os.environ.get("LKS_CHUNK_CONTEXT", "") == "1"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _split_sections(text: str) -> list[tuple[str, str]]:
    """(heading, section text) pairs, split at # and ## headings. Text before
    the first heading has an empty heading."""
    sections: list[tuple[str, str]] = []
    heading, current = "", []
    for line in text.splitlines():
        is_heading = re.match(r"^#{1,2}\s", line)
        if is_heading and current:
            sections.append((heading, "\n".join(current)))
            current = []
        if is_heading:
            heading = line.lstrip("# ").strip()
        current.append(line)
    if current:
        sections.append((heading, "\n".join(current)))
    return sections


def chunk_markdown(text: str) -> list[tuple[str, str]]:
    """(section heading, chunk) pairs. Split on top-level/second-level headings,
    then further split long sections into overlapping windows so no chunk is
    too large to embed well."""
    chunks: list[tuple[str, str]] = []
    for heading, section in _split_sections(text):
        section = section.strip()
        if not section:
            continue
        if len(section) <= CHUNK_TARGET_CHARS * 1.5:
            chunks.append((heading, section))
            continue
        start = 0
        while start < len(section):
            end = start + CHUNK_TARGET_CHARS
            chunks.append((heading, section[start:end]))
            if end >= len(section):
                break
            start = end - CHUNK_OVERLAP_CHARS
    return chunks


def chunk_context(rel_path: str, title: str, heading: str) -> str:
    """The line put in front of a chunk when CHUNK_CONTEXT is on."""
    parts = [f"File: {rel_path}"]
    if title:
        parts.append(f"Title: {title}")
    if heading and heading != title:
        parts.append(f"Section: {heading}")
    return ". ".join(parts) + "\n\n"


def searchable_text(record: dict) -> str:
    """What is embedded, keyword-searched, reranked and returned: the chunk,
    after its context if the index was built with one."""
    return record.get("context", "") + record["text"]


def load_excludes(path: Path) -> list[str]:
    if not path.exists():
        return []
    lines = (line.split("#", 1)[0].strip() for line in path.read_text().splitlines())
    return [line for line in lines if line]


def is_excluded(rel_path: str, prefixes: list[str]) -> bool:
    return any(rel_path.startswith(p) for p in prefixes)


def load_corpus() -> list[dict]:
    """Return one dict per chunk: {path, chunk_index, text, hash}, plus context
    when CHUNK_CONTEXT is on."""
    excludes = load_excludes(EXCLUDE_FILE)
    records = []
    for path in sorted(CONTENT_ROOT.rglob("*.md")):
        rel_path = str(path.relative_to(CONTENT_ROOT))
        if is_excluded(rel_path, excludes):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        m = re.search(r"^#\s+(.+)$", text, re.M)
        title = m.group(1).strip() if m else ""
        for i, (heading, chunk) in enumerate(chunk_markdown(text)):
            rec = {"path": rel_path, "chunk_index": i, "text": chunk}
            if CHUNK_CONTEXT:
                rec["context"] = chunk_context(rel_path, title, heading)
            rec["hash"] = hashlib.sha256(searchable_text(rec).encode("utf-8")).hexdigest()[:16]
            records.append(rec)
    return records


class BM25:
    """Standard BM25Okapi, implemented directly (no external dependency)."""

    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs_tokens = docs_tokens
        self.doc_lens = [len(d) for d in docs_tokens]
        self.avg_doc_len = sum(self.doc_lens) / max(len(docs_tokens), 1)
        self.term_freqs: list[Counter] = [Counter(d) for d in docs_tokens]
        df: Counter = Counter()
        for tf in self.term_freqs:
            for term in tf:
                df[term] += 1
        n = len(docs_tokens)
        self.n_docs = n
        self.idf: dict[str, float] = {
            term: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def idf_for_term(self, term: str) -> float:
        """IDF for a term, including ones absent from the whole corpus (df=0).
        Such terms are the rarest possible and must score higher than any
        in-corpus term, not fall back to 0.0 (which would sort as the most
        common term instead of the rarest)."""
        if term in self.idf:
            return self.idf[term]
        return math.log((self.n_docs + 0.5) / 0.5 + 1.0)

    def scores_for_query(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * len(self.docs_tokens)
        for i, tf in enumerate(self.term_freqs):
            dl = self.doc_lens[i]
            score = 0.0
            for term in query_tokens:
                if term not in tf:
                    continue
                idf = self.idf.get(term, 0.0)
                freq = tf[term]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / self.avg_doc_len)
                score += idf * (freq * (self.k1 + 1)) / denom
            scores[i] = score
        return scores


def save_json(obj, name: str):
    (INDEX_DIR / name).write_text(json.dumps(obj))


def load_json(name: str):
    p = INDEX_DIR / name
    if not p.exists():
        return None
    return json.loads(p.read_text())
