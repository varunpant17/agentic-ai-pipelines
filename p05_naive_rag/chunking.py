"""Step 1 of RAG: split documents into chunks small enough to embed and to paste into a prompt.

Why chunk at all? An embedding is ONE vector per text. One vector for a whole page blurs many topics
together, so a question about "E07" matches the page only weakly. Smaller pieces -> sharper vectors.
But too small and a chunk loses its meaning ("It costs €149" - what does?). Chunking is a trade-off.

The strategy here (simple, and good for help-centre style docs):
1. Split each markdown document at its `## ` section headings: sections are natural topic boundaries.
2. A section longer than `max_words` is cut into overlapping windows, so no sentence is lost at a cut.
3. Every chunk starts with "Document title > Section" (a *contextual header*): the chunk
   "It costs €149" becomes "Battery care > Charging: ... It costs €149", which embeds far better.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[1] / "data" / "corpus"
MAX_WORDS = 180      # roughly 250 tokens per chunk
OVERLAP_WORDS = 40   # words repeated between neighbouring windows of a long section


@dataclass(frozen=True)
class Chunk:
    id: str        # e.g. "warranty.md#2": stable, so citations and caches can refer to it
    doc: str       # the file name the chunk came from
    section: str   # the section heading
    text: str      # what gets embedded and shown to the model (header included)


def load_corpus(folder: Path = CORPUS_DIR) -> dict[str, str]:
    """{file name: text} for every markdown file, sorted so results are reproducible."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.md"))}


def split_sections(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    """-> (document title, [(section heading, section body), ...])."""
    title_match = re.search(r"^# (.+)$", markdown, flags=re.MULTILINE)
    title = title_match.group(1).strip() if title_match else "Untitled"
    sections: list[tuple[str, str]] = []
    heading, lines = "Introduction", []
    for line in markdown.splitlines():
        if line.startswith("# "):
            continue  # the title is already captured
        if line.startswith("## "):
            if "".join(lines).strip():
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line[3:].strip(), []
        else:
            lines.append(line)
    if "".join(lines).strip():
        sections.append((heading, "\n".join(lines).strip()))
    return title, sections


def windows(words: list[str], size: int = MAX_WORDS, overlap: int = OVERLAP_WORDS) -> list[list[str]]:
    """Cut a word list into windows of `size` words, each starting `size - overlap` after the last."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    if len(words) <= size:
        return [words]
    step = size - overlap
    return [words[i:i + size] for i in range(0, len(words) - overlap, step)]


def chunk_document(name: str, markdown: str) -> list[Chunk]:
    title, sections = split_sections(markdown)
    chunks: list[Chunk] = []
    for heading, body in sections:
        for window in windows(body.split()):
            text = f"{title} > {heading}\n{' '.join(window)}"
            chunks.append(Chunk(id=f"{name}#{len(chunks)}", doc=name, section=heading, text=text))
    return chunks


def chunk_corpus(docs: dict[str, str]) -> list[Chunk]:
    return [chunk for name, text in docs.items() for chunk in chunk_document(name, text)]
