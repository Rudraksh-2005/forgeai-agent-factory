from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable

import pandas as pd
from pypdf import PdfReader

from forgeai.models import Chunk, CorpusInventory, DocumentSummary, RetrievalConfig

SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".txt", ".md"}


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_document_text(filepath: Path) -> tuple[str, int, list[str]]:
    """Return (extracted_text, page_or_row_count, columns_if_csv)."""
    ext = filepath.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(filepath))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = _clean_text(raw)
            if cleaned:
                pages.append(f"[Page {idx}]\n{cleaned}")
        return "\n\n".join(pages), len(reader.pages), []

    if ext == ".csv":
        df = pd.read_csv(filepath)
        cols = [str(c) for c in df.columns.tolist()]
        lines = [f"CSV Table ({filepath.name}) Columns: {', '.join(cols)}"]
        for r_idx, row in df.iterrows():
            pairs = [f"{col}: {row[col]}" for col in cols]
            lines.append(f"Row {int(r_idx) + 1} | " + " | ".join(pairs))
        return "\n".join(lines), len(df), cols

    if ext in {".txt", ".md"}:
        text = _clean_text(filepath.read_text(encoding="utf-8", errors="replace"))
        line_count = text.count("\n") + 1 if text else 0
        return text, line_count, []

    return "", 0, []


def inspect_corpus(folder_path: str | Path) -> CorpusInventory:
    root = Path(folder_path)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Document folder not found: {folder_path}")

    docs: list[DocumentSummary] = []
    total_chars = 0
    has_csv = False
    has_pdf = False

    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for fp in files:
        ext = fp.suffix.lower().lstrip(".")
        text, count, cols = read_document_text(fp)
        total_chars += len(text)
        if ext == "csv":
            has_csv = True
        if ext == "pdf":
            has_pdf = True

        preview = text[:900]
        if len(text) > 1800:
            mid = len(text) // 2
            preview += "\n...\n" + text[mid : mid + 450]

        docs.append(
            DocumentSummary(
                filename=fp.name,
                filepath=str(fp.resolve()),
                file_type=ext if ext in {"pdf", "csv", "txt", "md"} else "unknown",
                size_bytes=os.path.getsize(fp),
                page_or_row_count=count,
                columns=cols,
                preview=preview,
            )
        )

    return CorpusInventory(
        folder_path=str(root.resolve()),
        documents=docs,
        total_chars=total_chars,
        has_csv=has_csv,
        has_pdf=has_pdf,
    )


def _split_text_sliding(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    overlap = min(chunk_overlap, max(0, chunk_size // 2))
    chunks: list[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            # Prefer splitting on newline or sentence/word boundary near the end.
            window_start = start + int(chunk_size * 0.45)
            split_pos = -1
            for sep in ("\n\n", "\n", ". ", " "):
                pos = text.rfind(sep, window_start, end)
                if pos != -1:
                    split_pos = pos + len(sep)
                    break
            if split_pos > start:
                end = split_pos

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start

    return chunks


def _split_csv_lines(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Keep CSV header on every chunk so row chunks stay self-contained."""
    lines = text.splitlines()
    if not lines:
        return []
    header = lines[0]
    body = lines[1:]
    if not body:
        return [header]

    chunks: list[str] = []
    cur: list[str] = [header]
    cur_len = len(header) + 1
    overlap_rows = max(1, chunk_overlap // 120)

    for idx, line in enumerate(body):
        if cur_len + len(line) + 1 > chunk_size and len(cur) > 1:
            chunks.append("\n".join(cur))
            tail = cur[1:][-overlap_rows:] if overlap_rows > 0 else []
            cur = [header] + tail
            cur_len = sum(len(x) + 1 for x in cur)
        cur.append(line)
        cur_len += len(line) + 1

    if len(cur) > 1:
        chunks.append("\n".join(cur))
    return chunks


def chunk_corpus(folder_path: str | Path, config: RetrievalConfig) -> list[Chunk]:
    root = Path(folder_path)
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    all_chunks: list[Chunk] = []

    for fp in files:
        text, _, cols = read_document_text(fp)
        if not text:
            continue
        if fp.suffix.lower() == ".csv":
            pieces = _split_csv_lines(text, config.chunk_size, config.chunk_overlap)
        else:
            pieces = _split_text_sliding(text, config.chunk_size, config.chunk_overlap)

        for idx, piece in enumerate(pieces):
            chunk_id = f"{fp.name}::c{idx}"
            all_chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_name=fp.name,
                    chunk_index=idx,
                    text=piece,
                    metadata={
                        "filepath": str(fp.resolve()),
                        "file_type": fp.suffix.lower().lstrip("."),
                        "columns": cols,
                    },
                )
            )
    return all_chunks


def load_all_doc_texts(folder_path: str | Path) -> dict[str, str]:
    root = Path(folder_path)
    out: dict[str, str] = {}
    for fp in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS):
        text, _, _ = read_document_text(fp)
        out[fp.name] = text
    return out
