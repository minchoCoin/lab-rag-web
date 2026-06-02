#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import re
import sqlite3
import sys
import zipfile
from bisect import bisect_right
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET

import numpy as np


DEFAULT_MD_DIR = Path("md")
DEFAULT_PPTX_DIR = Path("pptx")
DEFAULT_DB_PATH = Path("rag.db")
DEFAULT_MODEL_NAME = "BAAI/bge-m3"
EMBEDDING_DTYPE = "float32"

BRACKET_META_RE = re.compile(
    r"^\[(?P<date>\d{8})(?:[_\s-]+(?P<presenter>[^\]]+))?\]\s*(?P<title>.*)$"
)
DATE6_RE = re.compile(r"(?<!\d)(?P<date>\d{6})(?!\d)")
FOLDER_YEAR_MONTH_RE = re.compile(r"(?P<year>\d{4})년(?:\s*(?P<month>\d{1,2})월)?")
IMAGE_LINE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
MARKDOWN_HEADING_RE = re.compile(r"(?m)^[ \t]{0,3}#{1,6}\s+.+$")
PPTX_SLIDE_RE = re.compile(r"ppt/slides/slide(?P<number>\d+)\.xml$")
MARKDOWN_ESCAPE_CHARS = set(r"\`*_{}[]()#+-.!|<>:~")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a SQLite RAG database from Markdown files using BAAI/bge-m3."
    )
    parser.add_argument("--md-dir", type=Path, default=DEFAULT_MD_DIR)
    parser.add_argument("--pptx-dir", type=Path, default=DEFAULT_PPTX_DIR)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-chars", type=int, default=1800)
    parser.add_argument("--chunk-overlap", type=int, default=250)
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=None,
        help="Chunk by tokenizer tokens instead of characters when set.",
    )
    parser.add_argument(
        "--chunk-token-overlap",
        type=int,
        default=150,
        help="Token overlap used with --chunk-tokens. Default: 150",
    )
    parser.add_argument(
        "--chunk-by-heading",
        action="store_true",
        help="Chunk Markdown by # headings; long heading sections still use --chunk-chars.",
    )
    parser.add_argument(
        "--heading-no-limit",
        action="store_true",
        help="With --chunk-by-heading, keep each heading section as one chunk without size limits.",
    )
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--device", default=None, help="Example: cuda, cpu. Default: auto")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load the embedding model from the local Hugging Face cache only.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Index only first N files.")
    parser.add_argument("--rebuild", action="store_true", help="Drop existing DB first.")
    parser.add_argument(
        "--keep-image-links",
        action="store_true",
        help="Keep Markdown image links in chunk text.",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def vector_to_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def clean_text(text: str, keep_image_links: bool) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x0b", " ")
    if not keep_image_links:
        text = IMAGE_LINE_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_for_match(text: str) -> str:
    normalized, _ = normalize_for_match_with_offsets(text)
    return normalized


def normalize_for_match_with_offsets(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    offsets: list[int] = []
    prev_space = False
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text) and text[index + 1] in MARKDOWN_ESCAPE_CHARS:
            index += 1
            continue
        if char.isspace():
            if not prev_space:
                chars.append(" ")
                offsets.append(index)
                prev_space = True
        else:
            chars.append(char.lower())
            offsets.append(index)
            prev_space = False
        index += 1

    start = 0
    end = len(chars)
    while start < end and chars[start] == " ":
        start += 1
    while end > start and chars[end - 1] == " ":
        end -= 1
    return "".join(chars[start:end]), offsets[start:end]


def pptx_path_for_markdown(md_path: Path, md_dir: Path, pptx_dir: Path) -> Path | None:
    relative_path = md_path.relative_to(md_dir).with_suffix(".pptx")
    candidate = pptx_dir / relative_path
    if candidate.is_file():
        return candidate
    return None


def extract_pptx_slide_text_parts(pptx_path: Path) -> list[list[str]]:
    try:
        with zipfile.ZipFile(pptx_path) as archive:
            slide_names = []
            for name in archive.namelist():
                match = PPTX_SLIDE_RE.fullmatch(name)
                if match:
                    slide_names.append((int(match.group("number")), name))
            slide_names.sort()

            slides: list[list[str]] = []
            for _, name in slide_names:
                try:
                    root = ET.fromstring(archive.read(name))
                except ET.ParseError:
                    slides.append([])
                    continue
                parts = [
                    elem.text.strip()
                    for elem in root.iter()
                    if elem.tag.endswith("}t") and elem.text and elem.text.strip()
                ]
                slides.append(parts)
            return slides
    except (OSError, zipfile.BadZipFile):
        return []


def slide_anchor_candidates(parts: list[str]) -> list[str]:
    candidates = []
    for part in parts:
        candidate = normalize_for_match(part)
        if len(candidate) >= 12 and re.search(r"[0-9a-z가-힣]", candidate):
            candidates.append(candidate)

    joined = normalize_for_match("\n".join(parts))
    if len(joined) >= 20:
        candidates.append(joined)

    return sorted(set(candidates), key=len, reverse=True)


def find_slide_starts(text: str, slides: list[list[str]]) -> list[tuple[int, int]]:
    normalized_text, offsets = normalize_for_match_with_offsets(text)
    if not normalized_text or not offsets:
        return []

    slide_starts: list[tuple[int, int]] = []
    cursor = 0
    for slide_number, parts in enumerate(slides, start=1):
        candidates = slide_anchor_candidates(parts)
        found = -1
        matched_len = 0

        for candidate in candidates:
            found = normalized_text.find(candidate, cursor)
            if found >= 0:
                matched_len = len(candidate)
                break

        if found < 0:
            for candidate in candidates:
                found = normalized_text.find(candidate)
                if found >= 0:
                    matched_len = len(candidate)
                    break

        if found < 0:
            continue

        slide_starts.append((offsets[found], slide_number))
        cursor = max(cursor, found + max(1, matched_len // 2))

    slide_starts.sort()
    deduped: list[tuple[int, int]] = []
    seen_pages: set[int] = set()
    for start_char, page in slide_starts:
        if page in seen_pages:
            continue
        deduped.append((start_char, page))
        seen_pages.add(page)
    return deduped


def infer_chunk_start_pages(
    md_path: Path,
    md_dir: Path,
    pptx_dir: Path,
    text: str,
    chunks: list[tuple[int, int, str]],
) -> list[int | None]:
    pptx_path = pptx_path_for_markdown(md_path, md_dir, pptx_dir)
    if pptx_path is None:
        return [None] * len(chunks)

    slides = extract_pptx_slide_text_parts(pptx_path)
    slide_starts = find_slide_starts(text, slides)
    if not slide_starts:
        return [None] * len(chunks)

    start_chars = [start for start, _ in slide_starts]
    pages = [page for _, page in slide_starts]
    chunk_pages: list[int | None] = []
    for start_char, _, _ in chunks:
        index = bisect_right(start_chars, start_char) - 1
        chunk_pages.append(1 if index < 0 else pages[index])
    return chunk_pages


def find_markdown_files(md_dir: Path) -> list[Path]:
    return sorted(path for path in md_dir.rglob("*.md") if path.is_file())


def parse_folder_year_month(relative_path: Path) -> tuple[int | None, int | None]:
    for part in relative_path.parts:
        match = FOLDER_YEAR_MONTH_RE.search(part)
        if match:
            year = int(match.group("year"))
            month = int(match.group("month")) if match.group("month") else None
            return year, month
    return None, None


def parse_metadata(md_path: Path, md_dir: Path) -> dict[str, object]:
    relative_path = md_path.relative_to(md_dir)
    stem = md_path.stem.strip()
    folder_year, folder_month = parse_folder_year_month(relative_path)

    year = folder_year
    month = folder_month
    day: int | None = None
    presenter: str | None = None
    title = stem

    bracket_match = BRACKET_META_RE.match(stem)
    if bracket_match:
        date_text = bracket_match.group("date")
        year = int(date_text[:4])
        month = int(date_text[4:6])
        day = int(date_text[6:8])
        presenter = clean_presenter(bracket_match.group("presenter"))
        title = bracket_match.group("title").strip() or stem
    else:
        date_match = DATE6_RE.search(stem)
        if date_match:
            date_text = date_match.group("date")
            year = 2000 + int(date_text[:2])
            month = int(date_text[2:4])
            day = int(date_text[4:6])
            presenter = infer_presenter_from_stem(stem, date_match.start())

    return {
        "relative_path": str(relative_path),
        "path": str(md_path),
        "folder": str(relative_path.parent),
        "year": year,
        "month": month,
        "day": day,
        "presenter": presenter,
        "title": title,
    }


def clean_presenter(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip()
    return value or None


def infer_presenter_from_stem(stem: str, date_start: int) -> str | None:
    prefix = stem[:date_start].rstrip("_ -")
    parts = [part.strip() for part in re.split(r"[_\s]+", prefix) if part.strip()]
    if not parts:
        return None
    candidate = parts[-1]
    if re.fullmatch(r"[가-힣]{2,5}|[A-Za-z]{2,30}", candidate):
        return candidate
    return None


def split_into_chunks(text: str, max_chars: int, overlap: int) -> list[tuple[int, int, str]]:
    if max_chars <= 0:
        raise ValueError("--chunk-chars must be positive")
    if overlap < 0:
        raise ValueError("--chunk-overlap must be non-negative")
    if overlap >= max_chars:
        raise ValueError("--chunk-overlap must be smaller than --chunk-chars")

    chunks: list[tuple[int, int, str]] = []
    text_len = len(text)
    start = 0

    while start < text_len:
        while start < text_len and text[start].isspace():
            start += 1
        if start >= text_len:
            break

        ideal_end = min(text_len, start + max_chars)
        end = choose_chunk_end(text, start, ideal_end, max_chars)
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append((start, end, chunk_text))

        if end >= text_len:
            break

        next_start = max(start + 1, end - overlap)
        start = next_start

    return chunks


def split_into_token_chunks(
    text: str,
    tokenizer,
    max_tokens: int,
    overlap_tokens: int,
) -> list[tuple[int, int, str]]:
    if max_tokens <= 0:
        raise ValueError("--chunk-tokens must be positive")
    if overlap_tokens < 0:
        raise ValueError("--chunk-token-overlap must be non-negative")
    if overlap_tokens >= max_tokens:
        raise ValueError("--chunk-token-overlap must be smaller than --chunk-tokens")
    if not text.strip():
        return []

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    offsets = [
        (start, end)
        for start, end in encoded["offset_mapping"]
        if end > start
    ]
    if not offsets:
        return []

    chunks: list[tuple[int, int, str]] = []
    token_start = 0
    token_count = len(offsets)

    while token_start < token_count:
        token_end = min(token_count, token_start + max_tokens)
        start_char = offsets[token_start][0]
        end_char = offsets[token_end - 1][1]
        raw_chunk = text[start_char:end_char]
        leading_ws = len(raw_chunk) - len(raw_chunk.lstrip())
        chunk_text = raw_chunk.strip()

        while chunk_text:
            actual_tokens = len(tokenizer(chunk_text, add_special_tokens=False)["input_ids"])
            if actual_tokens <= max_tokens:
                break
            token_end -= max(1, actual_tokens - max_tokens)
            if token_end <= token_start:
                token_end = token_start + 1
            end_char = offsets[token_end - 1][1]
            raw_chunk = text[start_char:end_char]
            leading_ws = len(raw_chunk) - len(raw_chunk.lstrip())
            chunk_text = raw_chunk.strip()
            if token_end <= token_start + 1:
                break

        if chunk_text:
            adjusted_start = start_char + leading_ws
            adjusted_end = adjusted_start + len(chunk_text)
            chunks.append((adjusted_start, adjusted_end, chunk_text))

        if token_end >= token_count:
            break

        token_start = max(token_start + 1, token_end - overlap_tokens)

    return chunks

def split_by_markdown_headings(
    text: str,
    max_chars: int,
    overlap: int,
    no_limit: bool = False,
) -> list[tuple[int, int, str]]:
    if not text.strip():
        return []

    matches = list(MARKDOWN_HEADING_RE.finditer(text))
    if not matches:
        return split_into_chunks(text, max_chars, overlap)

    section_ranges: list[tuple[int, int]] = []
    if matches[0].start() > 0 and text[: matches[0].start()].strip():
        section_ranges.append((0, matches[0].start()))

    for index, match in enumerate(matches):
        section_start = match.start()
        section_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        if text[section_start:section_end].strip():
            section_ranges.append((section_start, section_end))

    chunks: list[tuple[int, int, str]] = []
    for section_start, section_end in section_ranges:
        section_text = text[section_start:section_end].strip()
        leading_ws = len(text[section_start:section_end]) - len(text[section_start:section_end].lstrip())
        adjusted_start = section_start + leading_ws
        adjusted_end = adjusted_start + len(section_text)

        if no_limit or len(section_text) <= max_chars:
            chunks.append((adjusted_start, adjusted_end, section_text))
            continue

        for rel_start, rel_end, chunk_text in split_into_chunks(section_text, max_chars, overlap):
            chunks.append((adjusted_start + rel_start, adjusted_start + rel_end, chunk_text))

    return chunks

def choose_chunk_end(text: str, start: int, ideal_end: int, max_chars: int) -> int:
    if ideal_end >= len(text):
        return len(text)

    min_end = start + max(1, max_chars // 2)
    search_area = text[min_end:ideal_end]
    for separator in ("\n\n", "\n# ", "\n", ". ", "? ", "! "):
        offset = search_area.rfind(separator)
        if offset >= 0:
            return min_end + offset + len(separator)
    return ideal_end


def batched(items: list[str], batch_size: int) -> Iterable[list[str]]:
    for index in range(0, len(items), batch_size):
        yield items[index : index + batch_size]


def load_embedding_model(
    model_name: str,
    device: str | None,
    max_seq_length: int,
    local_files_only: bool,
):
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency: sentence-transformers. Install dependencies with:\n"
            "  pip install -U sentence-transformers torch tqdm"
        ) from exc

    kwargs = {"local_files_only": local_files_only}
    if device:
        kwargs["device"] = device
    model = SentenceTransformer(model_name, **kwargs)
    if hasattr(model, "max_seq_length"):
        model.max_seq_length = max_seq_length
    return model


def encode_texts(
    model,
    texts: list[str],
    batch_size: int,
    show_progress_bar: bool,
) -> np.ndarray:
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=show_progress_bar,
    )
    return np.asarray(embeddings, dtype=np.float32)


def connect_db(db_path: Path, rebuild: bool) -> sqlite3.Connection:
    if rebuild and db_path.exists():
        db_path.unlink()

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL UNIQUE,
            relative_path TEXT NOT NULL UNIQUE,
            folder TEXT,
            year INTEGER,
            month INTEGER,
            day INTEGER,
            presenter TEXT,
            title TEXT NOT NULL,
            title_embedding BLOB NOT NULL,
            embedding_dim INTEGER NOT NULL,
            embedding_dtype TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            content_sha256 TEXT NOT NULL,
            char_count INTEGER NOT NULL,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            indexed_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            start_char INTEGER NOT NULL,
            end_char INTEGER NOT NULL,
            start_page INTEGER,
            char_count INTEGER NOT NULL,
            content TEXT NOT NULL,
            embedding BLOB NOT NULL,
            embedding_dim INTEGER NOT NULL,
            embedding_dtype TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            UNIQUE(document_id, chunk_index)
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            content,
            title,
            presenter,
            relative_path
        );

        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_documents_date
            ON documents(year, month, day);
        CREATE INDEX IF NOT EXISTS idx_documents_presenter
            ON documents(presenter);
        CREATE INDEX IF NOT EXISTS idx_chunks_document
            ON chunks(document_id, chunk_index);
        CREATE INDEX IF NOT EXISTS idx_chunks_start_page
            ON chunks(document_id, start_page);
        """
    )
    ensure_chunk_page_column(conn)


def ensure_chunk_page_column(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
    if "start_page" not in columns:
        conn.execute("ALTER TABLE chunks ADD COLUMN start_page INTEGER")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_chunks_start_page ON chunks(document_id, start_page)"
    )


def reset_index_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DELETE FROM chunks_fts;
        DELETE FROM chunks;
        DELETE FROM documents;
        """
    )


def insert_document(
    conn: sqlite3.Connection,
    metadata: dict[str, object],
    title_embedding: np.ndarray,
    embedding_dim: int,
    embedding_model: str,
    content_sha256: str,
    char_count: int,
    chunk_count: int,
) -> int:
    cursor = conn.execute(
        """
        INSERT INTO documents (
            path, relative_path, folder, year, month, day, presenter, title,
            title_embedding, embedding_dim, embedding_dtype, embedding_model,
            content_sha256, char_count, chunk_count, indexed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            metadata["path"],
            metadata["relative_path"],
            metadata["folder"],
            metadata["year"],
            metadata["month"],
            metadata["day"],
            metadata["presenter"],
            metadata["title"],
            vector_to_blob(title_embedding),
            embedding_dim,
            EMBEDDING_DTYPE,
            embedding_model,
            content_sha256,
            char_count,
            chunk_count,
            utc_now(),
        ),
    )
    return int(cursor.lastrowid)


def insert_chunks(
    conn: sqlite3.Connection,
    document_id: int,
    metadata: dict[str, object],
    chunks: list[tuple[int, int, str]],
    chunk_pages: list[int | None],
    embeddings: np.ndarray,
    embedding_dim: int,
    embedding_model: str,
) -> None:
    rows = []
    fts_rows = []
    for chunk_index, ((start_char, end_char, content), start_page, embedding) in enumerate(
        zip(chunks, chunk_pages, embeddings)
    ):
        rows.append(
            (
                document_id,
                chunk_index,
                start_char,
                end_char,
                start_page,
                len(content),
                content,
                vector_to_blob(embedding),
                embedding_dim,
                EMBEDDING_DTYPE,
                embedding_model,
            )
        )

    conn.executemany(
        """
        INSERT INTO chunks (
            document_id, chunk_index, start_char, end_char, start_page, char_count,
            content, embedding, embedding_dim, embedding_dtype, embedding_model
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )

    chunk_ids = [
        row[0]
        for row in conn.execute(
            "SELECT id FROM chunks WHERE document_id = ? ORDER BY chunk_index",
            (document_id,),
        ).fetchall()
    ]

    for chunk_id, (_, _, content) in zip(chunk_ids, chunks):
        fts_rows.append(
            (
                chunk_id,
                content,
                metadata["title"],
                metadata["presenter"],
                metadata["relative_path"],
            )
        )

    conn.executemany(
        """
        INSERT INTO chunks_fts(rowid, content, title, presenter, relative_path)
        VALUES (?, ?, ?, ?, ?)
        """,
        fts_rows,
    )


def build_database(args: argparse.Namespace) -> int:
    md_dir = args.md_dir.resolve()
    pptx_dir = args.pptx_dir.resolve()
    db_path = args.db_path.resolve()

    if not md_dir.is_dir():
        print(f"Markdown directory does not exist: {md_dir}", file=sys.stderr)
        return 2

    md_files = find_markdown_files(md_dir)
    if args.limit is not None:
        md_files = md_files[: args.limit]

    if not md_files:
        print(f"No Markdown files found under {md_dir}", file=sys.stderr)
        return 2

    print(f"Loading embedding model: {args.model_name}")
    model = load_embedding_model(
        args.model_name,
        args.device,
        args.max_seq_length,
        args.local_files_only,
    )

    conn = connect_db(db_path, args.rebuild)
    init_schema(conn)
    reset_index_tables(conn)

    title_texts: list[str] = []
    documents: list[
        tuple[Path, dict[str, object], str, list[tuple[int, int, str]], list[int | None]]
    ] = []

    print(f"Reading Markdown files: {len(md_files)}")
    for md_path in md_files:
        raw_text = md_path.read_text(encoding="utf-8", errors="replace")
        text = clean_text(raw_text, keep_image_links=args.keep_image_links)
        metadata = parse_metadata(md_path.resolve(), md_dir)
        if args.chunk_tokens is not None:
            chunks = split_into_token_chunks(
                text,
                model.tokenizer,
                args.chunk_tokens,
                args.chunk_token_overlap,
            )
        elif args.chunk_by_heading:
            chunks = split_by_markdown_headings(
                text,
                args.chunk_chars,
                args.chunk_overlap,
                args.heading_no_limit,
            )
        else:
            chunks = split_into_chunks(text, args.chunk_chars, args.chunk_overlap)
        chunk_pages = infer_chunk_start_pages(md_path, md_dir, pptx_dir, text, chunks)
        title_texts.append(str(metadata["title"]))
        documents.append((md_path, metadata, text, chunks, chunk_pages))

    print("Encoding document titles")
    title_embeddings = encode_texts(
        model,
        title_texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
    )
    embedding_dim = int(title_embeddings.shape[1])

    total_chunks = sum(len(chunks) for _, _, _, chunks, _ in documents)
    print(f"Encoding chunks: {total_chunks}")

    indexed_docs = 0
    indexed_chunks = 0
    with conn:
        for doc_index, ((md_path, metadata, text, chunks, chunk_pages), title_embedding) in enumerate(
            zip(documents, title_embeddings),
            start=1,
        ):
            chunk_texts = [chunk_text for _, _, chunk_text in chunks]
            chunk_embeddings = encode_texts(
                model,
                chunk_texts,
                batch_size=args.batch_size,
                show_progress_bar=False,
            )
            document_id = insert_document(
                conn=conn,
                metadata=metadata,
                title_embedding=title_embedding,
                embedding_dim=embedding_dim,
                embedding_model=args.model_name,
                content_sha256=sha256_text(text),
                char_count=len(text),
                chunk_count=len(chunks),
            )
            insert_chunks(
                conn=conn,
                document_id=document_id,
                metadata=metadata,
                chunks=chunks,
                chunk_pages=chunk_pages,
                embeddings=chunk_embeddings,
                embedding_dim=embedding_dim,
                embedding_model=args.model_name,
            )
            indexed_docs += 1
            indexed_chunks += len(chunks)
            print(
                f"[{doc_index}/{len(documents)}] "
                f"{metadata['relative_path']} - chunks: {len(chunks)}"
            )

        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            ("embedding_model", args.model_name),
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            ("embedding_dim", str(embedding_dim)),
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            ("built_at", utc_now()),
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            ("source_md_dir", str(md_dir)),
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            ("source_pptx_dir", str(pptx_dir)),
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            ("chunk_start_page", "pptx_slide_text_match"),
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            ("chunking_strategy", "token" if args.chunk_tokens is not None else "markdown_heading_no_limit" if args.chunk_by_heading and args.heading_no_limit else "markdown_heading" if args.chunk_by_heading else "fixed"),
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            ("chunk_chars", str(args.chunk_chars)),
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            ("chunk_overlap", str(args.chunk_overlap)),
        )
        if args.chunk_tokens is not None:
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                ("chunk_tokens", str(args.chunk_tokens)),
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                ("chunk_token_overlap", str(args.chunk_token_overlap)),
            )
        if args.chunk_by_heading:
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                ("heading_no_limit", str(args.heading_no_limit)),
            )

    print()
    print(f"Database       : {db_path}")
    print(f"Documents      : {indexed_docs}")
    print(f"Chunks         : {indexed_chunks}")
    print(f"Embedding model: {args.model_name}")
    print(f"Embedding dim  : {embedding_dim}")
    return 0


def main() -> int:
    args = parse_args()
    return build_database(args)


if __name__ == "__main__":
    raise SystemExit(main())
