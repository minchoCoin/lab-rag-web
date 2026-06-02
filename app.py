from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MD_DIR = BASE_DIR / "md"
PDF_DIR = BASE_DIR / "pdf"
STATIC_DIR = BASE_DIR / "static"
MODEL_NAME = "BAAI/bge-m3"
MAX_SEQ_LENGTH = 8192
EMBEDDING_DTYPE = np.float32
CODEX_TIMEOUT_SECONDS = 120

app = FastAPI(title="Lab Seminar RAG", version="0.1.0")
app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")
app.mount("/md", StaticFiles(directory=MD_DIR), name="md")
app.mount("/pdf", StaticFiles(directory=PDF_DIR), name="pdf")


class Filters(BaseModel):
    year: int | None = None
    month: int | None = None
    day: int | None = None
    presenter: str | None = None
    seminar_type: str | None = None


class SearchRequest(BaseModel):
    db: str = "rag_512.db"
    query: str = Field(min_length=1)
    mode: Literal["vector", "columns", "hybrid"] = "hybrid"
    query_mode: Literal["manual", "refine"] = "manual"
    top_k: int = Field(default=8, ge=1, le=30)
    filters: Filters = Field(default_factory=Filters)
    document_path: str | None = None
    infer_metadata: bool = True


class ChatRequest(SearchRequest):
    pass


@dataclass
class VectorIndex:
    signature: tuple[int, int]
    ids: np.ndarray
    matrix: np.ndarray
    rows: list[dict[str, Any]]


_vector_cache: dict[str, VectorIndex] = {}


def db_path(db_name: str) -> Path:
    name = Path(db_name).name
    path = BASE_DIR / name
    if name != db_name or not name.endswith(".db") or not path.exists():
        raise HTTPException(status_code=404, detail=f"Unknown database: {db_name}")
    return path


@contextmanager
def connect(db_name: str):
    conn = sqlite3.connect(db_path(db_name))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def table_has_column(db_name: str, table: str, column: str) -> bool:
    with connect(db_name) as conn:
        return any(row[1] == column for row in conn.execute(f"PRAGMA table_info({table})"))


def optional_column_expr(
    db_name: str,
    table: str,
    column: str,
    alias: str,
    default: str = "NULL",
) -> str:
    if table_has_column(db_name, table, column):
        return f"{alias}.{column} AS {column}"
    return f"{default} AS {column}"


def available_databases() -> list[str]:
    names = sorted(path.name for path in BASE_DIR.glob("rag*.db") if path.is_file())
    preferred = ["rag_512.db", "rag_256.db", "rag_128.db", "rag_1024.db", "rag_page.db"]
    return [name for name in preferred if name in names] + [
        name for name in names if name not in preferred
    ]


@lru_cache(maxsize=1)
def embedding_model():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    if hasattr(model, "max_seq_length"):
        model.max_seq_length = MAX_SEQ_LENGTH
    return model


def encode_query(text: str) -> np.ndarray:
    model = embedding_model()
    vector = model.encode(
        [text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    return np.asarray(vector, dtype=EMBEDDING_DTYPE)


def vector_index(db_name: str) -> VectorIndex:
    path = db_path(db_name)
    signature = (path.stat().st_mtime_ns, path.stat().st_size)
    cached = _vector_cache.get(path.name)
    if cached and cached.signature == signature:
        return cached

    rows: list[dict[str, Any]] = []
    vectors: list[np.ndarray] = []
    seminar_type_expr = optional_column_expr(path.name, "documents", "seminar_type", "d")
    start_page_expr = optional_column_expr(path.name, "chunks", "start_page", "c")
    with connect(path.name) as conn:
        for row in conn.execute(
            f"""
            SELECT
                c.id AS chunk_id, c.chunk_index, c.start_char, c.end_char,
                {start_page_expr}, c.char_count, c.content, c.embedding,
                d.id AS document_id, d.relative_path, d.folder, {seminar_type_expr},
                d.year, d.month, d.day, d.presenter, d.title
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY c.id
            """
        ):
            item = dict(row)
            blob = item.pop("embedding")
            vectors.append(np.frombuffer(blob, dtype=EMBEDDING_DTYPE))
            rows.append(item)

    if not vectors:
        raise HTTPException(status_code=500, detail="Database has no chunk embeddings")

    matrix = np.vstack(vectors).astype(EMBEDDING_DTYPE, copy=False)
    ids = np.asarray([row["chunk_id"] for row in rows], dtype=np.int64)
    index = VectorIndex(signature=signature, ids=ids, matrix=matrix, rows=rows)
    _vector_cache[path.name] = index
    return index


def row_matches_filters(row: dict[str, Any], filters: Filters, document_path: str | None = None) -> bool:
    if document_path and row.get("relative_path") != document_path:
        return False
    if filters.year is not None and row.get("year") != filters.year:
        return False
    if filters.month is not None and row.get("month") != filters.month:
        return False
    if filters.day is not None and row.get("day") != filters.day:
        return False
    if filters.presenter:
        presenter = str(row.get("presenter") or "").lower()
        if filters.presenter.lower() not in presenter:
            return False
    if filters.seminar_type:
        seminar_type = str(row.get("seminar_type") or "").lower()
        if filters.seminar_type.lower() != seminar_type:
            return False
    return True


def filter_sql(
    filters: Filters,
    alias: str = "d",
    document_path: str | None = None,
    db_name: str | None = None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if document_path:
        clauses.append(f"{alias}.relative_path = ?")
        params.append(document_path)
    if filters.year is not None:
        clauses.append(f"{alias}.year = ?")
        params.append(filters.year)
    if filters.month is not None:
        clauses.append(f"{alias}.month = ?")
        params.append(filters.month)
    if filters.day is not None:
        clauses.append(f"{alias}.day = ?")
        params.append(filters.day)
    if filters.presenter:
        clauses.append(f"COALESCE({alias}.presenter, '') LIKE ?")
        params.append(f"%{filters.presenter}%")
    if filters.seminar_type and db_name and table_has_column(db_name, "documents", "seminar_type"):
        clauses.append(f"{alias}.seminar_type = ?")
        params.append(filters.seminar_type)
    return (" AND " + " AND ".join(clauses), params) if clauses else ("", params)


def request_document_path(document_path: str | None) -> str | None:
    if not document_path:
        return None
    safe_md_path(document_path)
    return document_path


DATE_PATTERNS = [
    re.compile(r"(?P<year>20\d{2})\s*년\s*(?P<month>\d{1,2})\s*월\s*(?P<day>\d{1,2})\s*일?"),
    re.compile(r"(?P<year>20\d{2})\s*[-./,]\s*(?P<month>\d{1,2})\s*[-./,]\s*(?P<day>\d{1,2})"),
    re.compile(r"(?<!\d)(?P<year>20\d{2})(?P<month>\d{2})(?P<day>\d{2})(?!\d)"),
]
YEAR_PATTERN = re.compile(r"(?<!\d)(?P<year>20\d{2})\s*년?(?!\d)")


def parse_query_date(query: str) -> Filters:
    for pattern in DATE_PATTERNS:
        match = pattern.search(query)
        if not match:
            continue
        year = int(match.group("year"))
        month = int(match.group("month"))
        day = int(match.group("day"))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return Filters(year=year, month=month, day=day)

    match = YEAR_PATTERN.search(query)
    if match:
        return Filters(year=int(match.group("year")))
    return Filters()


def known_presenters(db_name: str) -> list[str]:
    with connect(db_name) as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT TRIM(presenter) AS presenter
            FROM documents
            WHERE presenter IS NOT NULL AND TRIM(presenter) != ''
            """
        ).fetchall()
    return sorted((row["presenter"] for row in rows), key=len, reverse=True)


def infer_query_presenter(db_name: str | None, query: str) -> str | None:
    if not db_name:
        return None
    compact_query = re.sub(r"\s+", "", query)
    for presenter in known_presenters(db_name):
        if presenter in query or re.sub(r"\s+", "", presenter) in compact_query:
            return presenter
    return None


def merge_query_filters(
    filters: Filters,
    query: str,
    db_name: str | None = None,
    infer_metadata: bool = True,
) -> Filters:
    inferred = parse_query_date(query) if infer_metadata else Filters()
    inferred_presenter = infer_query_presenter(db_name, query) if infer_metadata else None
    return Filters(
        year=filters.year if filters.year is not None else inferred.year,
        month=filters.month if filters.month is not None else inferred.month,
        day=filters.day if filters.day is not None else inferred.day,
        presenter=filters.presenter or inferred_presenter,
        seminar_type=filters.seminar_type,
    )


def make_result(row: dict[str, Any], score: float, search_type: str) -> dict[str, Any]:
    content = row.get("content") or ""
    return {
        "score": float(score),
        "search_type": search_type,
        "chunk_id": row["chunk_id"],
        "document_id": row["document_id"],
        "chunk_index": row["chunk_index"],
        "title": row["title"],
        "presenter": row.get("presenter"),
        "year": row.get("year"),
        "month": row.get("month"),
        "day": row.get("day"),
        "folder": row.get("folder"),
        "seminar_type": row.get("seminar_type"),
        "relative_path": row["relative_path"],
        "start_char": row.get("start_char"),
        "end_char": row.get("end_char"),
        "start_page": row.get("start_page"),
        "char_count": row.get("char_count"),
        "snippet": snippet(content),
        "content": content,
    }


def snippet(text: str, max_len: int = 520) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "..."


def vector_search(req: SearchRequest, limit: int | None = None) -> list[dict[str, Any]]:
    index = vector_index(req.db)
    query_vector = encode_query(req.query)
    scores = index.matrix @ query_vector
    effective_filters = merge_query_filters(req.filters, req.query, req.db, req.infer_metadata)
    document_path = request_document_path(req.document_path)
    candidate_indexes = [
        idx
        for idx, row in enumerate(index.rows)
        if row_matches_filters(row, effective_filters, document_path)
    ]
    if not candidate_indexes:
        return []

    candidate_scores = scores[candidate_indexes]
    take = min(limit or req.top_k, len(candidate_indexes))
    if take <= 0:
        return []
    local = np.argpartition(-candidate_scores, take - 1)[:take]
    ordered = local[np.argsort(-candidate_scores[local])]

    results = []
    for local_idx in ordered:
        row_idx = candidate_indexes[int(local_idx)]
        results.append(make_result(index.rows[row_idx], float(scores[row_idx]), "vector"))
    return results


def column_search(req: SearchRequest, limit: int | None = None) -> list[dict[str, Any]]:
    limit = limit or req.top_k
    like = f"%{req.query}%"
    inferred_date = parse_query_date(req.query) if req.infer_metadata else Filters()
    effective_filters = merge_query_filters(req.filters, req.query, req.db, req.infer_metadata)
    document_path = request_document_path(req.document_path)
    where_filters, params = filter_sql(effective_filters, document_path=document_path, db_name=req.db)
    has_metadata_filter = (
        effective_filters.year is not None
        or effective_filters.month is not None
        or effective_filters.day is not None
        or bool(effective_filters.presenter)
        or bool(effective_filters.seminar_type)
    )

    search_clauses = [
        "d.title LIKE ?",
        "COALESCE(d.presenter, '') LIKE ?",
        "d.relative_path LIKE ?",
        "COALESCE(d.folder, '') LIKE ?",
        "CAST(COALESCE(d.year, '') AS TEXT) LIKE ?",
        "CAST(COALESCE(d.month, '') AS TEXT) LIKE ?",
        "CAST(COALESCE(d.day, '') AS TEXT) LIKE ?",
        "c.content LIKE ?",
    ]
    search_params: list[Any] = [like, like, like, like, like, like, like, like]
    seminar_type_expr = optional_column_expr(req.db, "documents", "seminar_type", "d")
    start_page_expr = optional_column_expr(req.db, "chunks", "start_page", "c")
    if table_has_column(req.db, "documents", "seminar_type"):
        search_clauses.append("COALESCE(d.seminar_type, '') LIKE ?")
        search_params.append(like)
    if inferred_date.year is not None:
        search_clauses.append("d.year = ?")
        search_params.append(inferred_date.year)
    if inferred_date.month is not None:
        search_clauses.append("d.month = ?")
        search_params.append(inferred_date.month)
    if inferred_date.day is not None:
        search_clauses.append("d.day = ?")
        search_params.append(inferred_date.day)
    if has_metadata_filter or document_path:
        search_clauses.append("1 = 1")

    first_chunk_only = "AND c.chunk_index = 0" if has_metadata_filter and not document_path else ""
    sql = f"""
        SELECT
            c.id AS chunk_id, c.chunk_index, c.start_char, c.end_char,
            {start_page_expr}, c.char_count, c.content,
            d.id AS document_id, d.relative_path, d.folder, {seminar_type_expr},
            d.year, d.month, d.day, d.presenter, d.title
        FROM documents d
        JOIN chunks c ON c.document_id = d.id
        WHERE ({" OR ".join(search_clauses)})
        {where_filters}
        {first_chunk_only}
        ORDER BY d.year DESC, d.month DESC, d.day DESC, d.title, c.chunk_index
        LIMIT ?
    """
    with connect(req.db) as conn:
        rows = [dict(row) for row in conn.execute(sql, search_params + params + [limit])]
    return [make_result(row, 1.0 / (idx + 1), "columns") for idx, row in enumerate(rows)]


def run_search(req: SearchRequest) -> list[dict[str, Any]]:
    if req.mode == "vector":
        return vector_search(req)
    if req.mode == "columns":
        return column_search(req)

    vector_results = vector_search(req, limit=req.top_k * 2)
    column_results = column_search(req, limit=req.top_k * 2)
    merged: dict[int, dict[str, Any]] = {}

    for rank, result in enumerate(vector_results, start=1):
        item = dict(result)
        item["score"] = float(result["score"]) + 1.0 / (rank + 10)
        item["search_type"] = "hybrid:vector"
        merged[item["chunk_id"]] = item

    for rank, result in enumerate(column_results, start=1):
        item = merged.get(result["chunk_id"], dict(result))
        item["score"] = float(item.get("score", 0.0)) + 1.0 / rank
        item["search_type"] = (
            "hybrid:both" if result["chunk_id"] in merged else "hybrid:columns"
        )
        merged[item["chunk_id"]] = item

    return sorted(merged.values(), key=lambda row: row["score"], reverse=True)[: req.top_k]


def safe_md_path(relative_path: str) -> Path:
    path = (MD_DIR / relative_path).resolve()
    if MD_DIR.resolve() not in path.parents and path != MD_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid Markdown path")
    if not path.is_file() or path.suffix.lower() != ".md":
        raise HTTPException(status_code=404, detail="Markdown file not found")
    return path


def safe_pdf_path_from_md(relative_path: str) -> tuple[Path, str]:
    safe_md_path(relative_path)
    pdf_relative_path = str(Path(relative_path).with_suffix(".pdf"))
    path = (PDF_DIR / pdf_relative_path).resolve()
    if PDF_DIR.resolve() not in path.parents and path != PDF_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid PDF path")
    if not path.is_file() or path.suffix.lower() != ".pdf":
        raise HTTPException(status_code=404, detail="PDF file not found")
    return path, pdf_relative_path


def model_payload(model: BaseModel) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def clamp_top_k(value: Any, fallback: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return fallback
    return max(1, min(30, parsed))


def normalize_filters(value: Any) -> Filters:
    if not isinstance(value, dict):
        return Filters()

    cleaned: dict[str, Any] = {}
    for key in ("year", "month", "day"):
        raw = value.get(key)
        if raw in (None, "", "null"):
            cleaned[key] = None
            continue
        try:
            cleaned[key] = int(raw)
        except (TypeError, ValueError):
            cleaned[key] = None

    presenter = value.get("presenter")
    cleaned["presenter"] = str(presenter).strip() if presenter not in (None, "") else None
    seminar_type = value.get("seminar_type")
    if seminar_type in {"lab_seminar", "education_seminar", "thesis", "other"}:
        cleaned["seminar_type"] = seminar_type
    else:
        cleaned["seminar_type"] = None
    return Filters(**cleaned)


def validate_refined_filters(db_name: str, filters: Filters) -> Filters:
    if not filters.presenter:
        return filters

    requested = re.sub(r"\s+", "", filters.presenter).lower()
    for presenter in known_presenters(db_name):
        compact = re.sub(r"\s+", "", presenter).lower()
        if requested == compact or requested in compact:
            return Filters(
                year=filters.year,
                month=filters.month,
                day=filters.day,
                presenter=presenter,
                seminar_type=filters.seminar_type,
            )

    return Filters(
        year=filters.year,
        month=filters.month,
        day=filters.day,
        seminar_type=filters.seminar_type,
    )


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Codex did not return a JSON object")
    return json.loads(cleaned[start : end + 1])


def run_codex_exec(prompt: str) -> tuple[int, str, str]:
    with tempfile.NamedTemporaryFile("r+", encoding="utf-8", suffix=".txt") as output:
        completed = subprocess.run(
            [
                "codex",
                "exec",
                "--cd",
                str(BASE_DIR),
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "--ephemeral",
                "--color",
                "never",
                "--output-last-message",
                output.name,
                "-",
            ],
            input=prompt,
            text=True,
            capture_output=True,
            timeout=CODEX_TIMEOUT_SECONDS,
            check=False,
        )
        output.seek(0)
        answer = output.read().strip()
    return completed.returncode, answer, completed.stderr


def refine_search_request(req: SearchRequest) -> tuple[SearchRequest, dict[str, Any]]:
    if req.query_mode == "manual":
        return req, {"mode": "manual"}

    prompt = f"""You are a query planner for a lab seminar RAG search system.
Convert the user's prompt into a safe structured retrieval plan.
Return only one JSON object. Do not include Markdown, comments, SQL, or extra text.

The application has a SQLite-backed RAG database with this schema shape:
- documents(year, month, day, presenter, seminar_type, title, folder, relative_path)
- chunks(content, embedding)

Search modes:
- "vector": use semantic chunk embedding search.
- "columns": use document metadata and exact text matching.
- "hybrid": combine vector and column search.

Rules:
- Rewrite long prompts into concise retrieval terms.
- For job postings, resumes, project descriptions, or long requirements, focus the query on skills, methods, domains, model families, hardware, datasets, and research topics.
- Do not treat dates, company names, locations, or people inside a pasted job posting as seminar metadata unless the user explicitly asks to filter seminars by them.
- Use metadata filters only when the user clearly asks for seminar year, month, day, presenter, or seminar type.
- seminar_type must be one of "lab_seminar", "education_seminar", "thesis", or "other" when used.
- Use null for unknown filter fields.
- Keep top_k between 1 and 30.
- Never generate raw SQL. The backend will execute only the JSON plan with bound parameters.

Current UI search mode: {req.mode}
Current UI top_k: {req.top_k}

Required JSON shape:
{{
  "query": "short query for retrieval",
  "mode": "vector" | "columns" | "hybrid",
  "filters": {{"year": null, "month": null, "day": null, "presenter": null, "seminar_type": null}},
  "top_k": {req.top_k},
  "reason": "brief English reason for the plan"
}}

User prompt:
{req.query}
"""

    try:
        returncode, output, stderr = run_codex_exec(prompt)
        if returncode != 0 and not output:
            raise RuntimeError(stderr[-1000:] or f"codex exited with {returncode}")
        plan = extract_json_object(output)
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        fallback = model_payload(req)
        fallback["query_mode"] = "manual"
        return SearchRequest(**fallback), {
            "mode": "refine",
            "status": "failed",
            "original_query": req.query,
            "query": req.query,
            "search_mode": req.mode,
            "filters": model_payload(req.filters),
            "top_k": req.top_k,
            "reason": f"Refinement failed; manual search was used. {exc}",
        }

    query = str(plan.get("query") or req.query).strip() or req.query
    search_mode = str(plan.get("mode") or req.mode).strip().lower()
    if search_mode not in {"vector", "columns", "hybrid"}:
        search_mode = req.mode
    filters = validate_refined_filters(req.db, normalize_filters(plan.get("filters")))
    top_k = clamp_top_k(plan.get("top_k"), req.top_k)

    refined_data = model_payload(req)
    refined_data.update(
        {
            "query": query,
            "mode": search_mode,
            "query_mode": "manual",
            "top_k": top_k,
            "filters": filters,
            "infer_metadata": False,
        }
    )
    refined_req = SearchRequest(**refined_data)
    return refined_req, {
        "mode": "refine",
        "status": "ok",
        "original_query": req.query,
        "query": query,
        "search_mode": search_mode,
        "filters": model_payload(filters),
        "top_k": top_k,
        "reason": str(plan.get("reason") or "").strip(),
    }


def build_answer(query: str, results: list[dict[str, Any]]) -> str:
    if not results:
        return "선택한 DB에서 관련 정보를 찾지 못했습니다. DB나 검색 방식을 바꿔서 다시 시도해 보세요."

    lines = [f"질문: {query}", "", "관련성이 높은 세미나 자료입니다."]
    for idx, row in enumerate(results[:5], start=1):
        date = "-".join(
            str(value).zfill(2) if pos else str(value)
            for pos, value in enumerate([row.get("year"), row.get("month"), row.get("day")])
            if value is not None
        ) or "date unknown"
        presenter = row.get("presenter") or "presenter unknown"
        lines.append(
            f"{idx}. {row['title']} ({date}, {presenter})\n"
            f"   path: {row['relative_path']}\n"
            f"   evidence: {row['snippet']}"
        )
    return "\n".join(lines)


def codex_answer(query: str, db_name: str, mode: str, results: list[dict[str, Any]]) -> str:
    if not results:
        return build_answer(query, results)

    context_blocks = []
    for idx, row in enumerate(results[:8], start=1):
        context_blocks.append(
            "\n".join(
                [
                    f"[{idx}] title: {row['title']}",
                    f"path: {row['relative_path']}",
                    f"presenter: {row.get('presenter') or 'unknown'}",
                    f"seminar_type: {row.get('seminar_type') or 'unknown'}",
                    f"date: {row.get('year') or 'unknown'}-{row.get('month') or '??'}-{row.get('day') or '??'}",
                    f"chunk_index: {row['chunk_index']}",
                    f"search_type: {row['search_type']}",
                    f"score: {row['score']:.4f}",
                    "content:",
                    row["content"][:5000],
                ]
            )
        )

    prompt = f"""You are the answer generator for the lab_seminar RAG website.
Answer in Korean. Use only the search-result context below as evidence.
Do not use the file system, shell commands, external search tools, or unstated knowledge.
If the evidence is not present in the context, say that it is not available.
End the answer with a short list of the evidence numbers and file paths you used.

DB: {db_name}
Search mode: {mode}
User question: {query}

Context:
{chr(10).join(context_blocks)}
"""

    try:
        returncode, answer, stderr = run_codex_exec(prompt)
    except subprocess.TimeoutExpired:
        return (
            "Codex 답변 생성 시간이 초과되었습니다. 아래 검색 결과를 기준으로 확인하세요.\n\n"
            + build_answer(query, results)
        )
    except FileNotFoundError:
        return (
            "codex CLI를 찾을 수 없습니다. 아래 검색 결과를 기준으로 확인하세요.\n\n"
            + build_answer(query, results)
        )

    if answer:
        return answer

    if returncode != 0:
        return (
            "Codex 답변 생성에 실패했습니다. 아래 검색 결과를 기준으로 확인하세요.\n\n"
            + build_answer(query, results)
            + f"\n\ncodex stderr:\n{stderr[-1200:]}"
        )
    return build_answer(query, results)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/databases")
def databases() -> dict[str, Any]:
    items = []
    for name in available_databases():
        with connect(name) as conn:
            meta = dict(conn.execute("SELECT key, value FROM meta"))
            docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        items.append(
            {
                "name": name,
                "documents": docs,
                "chunks": chunks,
                "strategy": meta.get("chunking_strategy"),
                "chunk_tokens": meta.get("chunk_tokens"),
                "heading_no_limit": meta.get("heading_no_limit"),
            }
        )
    return {"databases": items}


@app.get("/api/documents")
def documents(
    db: str = Query(default="rag_512.db"),
    q: str = Query(default=""),
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    like = f"%{q}%"
    has_seminar_type = table_has_column(db, "documents", "seminar_type")
    seminar_type_select = "seminar_type" if has_seminar_type else "NULL AS seminar_type"
    if q:
        where_parts = [
            "title LIKE ?",
            "COALESCE(presenter, '') LIKE ?",
            "relative_path LIKE ?",
            "COALESCE(folder, '') LIKE ?",
        ]
        params: list[Any] = [like, like, like, like]
        if has_seminar_type:
            where_parts.append("COALESCE(seminar_type, '') LIKE ?")
            params.append(like)
        where = "WHERE " + " OR ".join(where_parts)
    else:
        where = ""
        params = []

    with connect(db) as conn:
        total = conn.execute(
            f"SELECT COUNT(*) FROM documents {where}", params
        ).fetchone()[0]
        rows = conn.execute(
            f"""
            SELECT id, relative_path, folder, {seminar_type_select}, year, month, day, presenter, title,
                   char_count, chunk_count
            FROM documents
            {where}
            ORDER BY year DESC, month DESC, day DESC, relative_path
            LIMIT ? OFFSET ?
            """,
            params + [limit, offset],
        ).fetchall()
    return {"total": total, "documents": [dict(row) for row in rows]}


@app.get("/api/markdown")
def markdown(path: str) -> dict[str, Any]:
    md_path = safe_md_path(path)
    return {
        "relative_path": path,
        "content": md_path.read_text(encoding="utf-8", errors="replace"),
    }


@app.get("/api/pdf")
def pdf(path: str) -> dict[str, Any]:
    _, pdf_relative_path = safe_pdf_path_from_md(path)
    return {
        "relative_path": path,
        "pdf_relative_path": pdf_relative_path,
    }


@app.post("/api/search")
def search(req: SearchRequest) -> dict[str, Any]:
    db_path(req.db)
    search_req, refinement = refine_search_request(req)
    return {"results": run_search(search_req), "refinement": refinement}


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    db_path(req.db)
    search_req, refinement = refine_search_request(req)
    results = run_search(search_req)
    return {
        "answer": codex_answer(req.query, search_req.db, search_req.mode, results),
        "results": results,
        "refinement": refinement,
    }
