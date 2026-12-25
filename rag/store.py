import json
import math
import sqlite3
import uuid
from pathlib import Path


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


class StudyStore:
    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self):
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self):
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    scope TEXT NOT NULL CHECK (scope IN ('academy', 'student')),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    content TEXT NOT NULL,
                    page INTEGER,
                    embedding TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chunks_document_id_idx
                    ON chunks(document_id);
                """
            )

    def add_document(
        self, filename: str, chunks: list[dict], scope: str = "student"
    ) -> str:
        if not chunks:
            raise ValueError("Cannot save a document with no text chunks.")
        if scope not in {"academy", "student"}:
            raise ValueError("Document scope must be 'academy' or 'student'.")
        document_id = str(uuid.uuid4())
        with self._connect() as db:
            db.execute(
                "INSERT INTO documents (id, filename, scope) VALUES (?, ?, ?)",
                (document_id, filename, scope),
            )
            db.executemany(
                """
                INSERT INTO chunks (document_id, content, page, embedding)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        document_id,
                        chunk["text"],
                        chunk.get("page"),
                        json.dumps(chunk["embedding"]),
                    )
                    for chunk in chunks
                ],
            )
        return document_id

    def list_documents(self, scope: str | None = None) -> list[dict]:
        with self._connect() as db:
            query = """
                SELECT d.id, d.filename, d.scope, d.created_at,
                       COUNT(c.id) AS chunk_count
                FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
            """
            parameters = ()
            if scope is not None:
                if scope not in {"academy", "student"}:
                    raise ValueError("Document scope must be 'academy' or 'student'.")
                query += " WHERE d.scope=?"
                parameters = (scope,)
            query += " GROUP BY d.id ORDER BY d.created_at DESC, d.rowid DESC"
            rows = db.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

    def delete_document(self, document_id: str, scope: str | None = None) -> bool:
        with self._connect() as db:
            if scope is None:
                cursor = db.execute("DELETE FROM documents WHERE id=?", (document_id,))
            else:
                if scope not in {"academy", "student"}:
                    raise ValueError("Document scope must be 'academy' or 'student'.")
                cursor = db.execute(
                    "DELETE FROM documents WHERE id=? AND scope=?",
                    (document_id, scope),
                )
        return cursor.rowcount > 0

    def search(
        self,
        query_embedding: list[float],
        scope: str,
        limit: int = 5,
        document_id: str | None = None,
    ) -> list[dict]:
        if limit < 1:
            raise ValueError("limit must be positive.")
        if scope not in {"academy", "student"}:
            raise ValueError("Document scope must be 'academy' or 'student'.")
        query = """
                SELECT c.content, c.page, c.embedding, d.filename, d.scope
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE d.scope=?
            """
        parameters = [scope]
        if document_id is not None:
            query += " AND d.id=?"
            parameters.append(document_id)
        with self._connect() as db:
            rows = db.execute(query, parameters).fetchall()

        ranked = []
        for row in rows:
            vector = json.loads(row["embedding"])
            score = cosine_similarity(query_embedding, vector or [])
            ranked.append({
                "text": row["content"],
                "page": row["page"],
                "filename": row["filename"],
                "scope": row["scope"],
                "score": score,
            })
        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked[:limit]
