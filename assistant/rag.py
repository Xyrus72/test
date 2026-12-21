"""Local RAG over past conversations, notes, and documents.

IMPORTANT: RAG is strictly for notes, documents, and past conversation context.
It is NEVER the source of truth for tasks or reminders (which live in JSON stores).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .config import DEFAULT_EMBEDDING_MODEL, DEFAULT_TIMEZONE
from .storage import JSONStore


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class LocalRAG:
    """Semantic search using Sentence Transformers + FAISS, with offline lexical fallback."""

    def __init__(
        self,
        notes_path: Path,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        timezone_name: str = DEFAULT_TIMEZONE,
        enable_embeddings: bool = True,
    ) -> None:
        self.store = JSONStore(notes_path, default_factory=list)
        self.embedding_model_name = embedding_model
        self.tz = ZoneInfo(timezone_name)
        self.enable_embeddings = enable_embeddings
        self._embedder = None
        self._faiss = None
        self._index = None
        self._indexed_count = 0
        self.backend = "lexical-fallback"

    def _try_init_faiss(self) -> bool:
        if not self.enable_embeddings:
            return False
        if self._embedder is not None and self._faiss is not None:
            return True
        try:
            import faiss  # type: ignore
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._embedder = SentenceTransformer(self.embedding_model_name)
            self._faiss = faiss
            self.backend = "sentence-transformers+faiss"
            return True
        except Exception:
            self.backend = "lexical-fallback"
            return False

    def add_document(
        self,
        text: str,
        source: str = "note",
        title: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            return {"ok": False, "error": "Note/document content cannot be empty."}

        docs = self.store.load()
        doc = {
            "id": max((int(d.get("id", 0)) for d in docs), default=0) + 1,
            "source": source,
            "title": (title or source).strip(),
            "text": text.strip(),
            "created_at": datetime.now(self.tz).isoformat(),
        }
        docs.append(doc)
        self.store.save(docs)
        self._index = None  # invalidate cache
        return {"ok": True, "document": doc, "message": f"Saved {source} #{doc['id']}."}

    def ingest_text_file(self, file_path: Path) -> dict[str, Any]:
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            return {"ok": False, "error": f"File not found: {path}"}
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            return {"ok": False, "error": f"Could not read file: {exc}"}
        if not content.strip():
            return {"ok": False, "error": "File is empty."}
        return self.add_document(content, source="document", title=path.name)

    def _rebuild_faiss_index(self, docs: list[dict[str, Any]]) -> None:
        if not docs or not self._try_init_faiss():
            self._index = None
            return
        texts = [f"{d.get('title', '')}: {d.get('text', '')}" for d in docs]
        vectors = self._embedder.encode(texts, normalize_embeddings=True)
        dim = vectors.shape[1]
        index = self._faiss.IndexFlatIP(dim)
        index.add(vectors.astype("float32"))
        self._index = index
        self._indexed_count = len(docs)

    def search(self, query: str, top_k: int = 3) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            return {"ok": False, "error": "Search query cannot be empty."}

        docs = self.store.load()
        if not docs:
            return {
                "ok": True,
                "results": [],
                "backend": self.backend,
                "message": "No notes, documents, or past conversations indexed yet.",
            }

        k = max(1, min(int(top_k), len(docs)))
        if self._try_init_faiss():
            if self._index is None or self._indexed_count != len(docs):
                self._rebuild_faiss_index(docs)
            if self._index is not None:
                q_vec = self._embedder.encode([query], normalize_embeddings=True).astype("float32")
                scores, indices = self._index.search(q_vec, k)
                results = []
                for score, idx in zip(scores[0], indices[0]):
                    if 0 <= idx < len(docs):
                        item = dict(docs[idx])
                        item["score"] = round(float(score), 4)
                        results.append(item)
                return {"ok": True, "results": results, "backend": self.backend}

        # Lightweight cosine-similarity fallback over token frequencies
        q_counts = Counter(_tokenize(query))
        q_norm = math.sqrt(sum(v * v for v in q_counts.values())) or 1.0
        scored: list[tuple[float, dict[str, Any]]] = []
        for doc in docs:
            d_counts = Counter(_tokenize(f"{doc.get('title', '')} {doc.get('text', '')}"))
            d_norm = math.sqrt(sum(v * v for v in d_counts.values())) or 1.0
            dot = sum(q_counts[t] * d_counts[t] for t in q_counts)
            score = dot / (q_norm * d_norm)
            if score > 0:
                item = dict(doc)
                item["score"] = round(score, 4)
                scored.append((score, item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return {
            "ok": True,
            "results": [item for _, item in scored[:k]],
            "backend": self.backend,
        }
