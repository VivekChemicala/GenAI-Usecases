from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Callable

import faiss
import numpy as np


TOKEN_RE = re.compile(r"[a-z0-9]+")


class LocalHashedEmbedder:
    """Deterministic local dense embedder for zero-key / offline FAISS retrieval."""

    def __init__(self, dim: int = 2048) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec
        features: list[tuple[str, float]] = [(t, 2.0) for t in tokens if len(t) > 2]
        # Add word bigrams for better medical phrase matching (e.g. "chronic kidney")
        for i in range(len(tokens) - 1):
            features.append((f"{tokens[i]}_{tokens[i+1]}", 1.5))
        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            vec[idx] += weight
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        mat = np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)
        return mat


class OpenAIEmbedder:
    """OpenAI embedding client with automatic fallback to LocalHashedEmbedder."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        self.api_key = api_key
        self.model = model
        self._fallback = LocalHashedEmbedder()
        self._use_fallback = not bool(api_key and api_key.strip())
        self._client: Any = None
        if not self._use_fallback:
            try:
                from openai import OpenAI

                self._client = OpenAI(api_key=api_key, timeout=20.0)
            except Exception:
                self._use_fallback = True

    @property
    def backend_name(self) -> str:
        return "local-hashed" if self._use_fallback else f"openai:{self.model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._fallback.dim), dtype=np.float32)
        if self._use_fallback or self._client is None:
            return self._fallback.embed(texts)
        try:
            resp = self._client.embeddings.create(model=self.model, input=texts)
            arr = np.array([d.embedding for d in resp.data], dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return (arr / norms).astype(np.float32)
        except Exception:
            self._use_fallback = True
            return self._fallback.embed(texts)


@dataclass
class StoredDocument:
    doc_id: str
    text: str
    metadata: dict[str, Any]


class FaissVectorStore:
    """In-memory FAISS IndexFlatIP store supporting upsert and filtered cosine search."""

    def __init__(self, embedder: LocalHashedEmbedder | OpenAIEmbedder) -> None:
        self.embedder = embedder
        self._docs: dict[str, StoredDocument] = {}
        self._ordered_ids: list[str] = []
        self._index: faiss.IndexFlatIP | None = None

    @property
    def count(self) -> int:
        return len(self._docs)

    def _rebuild(self) -> None:
        if not self._docs:
            self._ordered_ids = []
            self._index = None
            return
        self._ordered_ids = list(self._docs.keys())
        texts = [self._docs[doc_id].text for doc_id in self._ordered_ids]
        vectors = self.embedder.embed(texts)
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        self._index = index

    def upsert(self, doc_id: str, text: str, metadata: dict[str, Any] | None = None) -> None:
        self._docs[doc_id] = StoredDocument(
            doc_id=doc_id,
            text=text,
            metadata=metadata or {},
        )
        self._rebuild()

    def upsert_many(self, items: list[tuple[str, str, dict[str, Any]]]) -> None:
        for doc_id, text, metadata in items:
            self._docs[doc_id] = StoredDocument(doc_id=doc_id, text=text, metadata=metadata)
        self._rebuild()

    def search(
        self,
        query: str,
        top_k: int = 4,
        filter_fn: Callable[[dict[str, Any]], bool] | None = None,
    ) -> list[tuple[StoredDocument, float]]:
        if self._index is None or not self._ordered_ids:
            return []
        q_vec = self.embedder.embed([query])
        if q_vec.shape[1] != self._index.d:
            # Dimension changed due to fallback switch; rebuild once
            self._rebuild()
            if self._index is None:
                return []
            q_vec = self.embedder.embed([query])

        k = min(len(self._ordered_ids), max(top_k * 3, top_k))
        scores, indices = self._index.search(q_vec, k)
        results: list[tuple[StoredDocument, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._ordered_ids):
                continue
            doc = self._docs[self._ordered_ids[idx]]
            if filter_fn and not filter_fn(doc.metadata):
                continue
            results.append((doc, float(score)))
            if len(results) >= top_k:
                break
        return results

    def list_documents(self) -> list[StoredDocument]:
        return list(self._docs.values())
