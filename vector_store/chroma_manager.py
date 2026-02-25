"""
vector_store/chroma_manager.py
Four persistent ChromaDB collections: files, sports, finance, technology.
Uses local sentence-transformers for embeddings (no external API needed).
"""

import hashlib
import logging
from typing import Dict, List, Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from config import (
    CHROMA_DB_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTIONS,
    EMBEDDING_MODEL,
)

logger = logging.getLogger(__name__)


class ChromaManager:
    _instance = None  # lightweight singleton so embedder loads once

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.client = chromadb.PersistentClient(
            path=CHROMA_DB_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self._collections: Dict = {}
        self._init_collections()
        self._initialized = True

    # ─── Collection bootstrap ─────────────────────────────────────────────────

    def _init_collections(self):
        for key, name in COLLECTIONS.items():
            self._collections[key] = self.client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )
        logger.info("ChromaDB collections ready: %s", list(COLLECTIONS.keys()))

    def get_collection(self, key: str):
        return self._collections.get(key)

    # ─── Chunking ─────────────────────────────────────────────────────────────

    def _chunk_text(self, text: str) -> List[str]:
        words = text.split()
        chunks, step = [], CHUNK_SIZE - CHUNK_OVERLAP
        for i in range(0, len(words), step):
            chunk = " ".join(words[i : i + CHUNK_SIZE])
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    # ─── ID generation ────────────────────────────────────────────────────────

    def _make_id(self, source: str, idx: int, snippet: str) -> str:
        raw = f"{source}::{idx}::{snippet[:80]}"
        return hashlib.md5(raw.encode()).hexdigest()

    # ─── Write ────────────────────────────────────────────────────────────────

    def add_document(
        self,
        collection_key: str,
        text: str,
        metadata: Dict,
        source_id: Optional[str] = None,
    ) -> int:
        """
        Chunk `text`, embed each chunk, upsert into collection.
        Returns the number of chunks stored.
        """
        col = self.get_collection(collection_key)
        if col is None:
            raise ValueError(f"Unknown collection key: {collection_key!r}")

        chunks = self._chunk_text(text)
        if not chunks:
            logger.warning("No chunks extracted from source %s", source_id)
            return 0

        src = source_id or metadata.get("source", "unknown")
        ids = [self._make_id(src, i, c) for i, c in enumerate(chunks)]
        embeddings = self.embedder.encode(chunks).tolist()
        metadatas = [
            {**metadata, "chunk_index": i, "total_chunks": len(chunks)}
            for i in range(len(chunks))
        ]

        col.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        logger.info("Stored %d chunks in '%s' from %s", len(chunks), collection_key, src)
        return len(chunks)

    # ─── Read ─────────────────────────────────────────────────────────────────

    def search(
        self,
        collection_key: str,
        query: str,
        top_k: int = 5,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Embed `query`, run ANN search, return ranked list of
        {content, metadata, relevance_score} dicts.
        """
        col = self.get_collection(collection_key)
        total = col.count()
        if total == 0:
            return []

        q_emb = self.embedder.encode([query]).tolist()
        kwargs = dict(
            query_embeddings=q_emb,
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where

        res = col.query(**kwargs)
        results = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            results.append(
                {
                    "content": doc,
                    "metadata": meta,
                    "relevance_score": round(max(0.0, 1.0 - dist), 4),
                }
            )
        return results

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def document_exists(self, collection_key: str, source: str) -> bool:
        col = self.get_collection(collection_key)
        try:
            hits = col.get(where={"source": source}, limit=1)
            return len(hits["ids"]) > 0
        except Exception:
            return False

    def get_stats(self) -> Dict[str, int]:
        return {k: self.get_collection(k).count() for k in COLLECTIONS}

    def reset_collection(self, collection_key: str) -> None:
        """Delete and re-create a collection (useful in tests)."""
        name = COLLECTIONS[collection_key]
        self.client.delete_collection(name)
        self._collections[collection_key] = self.client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )
        logger.info("Reset collection: %s", collection_key)
