from __future__ import annotations

from typing import Any, Callable

from .chunking import _dot, compute_similarity
from .embeddings import _mock_embed
from .models import Document


class EmbeddingStore:
    """
    A vector store for text chunks.

    Tries to use ChromaDB if available; falls back to an in-memory store.
    The embedding_fn parameter allows injection of mock embeddings for tests.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = True
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0

        try:
            import chromadb  # noqa: F401

            # TODO: initialize chromadb client + collection
            client = chromadb.EphemeralClient()
            try:
                client.delete_collection(name=self._collection_name)
            except Exception:
                pass
            self._collection = client.get_or_create_collection(name=self._collection_name)
            self._use_chroma = True
        except Exception as e:
            print(f"Cannot initialize ChromaDB, using in-memory store {e}")
            self._use_chroma = False
            self._collection = None

    def _make_record(self, doc: Document) -> dict[str, Any]:
        # TODO: build a normalized stored record for one document
        import uuid
        return {
            "id": f"{doc.id}_{uuid.uuid4().hex}",
            "content": doc.content,
            "metadata": doc.metadata,
            "embedding": self._embedding_fn(doc.content),
        }

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        # TODO: run in-memory similarity search over provided records
        query_embedding = self._embedding_fn(query)
        scored_records = []
        for record in records:
            score = compute_similarity(query_embedding, record["embedding"])
            scored_records.append((score, record))
        scored_records.sort(key=lambda x: x[0], reverse=True)
        return [record for score, record in scored_records[:top_k]]

    def add_documents(self, docs: list[Document]) -> None:
        """
        Embed each document's content and store it.

        For ChromaDB: use collection.add(ids=[...], documents=[...], embeddings=[...])
        For in-memory: append dicts to self._store
        """
        # TODO: embed each doc and add to store
        for doc in docs:
            record = self._make_record(doc)
            if self._use_chroma and self._collection is not None:
                self._collection.add(
                    ids=[record["id"]],
                    documents=[record["content"]],
                    embeddings=[record["embedding"]],
                    metadatas=[record["metadata"]] if record["metadata"] else None,
                )
            else:
                self._store.append(record)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Find the top_k most similar documents to query.

        For in-memory: compute dot product of query embedding vs all stored embeddings.
        """
        # TODO: embed query, compute similarities, return top_k
        query_embedding = self._embedding_fn(query)
        
        if self._use_chroma and self._collection is not None:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["embeddings", "documents", "metadatas"]
            )
            output = []
            for id_, content, metadata, embedding in zip(
                results["ids"][0], 
                results["documents"][0], 
                results["metadatas"][0],
                results["embeddings"][0]
            ):
                score = compute_similarity(query_embedding, embedding)
                output.append({
                    "id": id_,
                    "content": content,
                    "metadata": metadata,
                    "embedding": embedding,
                    "score": score,
                })
            return output
        else:
            scored_records = []
            for record in self._store:
                score = compute_similarity(query_embedding, record["embedding"])
                record_with_score = record.copy()
                record_with_score["score"] = score
                scored_records.append((score, record_with_score))
            
            scored_records.sort(key=lambda x: x[0], reverse=True)
            return [record for score, record in scored_records[:top_k]]

    def get_collection_size(self) -> int:
        """Return the total number of stored chunks."""
        # TODO
        if self._use_chroma and self._collection is not None:
            return self._collection.count()
        else:
            return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        """
        Search with optional metadata pre-filtering.

        First filter stored chunks by metadata_filter, then run similarity search.
        """
        # TODO: filter by metadata, then search among filtered chunks
        if self._use_chroma and self._collection is not None:
            results = self._collection.query(
                query_embeddings=[self._embedding_fn(query)],
                n_results=top_k,
                where=metadata_filter if metadata_filter else None,
            )
            return [
                {
                    "id": id_,
                    "content": content,
                    "metadata": metadata,
                }
                for id_, content, metadata in zip(results["ids"][0], results["documents"][0], results["metadatas"][0])
            ]
        else:
            filtered_records = self._store
            if metadata_filter is not None:
                filtered_records = [
                    record for record in self._store
                    if all(record["metadata"].get(k) == v for k, v in metadata_filter.items())
                ]
            return self._search_records(query, filtered_records, top_k)
        

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks belonging to a document.

        Returns True if any chunks were removed, False otherwise.
        """
        if self._use_chroma and self._collection is not None:
            try:
                results = self._collection.get()
                ids_to_delete = [id_ for id_ in results["ids"] if id_.startswith(doc_id)]
                if ids_to_delete:
                    self._collection.delete(ids=ids_to_delete)
                    return True
                return False
            except Exception:
                return False
        else:
            original_len = len(self._store)
            self._store = [
                r for r in self._store
                if not r["id"].startswith(doc_id)
            ]
            return len(self._store) < original_len