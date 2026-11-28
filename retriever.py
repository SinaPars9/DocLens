import re
from typing import List, Dict, Any, Optional
from vector_store import VectorStore
from rank_bm25 import BM25Okapi

# Small, hard English stopword list. Keeps BM25 focused on informative
# terms without adding an NLTK dependency.
_ENG_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "while",
    "for", "to", "in", "of", "at", "by", "on", "off", "over", "under",
    "again", "further", "once", "here", "there", "all", "any", "both",
    "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "can", "will",
    "just", "should", "now", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "would", "could",
    "about", "into", "through", "during", "before", "after", "above",
    "below", "up", "down", "out", "because", "as", "until", "why", "how",
    "what", "which", "who", "whom", "when", "where", "that", "this",
    "these", "those", "i", "you", "he", "she", "it", "we", "they",
    "my", "your", "his", "her", "its", "our", "their",
})


def _tokenize(text: str) -> List[str]:
    """
    Tokenize text for BM25 indexing and query matching.

    Rules:
      - Unicode word tokens, lowercased.
      - Keep currency symbols (£ $ €) and digit-bearing tokens.
      - Strip punctuation that the old regex was keeping:
        "revenue," -> "revenue", "3." -> "3".
      - Drop English stopwords and single-letter tokens (except digits
        and currency symbols).
      - Do NOT index the LLM-generated contextual prefix ("Context: ...");
        only index the raw chunk body / table data so term frequency
        reflects real content, not the repeated prefix.
    """
    # Alphanumeric word tokens (allowing internal hyphens/apostrophes so
    # "e-mail" stays one term) plus standalone currency symbols.
    tokens = re.findall(r"[A-Za-z0-9]+(?:[-’']\w+)*|[£$€]", text)
    result: List[str] = []
    for tok in tokens:
        if tok in ("£", "$", "€"):
            result.append(tok)
            continue
        tok = tok.lower()
        # Drop trailing period / comma if the token ended in one (shouldn't
        # happen with the regex above, but be defensive).
        if len(tok) == 1 and not tok.isdigit():
            continue
        if tok in _ENG_STOPWORDS:
            continue
        result.append(tok)
    return result


class Retriever:
    def __init__(self, store: Optional[VectorStore] = None) -> None:
        self.store = store or VectorStore()
        self.collection = self.store.get_collection()

        self.bm25: Optional[BM25Okapi] = None
        self.bm25_corpus: List[Dict[str, Any]] = []

        self._build_bm25_index()

    def _tokenize(self, text: str) -> List[str]:
        # Strip the LLM-generated contextual prefix ("Context: ...") so BM25
        # term frequency reflects actual chunk content, not the repeated prefix.
        raw = text
        if raw.startswith("Context: "):
            parts = raw.split("\n\n", 1)
            raw = parts[1] if len(parts) > 1 else raw
        return _tokenize(raw)

    def _build_bm25_index(self) -> None:
        self.bm25 = None
        self.bm25_corpus = []
        count = self.collection.count()
        if count == 0:
            return

        all_data = self.collection.get(include=["documents", "metadatas"])
        if not all_data:
            return

        ids = all_data.get("ids") or []
        documents = all_data.get("documents") or []
        metadatas = all_data.get("metadatas") or []

        if not ids or not documents:
            return

        tokenized_corpus = []
        for chunk_id, text, meta in zip(ids, documents, metadatas):
            if text is None:
                continue
            safe_meta = meta if meta else {}
            # Prefer the raw chunk body / table data for indexing so that
            # repeated contextual prefixes don't inflate term frequency.
            index_text = str(safe_meta.get("raw_text", "") or text)
            self.bm25_corpus.append(
                {"id": chunk_id, "text": text, "metadata": safe_meta}
            )
            tokenized_corpus.append(self._tokenize(index_text))

        if tokenized_corpus:
            self.bm25 = BM25Okapi(tokenized_corpus)
            print(f"[BM25] Index built with {len(tokenized_corpus)} chunks.")

    def _vector_search(
        self, query: str, top_k: int, selected_documents: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        query_vector = self.store.embedding_model.embed_texts([query])[0]

        where_clause = None
        if selected_documents:
            where_clause = {"source_document": {"$in": selected_documents}}

        results = self.collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=min(top_k, self.collection.count()),
            where=where_clause,  # type: ignore
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        if results and results.get("ids") and results["ids"][0]:
            ids = results["ids"][0]
            documents = (results.get("documents") or [[]])[0]
            metadatas = (results.get("metadatas") or [[]])[0]
            distances = (results.get("distances") or [[]])[0]
            for i in range(len(ids)):
                chunks.append(
                    {
                        "id": ids[i],
                        "text": documents[i] if i < len(documents) else "",
                        "metadata": metadatas[i] if i < len(metadatas) else {},
                        "distance": distances[i] if i < len(distances) else 0.0,
                    }
                )
        return chunks

    def _bm25_search(
        self, query: str, top_k: int, selected_documents: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        if not self.bm25 or not self.bm25_corpus:
            return []

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        chunks = []
        for idx in top_indices:
            chunk = dict(self.bm25_corpus[idx])

            if selected_documents:
                source_doc = chunk.get("metadata", {}).get("source_document")
                if source_doc not in selected_documents:
                    continue

            chunk["bm25_score"] = float(scores[idx])
            chunks.append(chunk)
            if len(chunks) >= top_k:
                break

        return chunks

    def _reciprocal_rank_fusion(
        self, results_lists: List[List[Dict[str, Any]]], k: int = 60
    ) -> List[Dict[str, Any]]:
        fused_scores = {}
        chunk_data = {}

        for results in results_lists:
            for rank, chunk in enumerate(results):
                chunk_id = chunk["id"]
                if chunk_id not in fused_scores:
                    fused_scores[chunk_id] = 0.0
                    chunk_data[chunk_id] = chunk
                fused_scores[chunk_id] += 1.0 / (k + rank + 1)

        sorted_ids = sorted(
            fused_scores.keys(), key=lambda x: fused_scores[x], reverse=True
        )

        final_results = []
        for chunk_id in sorted_ids:
            item = dict(chunk_data[chunk_id])
            item["rrf_score"] = fused_scores[chunk_id]
            final_results.append(item)
        return final_results

    def retrieve_many(
        self,
        queries: List[str],
        top_k: int = 15,
        selected_documents: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        if not queries:
            return []

        all_results_lists = []
        for query in queries:
            vector_res = self._vector_search(
                query, top_k=top_k, selected_documents=selected_documents
            )
            all_results_lists.append(vector_res)

            bm25_res = self._bm25_search(
                query, top_k=top_k, selected_documents=selected_documents
            )
            all_results_lists.append(bm25_res)

        fused_results = self._reciprocal_rank_fusion(all_results_lists)
        return fused_results[:top_k]

    def retrieve(
        self, query: str, top_k: int = 5, selected_documents: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        return self.retrieve_many(
            [query], top_k=top_k, selected_documents=selected_documents
        )

    def get_initial_chunks(self, doc_name: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Fetch the first few chunks of a document for summarization."""
        results = self.collection.get(
            where={"source_document": doc_name}, include=["documents", "metadatas"]
        )
        chunks = []
        if results and results.get("ids"):
            for i in range(min(limit, len(results["ids"]))):
                chunks.append(
                    {
                        "id": results["ids"][i],
                        "text": results["documents"][i],  # type: ignore
                        "metadata": results["metadatas"][i],  # type: ignore
                        "rerank_score": 10.0,
                    }
                )
        return chunks
