from pathlib import Path
import time
import os
from typing import Dict, List

import chromadb

from chunk_pdf import load_chunks_with_parents
from embedding import Embeddings

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "vector_db"
PARENTS_COLLECTION_NAME = "parent_texts"


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self.parents = self.client.get_or_create_collection(
            name=PARENTS_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        self.embedding_model = Embeddings()

    def _recreate(self, name: str):
        try:
            self.client.delete_collection(name)
        except Exception:
            pass
        return self.client.create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )

    def build(self, pdf_paths: List[str], use_llm_context: bool = True):

        self.collection = self._recreate(COLLECTION_NAME)
        self.parents = self._recreate(PARENTS_COLLECTION_NAME)

        all_texts = []
        all_metadatas = []
        all_ids = []
        all_parents: Dict[str, str] = {}

        start = time.perf_counter()

        for pdf_path in pdf_paths:
            raw_name = os.path.basename(pdf_path)
            parts = raw_name.split("_", 2) 
            doc_name = parts[2] if len(parts) >= 3 else raw_name
            
            print(f"Processing {doc_name}...")

            chunks, parents = load_chunks_with_parents(
                pdf_path, self.embedding_model, use_llm_context=use_llm_context
            )
            all_parents.update(parents)

            if not chunks:
                continue

            for i, chunk in enumerate(chunks):
                all_texts.append(chunk.page_content)

                metadata = dict(chunk.metadata)
                metadata["source_document"] = doc_name
                metadata["chunk_index"] = len(all_texts) - 1

                clean_metadata = {
                    key: value
                    for key, value in metadata.items()
                    if isinstance(value, (str, int, float, bool))
                }
                all_metadatas.append(clean_metadata)
                all_ids.append(f"chunk_{len(all_texts) - 1}")

        if not all_texts:
            raise ValueError("No chunks found in the provided PDFs.")

        print(f"Embedding {len(all_texts)} chunks from {len(pdf_paths)} documents...")
        vectors = self.embedding_model.embed_texts(all_texts)

        batch_size = 100
        for start_idx in range(0, len(all_texts), batch_size):
            end_idx = start_idx + batch_size

            self.collection.add(
                ids=all_ids[start_idx:end_idx],
                documents=all_texts[start_idx:end_idx],
                embeddings=vectors[start_idx:end_idx].tolist(),
                metadatas=all_metadatas[start_idx:end_idx],
            )
            print(f"Stored {min(end_idx, len(all_texts))}/{len(all_texts)} chunks")

        self._store_parents(all_parents)

        elapsed = time.perf_counter() - start
        print(f"Vector store built in {elapsed:.2f} seconds")

    def _store_parents(self, parents: Dict[str, str]):
        """Store each parent page/table once, keyed by `parent_id`."""
        if not parents:
            return
        ids = list(parents)
        texts = [parents[i] for i in ids]
        vectors = self.embedding_model.embed_texts(texts)
        for start_idx in range(0, len(ids), 100):
            end_idx = start_idx + 100
            self.parents.add(
                ids=ids[start_idx:end_idx],
                documents=texts[start_idx:end_idx],
                embeddings=vectors[start_idx:end_idx].tolist(),
                metadatas=[{"parent_id": i} for i in ids[start_idx:end_idx]],
            )
        print(f"Stored {len(ids)} parent texts")

    def get_parent_texts(self, parent_ids: List[str]) -> Dict[str, str]:
        """Look up parent page/table text by `parent_id`."""
        ids = [i for i in dict.fromkeys(parent_ids) if i]
        if not ids:
            return {}
        found = self.parents.get(ids=ids, include=["documents"])
        return {
            pid: text or ""
            for pid, text in zip(found.get("ids") or [], found.get("documents") or [])
        }

    def get_collection(self):
        return self.collection
