import hashlib
import re
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from inspect_pdf import load_pdf_documents
from embedding import Embeddings
from contextualizer import generate_chunk_context
from config import (
    SEMANTIC_BUFFER_SIZE,
    SEMANTIC_THRESHOLD_PERCENTILE,
    FALLBACK_CHUNK_SIZE,
    FALLBACK_CHUNK_OVERLAP,
)

fallback_splitter = RecursiveCharacterTextSplitter(
    chunk_size=FALLBACK_CHUNK_SIZE,
    chunk_overlap=FALLBACK_CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def _split_sentences(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def semantic_chunking(text: str, embed_model: Embeddings) -> List[str]:

    sentences = _split_sentences(text)
    if len(sentences) <= SEMANTIC_BUFFER_SIZE:
        return [text]

    windows = []
    for i in range(0, len(sentences), SEMANTIC_BUFFER_SIZE):
        windows.append(" ".join(sentences[i : i + SEMANTIC_BUFFER_SIZE]))

    embeddings = embed_model.embed_texts(windows)

    distances = []
    for i in range(len(embeddings) - 1):
        sim = np.dot(embeddings[i], embeddings[i + 1])
        distances.append(1 - sim)

    if not distances:
        return [text]

    threshold = np.percentile(distances, SEMANTIC_THRESHOLD_PERCENTILE)
    breakpoints = [i for i, d in enumerate(distances) if d > threshold]

    chunks = []
    start_idx = 0
    for bp in breakpoints:
        end_idx = (bp + 1) * SEMANTIC_BUFFER_SIZE
        chunk_text = " ".join(sentences[start_idx:end_idx]).strip()
        if chunk_text:
            chunks.append(chunk_text)
        start_idx = end_idx

    chunk_text = " ".join(sentences[start_idx:]).strip()
    if chunk_text:
        chunks.append(chunk_text)

    final_chunks = []
    for c in chunks:
        if len(c) > FALLBACK_CHUNK_SIZE:
            final_chunks.extend(fallback_splitter.split_text(c))
        else:
            final_chunks.append(c)

    return final_chunks


def _document_key(pdf_path: str) -> str:
    """Parent ids must be the same on every rebuild of the same file.

    The key is derived from the file content, so renaming the PDF (or the
    ``temp_`` prefix the UI adds) does not move a chunk to a new parent.
    """
    path = Path(pdf_path)
    if not path.is_file():
        return hashlib.md5(str(pdf_path).encode()).hexdigest()[:8]
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()[:8]


def load_chunks(
    pdf_path: str,
    embed_model: Optional[Embeddings] = None,
    use_llm_context: bool = True,
) -> List[Document]:
    chunks, _parents = load_chunks_with_parents(
        pdf_path, embed_model=embed_model, use_llm_context=use_llm_context
    )
    return chunks


def load_chunks_with_parents(
    pdf_path: str,
    embed_model: Optional[Embeddings] = None,
    use_llm_context: bool = True,
) -> Tuple[List[Document], Dict[str, str]]:
    """Return the child chunks and the parent text of each ``parent_id``.

    Parent text is returned once per parent instead of being copied into every
    child's metadata, which used to make metadata ~4x heavier than the text the
    embeddings were built from.
    """
    documents = load_pdf_documents(pdf_path)

    if embed_model is None:
        embed_model = Embeddings()

    doc_key = _document_key(pdf_path)
    all_chunks: List[Document] = []
    parents: Dict[str, str] = {}

    for doc in documents:
        page = doc.metadata.get("page", "?")
        if doc.metadata.get("type") == "table":
            table_text = doc.page_content
            doc_context_for_table = f"Document page {page} contains tables."

            if use_llm_context:
                table_context = generate_chunk_context(
                    doc_context_for_table, table_text
                )
            else:
                table_context = f"Table from page {page}."

            parent_id = f"{doc_key}_table_p{page}_{doc.metadata.get('table_index', 0)}"
            new_metadata = doc.metadata.copy()
            new_metadata["parent_id"] = parent_id
            new_metadata["raw_text"] = table_text
            parents[parent_id] = table_text

            combined_text = f"Context: {table_context}\n\nTable Data:\n{table_text}"
            new_doc = Document(page_content=combined_text, metadata=new_metadata)
            all_chunks.append(new_doc)

        else:
            parent_text = doc.page_content
            parent_id = f"{doc_key}_p{page}"

            page_header = parent_text[:150].replace("\n", " ").strip()

            semantic_texts = semantic_chunking(parent_text, embed_model)

            kept_texts = [text for text in semantic_texts if len(text) > 50]
            if not kept_texts:
                # A short page (conclusion, references, figure caption) must still
                # reach retrieval, otherwise it contributes nothing at all.
                longest = max(semantic_texts, key=len, default="")
                kept_texts = [longest] if len(longest) >= 15 else []

            for text in kept_texts:
                if use_llm_context:
                    chunk_context = generate_chunk_context(parent_text, text)
                else:

                    chunk_context = page_header

                new_metadata = doc.metadata.copy()
                new_metadata["parent_id"] = parent_id
                new_metadata["raw_text"] = text
                parents[parent_id] = parent_text

                combined_text = f"Context: {chunk_context}\n\nChunk: {text}"

                new_doc = Document(
                    page_content=combined_text, metadata=new_metadata
                )
                all_chunks.append(new_doc)

    return all_chunks, parents
