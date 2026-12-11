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
    SEMANTIC_ABSOLUTE_DISTANCE,
    MIN_CHUNK_CHARS,
    SEMANTIC_CHUNK_OVERLAP_SENTENCES,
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


def _merge_short_groups(groups: List[List[str]], min_chars: int) -> List[List[str]]:
    """Merge sentence groups that are too small to be a useful chunk.

    A two-sentence conclusion or a one-line caption used to become its own
    chunk and then get dropped by the 50-char filter, so that page contributed
    nothing to retrieval. Short groups now join a neighbour instead.
    """
    merged: List[List[str]] = []
    for group in groups:
        if merged and len(" ".join(group)) < min_chars:
            merged[-1].extend(group)
        else:
            merged.append(list(group))
    if len(merged) > 1 and len(" ".join(merged[0])) < min_chars:
        merged[1] = merged[0] + merged[1]
        merged.pop(0)
    return merged


def _with_overlap(groups: List[List[str]], n: int) -> List[List[str]]:
    """Repeat the last `n` sentences of the previous group, so a sentence cut by
    a boundary is still readable from either side."""
    if n <= 0:
        return groups
    return [
        (groups[i - 1][-n:] if i else []) + group for i, group in enumerate(groups)
    ]


def semantic_chunking(text: str, embed_model: Embeddings) -> List[str]:

    sentences = _split_sentences(text)
    if len(sentences) <= SEMANTIC_BUFFER_SIZE:
        return [text.strip()]

    windows = []
    for i in range(0, len(sentences), SEMANTIC_BUFFER_SIZE):
        windows.append(" ".join(sentences[i : i + SEMANTIC_BUFFER_SIZE]))

    embeddings = embed_model.embed_texts(windows)

    distances = []
    for i in range(len(embeddings) - 1):
        sim = np.dot(embeddings[i], embeddings[i + 1])
        distances.append(1 - sim)

    if not distances:
        return [text.strip()]

    # Break at a topic shift: the top of this page's own distances, but never
    # below a floor measured on the eval PDFs (adjacent windows sit at 0.42-0.92
    # distance for this embedding model, p70 = 0.72, p95 = 0.87), so a page whose
    # windows are uniformly similar still stays in one piece.
    threshold = max(
        np.percentile(distances, SEMANTIC_THRESHOLD_PERCENTILE),
        SEMANTIC_ABSOLUTE_DISTANCE,
    )

    groups: List[List[str]] = []
    start_idx = 0
    for i, distance in enumerate(distances):
        if distance > threshold:
            end_idx = (i + 1) * SEMANTIC_BUFFER_SIZE
            groups.append(sentences[start_idx:end_idx])
            start_idx = end_idx
    groups.append(sentences[start_idx:])
    groups = [g for g in groups if g]

    groups = _merge_short_groups(groups, MIN_CHUNK_CHARS)
    groups = _with_overlap(groups, SEMANTIC_CHUNK_OVERLAP_SENTENCES)

    final_chunks = []
    for group in groups:
        chunk_text = " ".join(group).strip()
        if len(chunk_text) > FALLBACK_CHUNK_SIZE:
            final_chunks.extend(fallback_splitter.split_text(chunk_text))
        else:
            final_chunks.append(chunk_text)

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
