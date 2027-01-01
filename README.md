# DocLens — Advanced PDF RAG Assistant

DocLens is an end-to-end Retrieval-Augmented Generation (RAG) system that lets users upload one or multiple PDFs, retrieve relevant passages, and ask questions about their content through a conversational interface. 

This project goes beyond basic RAG by implementing Hybrid Search, Smart Table Extraction, Deterministic Verification, Human-in-the-Loop (HITL) feedback, Multi-Document processing, and local ONNX model inference to run efficiently even on low-spec hardware.

## 🏗️ System Architecture
<details>
<summary><b>Click to expand the DocLens architecture diagram</b></summary>
<br>

```mermaid
---
config:
  theme: base
  themeVariables:
    fontSize: "16px"
    fontFamily: "sans-serif"
---
flowchart TD

%% --- White background trick for GitHub Dark Mode ---
node_bg[" "]
style node_bg fill:#ffffff,stroke-width:0px,color:#ffffff
node_bg ~~~ group_ingest

subgraph group_ingest["PDF ingestion"]
  node_pdf["PDF extraction<br/>[inspect_pdf.py]"]
  node_chunks["Semantic chunks<br/>[chunk_pdf.py]"]
  node_embedding["ONNX embeddings<br/>[embedding.py]"]
  node_context["Chunk context<br/>[contextualizer.py]"]
  node_settings["Model settings<br/>[config.py]"]
end
style group_ingest fill:#ffffff,stroke:#cbd5e1,color:#0f172a

subgraph group_search["Search and context"]
  node_store[("Vector store<br/>[vector_store.py]")]
  node_retriever["Hybrid retrieval<br/>[retriever.py]"]
  node_rewriter["Query resolution<br/>[query_rewriter.py]"]
  node_reranker["Cross-encoder reranking<br/>[reranker.py]"]
  node_semantic[("Semantic cache<br/>[semantic_cache.py]")]
end
style group_search fill:#ffffff,stroke:#cbd5e1,color:#0f172a

subgraph group_answer["Answer and verification"]
  node_pipeline["RAG orchestrator<br/>[pipeline.py]"]
  node_generator["Streaming generation<br/>[generate.py]"]
  node_verifier["Answer verifier<br/>[verifier.py]"]
end
style group_answer fill:#ffffff,stroke:#cbd5e1,color:#0f172a

subgraph group_interface["User interface"]
  node_app["Streamlit interface<br/>[app.py]"]
  node_feedback["Feedback log<br/>[app.py]"]
end
style group_interface fill:#ffffff,stroke:#cbd5e1,color:#0f172a

node_user(("Document user"))
node_llm{{"LLM service"}}
node_diskcache[("Disk cache")]

node_user -->|"uploads and asks"| node_app
node_app -->|"submits questions"| node_pipeline
node_app -->|"logs feedback"| node_feedback
node_pipeline -->|"builds document index"| node_chunks
node_chunks -->|"loads PDF content"| node_pdf
node_chunks -->|"embeds semantic windows"| node_embedding
node_chunks -->|"contextualizes chunks"| node_context
node_chunks -->|"stores indexed chunks"| node_store
node_store -->|"builds from chunks"| node_chunks
node_store -->|"embeds stored text"| node_embedding
node_pipeline -->|"resolves query"| node_rewriter
node_rewriter -->|"requests query expansion"| node_llm
node_rewriter -->|"reads and writes"| node_diskcache
node_pipeline -->|"checks semantic cache"| node_semantic
node_pipeline -->|"retrieves candidates"| node_retriever
node_retriever -->|"searches vectors"| node_store
node_pipeline -->|"reranks candidates"| node_reranker
node_pipeline -->|"streams answer"| node_generator
node_generator -->|"requests completion"| node_llm
node_generator -->|"reads and writes"| node_diskcache
node_pipeline -->|"verifies answer"| node_verifier
node_embedding -->|"loads model path"| node_settings

click node_app "https://github.com/sinapars9/doclens/blob/main/app.py"
click node_feedback "https://github.com/sinapars9/doclens/blob/main/app.py"
click node_pipeline "https://github.com/sinapars9/doclens/blob/main/pipeline.py"
click node_pdf "https://github.com/sinapars9/doclens/blob/main/inspect_pdf.py"
click node_chunks "https://github.com/sinapars9/doclens/blob/main/chunk_pdf.py"
click node_embedding "https://github.com/sinapars9/doclens/blob/main/embedding.py"
click node_context "https://github.com/sinapars9/doclens/blob/main/contextualizer.py"
click node_store "https://github.com/sinapars9/doclens/blob/main/vector_store.py"
click node_retriever "https://github.com/sinapars9/doclens/blob/main/retriever.py"
click node_rewriter "https://github.com/sinapars9/doclens/blob/main/query_rewriter.py"
click node_reranker "https://github.com/sinapars9/doclens/blob/main/reranker.py"
click node_semantic "https://github.com/sinapars9/doclens/blob/main/semantic_cache.py"
click node_generator "https://github.com/sinapars9/doclens/blob/main/generate.py"
click node_verifier "https://github.com/sinapars9/doclens/blob/main/verifier.py"
click node_settings "https://github.com/sinapars9/doclens/blob/main/config.py"

%% --- Bold and larger fonts for all nodes ---
classDef toneNeutral fill:#f8fafc,stroke:#334155,stroke-width:1.5px,color:#0f172a,font-size:15px,font-weight:bold
classDef toneBlue fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#172554,font-size:15px,font-weight:bold
classDef toneAmber fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f,font-size:15px,font-weight:bold
classDef toneMint fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d,font-size:15px,font-weight:bold
classDef toneRose fill:#ffe4e6,stroke:#e11d48,stroke-width:1.5px,color:#881337,font-size:15px,font-weight:bold
classDef toneIndigo fill:#e0e7ff,stroke:#4f46e5,stroke-width:1.5px,color:#312e81,font-size:15px,font-weight:bold
classDef toneTeal fill:#ccfbf1,stroke:#0f766e,stroke-width:1.5px,color:#134e4a,font-size:15px,font-weight:bold

class node_pdf,node_chunks,node_embedding,node_context,node_settings,node_user toneBlue
class node_store,node_retriever,node_rewriter,node_reranker,node_semantic,node_diskcache toneAmber
class node_pipeline,node_generator,node_verifier toneMint
class node_app,node_feedback toneRose
class node_llm toneIndigo

%% --- High contrast orange arrows ---
linkStyle default stroke:#f59e0b,stroke-width:2px;
```
</details>

## 🚀 Key Features

### 🔍 Retrieval & Parsing
- **Multi-Document RAG:** Upload multiple documents and query across them. Uses a unified ChromaDB with `source_document` metadata filtering to isolate documents during search.
- **Document Search Scope:** A UI feature that allows users to dynamically select which uploaded documents to target for a specific question, preventing context pollution.
- **Advanced Hybrid Parsing (Camelot + pdfplumber):** Uses PyMuPDF for text and Camelot's `lattice` parser for bordered tables (converted to clean Markdown). pdfplumber covers any table region Camelot misses or rejects (e.g. cells holding long text), and a density gate drops diagram boxes and empty blocks that are not real tables.
- **Clean Text Extraction:** Removes repeated headers and footers, reads two-column pages left column first, rejoins words broken across lines, and attaches `Table N:` captions to their tables. Table regions are removed **line by line**, so the paragraph explaining a table is no longer deleted along with it.
- **Automatic OCR for Scanned Pages:** Each page with almost no extractable text is detected automatically. Only those sparse pages are sent to TextLens-OCR, a lightweight pure-Python engine (~31 MB model, no Ghostscript, no Tesseract, no CUDA) that is reused across calls and whose page text is cached by file hash. TextLens returns **one Markdown `Document` per page**, preserving the same page-level structure as native PDFs, so the chunking and retrieval pipeline remain fully unchanged. Mixed PDFs (some native-text pages, some scanned) are also handled correctly.
- **Contextual Retrieval:** Generates a unique summary for every chunk (using Gpt-6-luna or fast page-headers) and prepends it to the chunk text before embedding. This drastically improves retrieval accuracy for context-dependent chunks.
- **Parent-Child Architecture:** Retrieves using small, precise **Child** chunks. However, it deduplicates and sends the larger, full-page **Parent** chunks to the LLM. This provides complete context and reduces token usage. Parent text is stored **once per `parent_id`** instead of being copied into every child's metadata, and parent ids are derived from the PDF content, so two ingests of the same file line up. Tables are their own parent. A page's tables are also appended to its text parent, so the LLM sees them even when only a text chunk from that page ranks high. If the table chunk itself is among the top results, it is not repeated in the text parent.
- **Hybrid Search (BM25 + Vector):** Combines semantic vector search (ChromaDB) with keyword-based BM25 using Reciprocal Rank Fusion (RRF) to drastically improve retrieval accuracy.
- **Semantic Chunking:** Text is split at semantic topic shifts, with a minimum chunk size (short groups merge into a neighbour, so nothing usable is dropped), one sentence of overlap between neighbours, and a distance floor so a page whose sentences are all equally dissimilar is not split for no reason. Tables remain atomic to preserve their structure for the LLM.
- **Document & Scope-Isolated Layered Caching:** A dual-cache system (exact-match disk cache + ChromaDB semantic cache). Both caches are strictly isolated by a **content hash** of the PDF and the selected search scope. The cache is automatically invalidated if the same document name is rebuilt with new content.

### 🧠 Generation & Verification
- **Query Decomposition (Multi-Hop RAG):** For complex comparative or multi-part questions, the pipeline uses an LLM to break the query into independent sub-questions. It searches the vector store for the original query, the expanded variants, *and* the decomposed sub-queries, drastically improving recall for multi-faceted questions.
- **Intelligent Meta-Query Handling:** Uses strict regex to detect summarization requests (e.g., "what is this file about") and fetches initial pages directly, bypassing the reranker for generic overviews.
- **Balanced Multi-Document Retrieval:** Applies per-document quotas and deduplication, guaranteeing that each selected document contributes at least one chunk to the final context, while filtering out low-scoring noise.
- **Streaming Responses:** Built with Streamlit, generating answers token-by-token for a ChatGPT-like experience.
- **Hybrid LLM Strategy:** Uses `gpt-6-luna` for cost-effective query rewriting, and `Claude Haiku 5.5` for final generation to ensure accurate math reasoning and strict adherence to context.
- **Robust Query Rewriting:** The rewriter's JSON reply is read even when the model wraps it in a code fence or extra text, and a malformed reply is retried once. If it still cannot be parsed, the original question is used and nothing is cached. Expanded queries that drop a year from the standalone query are discarded.
- **Deterministic Answer Verification:** A zero-dependency, pure-Python verifier (`verifier.py`) that audits the answer's **numeric claims**. It normalizes numbers (`2.4 million`, `(1,234)`, years vs quantities, markdown table rows), ignores citation references such as "pages 6 and 7", and separates amount, percentage and percentage-point units. It checks stated arithmetic, derives percentage growth, margins, percentage-point gaps and amount differences from numbers in the same source sentence or table row, compares using the claimed value's printed precision, and quotes the matched sentence/table row (with its header) as evidence. Each claim is labelled `✅ Verified`, `✅ Calculated (Verified Operands)`, `🧮 Partially Supported`, `⚠️ Contradicted`, `❌ Hallucination`, or `✅ No numeric claim`. It is judged against the same parent pages and page tables the model received, so a table that reached the answer is never invisible to it. Qualitative sentences are reported as "No numeric claim" rather than verified.
- **Intelligent Abstention Layer:** To save API costs and prevent hallucinations, the pipeline checks the absolute score of the top-ranked chunk. If the highest-scoring chunk falls below a strict irrelevance threshold, the system immediately abstains from calling the LLM.

### 🛡️ UI & Human-in-the-Loop (HITL)
- **Advanced Deterministic Verifier:** A pure-Python layer that audits the LLM's response claim-by-claim, on the same parent context the generator saw. Each markdown table row is checked on its own with its table header, citation ranges like `pages 6 and 7` are stripped before number extraction, and tolerance is half a unit in the last printed digit of the claimed value (so `31.4` cannot match `31`). Claims are classified as `✅ Verified`, `✅ Calculated (Verified Operands)` (formula shown), `🧮 Partially Supported` (some numbers found), `⚠️ Contradicted` (directionality error), `❌ Hallucination`, or `✅ No numeric claim` (nothing numeric to check).
- **Feedback Logging:** If the user flags a claim with a 👎, the system logs the query, the source snippet, and the user's reason into a local `feedback_log.json` file, building a "Golden Dataset" for future fine-tuning.
- **Developer Mode Toggle:** Hides the verification panel and exposes internal query-rewriting steps (Query Inspector) for researchers and developers.
- **Smart UI Controls:** Includes a sidebar toggle button fix, instant toast notifications for scope changes, and a confirmation dialog to prevent accidental data loss when changing files.

### ⚡ Caching & Performance
- **Document & Scope-Isolated Layered Caching:** A dual-cache system (exact-match disk cache + ChromaDB semantic cache). Both caches are strictly isolated by a unique `document_id` hash and the selected search scope to prevent cross-document cache pollution. Cached entries are also versioned: the semantic cache expires after 7 days and is keyed on the pipeline version. An answer is cached, and served again, only if the verifier flags no claim as ❌ Hallucination, ⚠️ Contradicted or 🧮 Partially Supported, so a wrong answer is regenerated on the next ask instead of being repeated.
- **Batched ONNX Inference:** Optimizes local CPU inference for both embedding (`bekko-embedding`) and reranking (`ms-marco-MiniLM`) models, preventing memory spikes.

---

## 🏗️ Architecture Pipeline

0. **Document-Isolated Semantic Cache:** Checks if a semantically similar question was already answered for the current document and selected scope.
1. **Document Ingestion & Hybrid Extraction:** Native pages go through PyMuPDF for text and Camelot for tables. Pages with almost no extractable text go through **TextLens OCR**, which produces one page-level Markdown `Document` per page. Both paths yield the same `List[Document]` structure. Applies Semantic Chunking to create **Child** chunks, generates context summaries, and maps them to their **Parent** pages.
2. **Query Processing & Decomposition:** Resolves follow-up questions using chat history. It generates multiple expanded queries for better retrieval and uses **Query Decomposition** to break complex multi-hop questions into independent sub-queries. All generated queries (original, expanded, decomposed) are sent to the retriever.
3. **Balanced Hybrid Retrieval:** Fetches candidates using Vector Search and BM25, filtered by `source_document`. For multi-document queries, applies per-document quotas to ensure fair representation.
4. **Fusion & Smart Reranking:** Combines results using RRF and scores them with a local Cross-Encoder. Guarantees the top chunk from each selected document survives the compression filter.
5. **Generation (Parent-Chunking):** Deduplicates the top-ranked child chunks by their `parent_id` and sends only the full Parent pages to Claude Haiku 5.5. Each parent page also includes its page's tables, unless a table is already among the top chunks.
6. **Deterministic Verification:** Post-generation, a rule-based Python layer audits the LLM's answer claim-by-claim against the same parent pages and page tables that were sent to the generator. It checks direct numbers with unit and precision rules, derives percentages/percentage-point deltas from local evidence rows, and reports the supporting sentence or table row.

---

## 🧪 Evaluation Suite

DocLens includes a regression evaluation suite to ensure regression testing and continuous quality improvement.

### Regression Suite (`eval_suite/`)
Includes a diverse set of PDF documents to stress-test the pipeline across different domains:
- `northstar_financial.pdf`: Dense financial tables and calculations.
- `transformers_paper.pdf`: Academic paper with complex table layouts.
- `safety_science.pdf`: Long definition tables and conceptual diagrams.

**Metrics (see `eval_suite/eval_metrics.py` for exact definitions):**
The suite uses `gpt-6-luna` as a judge that receives the question, chat history, expected answer, the generated answer, and the retrieved context. It returns four yes/no checks plus a one-line reason:
- **Answer Accuracy:** the answer is given and matches the expected answer.
- **Faithfulness:** every claim in the answer is supported by the retrieved context.
- **Context Support:** the retrieved context contains the information needed for the expected answer.

Automated metrics, computed without the judge:
- **Retrieval (delivered pages):** Recall@10, MRR@10 and nDCG@10 of the pages the generator actually received, in ranked order, against `expected_pages`.
- **Abstention:** precision and recall over the gold abstention questions (pipeline refused or judge says the answer declines).
- **Verifier Pass Rate** on answerable questions, and **Verifier Wrong-OK** (incorrect answers the numeric verifier still marked verified).
- **Latency:** per-question p50/p95, plus approximate context and answer token counts.
- **Breakdowns:** metrics split by question type (numerical, table_extraction, abstention, etc.), by document, and by level.

Judge API or parse errors are recorded as `judge_error` and excluded from accuracy instead of being counted as incorrect. Each run writes per-question stage results (rewrite, retrieval, generation, verification) and run metadata (commit, models, prompt versions, `PIPELINE_VERSION`, config, build mode) to `eval_suite/eval_report.json` (ignored by git). The committed baseline is the Phase 0 fast-mode run on the 50-question gold set; its summary, caveats and regression thresholds are in `eval_suite/eval_results.md`, and the full per-question report is archived at `eval_suite/baselines/phase0_fast_mode.json`.

To run the evaluation suite (costs money — every question makes rewriter, generation and judge calls):
```bash
python eval_suite/run_eval.py --ids ns_01 --limit 1   # small dry run first
python eval_suite/run_eval.py                        # full set
```
Options: `--ids ns_01,ns_02` runs selected questions; `--limit N` runs the first N; `--report PATH` changes the output file.

*Notes:*
- Set `SKIP_BUILD = True` in `run_eval.py` to reuse the existing `chroma_db/` and skip re-ingestion. The script checks that all evaluation PDFs are present in the index and stops with a clear message if not.
- `DISABLE_SEMANTIC_CACHE = True` (default) makes eval bypass the semantic cache so every question exercises retrieval and generation.
- `USE_LLM_CONTEXT = False` (default) uses fast mode for ingestion (free context prefixes).

## Project Structure

```text
DocLens/
├── app.py                 # Streamlit UI (HITL, Dev Mode, Multi-Doc)
├── chunk_pdf.py           # Semantic chunking logic
├── config.py              # Model paths & chunking configs
├── embedding.py           # ONNX Embedding model wrapper
├── contextualizer.py      # Generates context summaries for chunks (LLM + Diskcache)
├── generate.py            # LLM streaming generation & disk cache
├── inspect_pdf.py         # PDF extraction: PyMuPDF + Camelot (native) / TextLens OCR (scanned)
├── pipeline.py            # Main RAG orchestrator (Multi-doc logic & Meta-query)
├── query_rewriter.py      # Query resolution and expansion
├── reranker.py            # ONNX Cross-Encoder wrapper with Smart Boost
├── retriever.py           # Hybrid Search (Vector + BM25) & RRF
├── semantic_cache.py      # ChromaDB-based semantic cache (document-isolated)
├── vector_store.py        # ChromaDB management (Multi-doc support)
├── verifier.py            # Pure-Python deterministic answer verification
├── requirements.txt
├── eval_suite/            # Regression testing (data, questions.json, run_eval.py, eval_metrics.py)
│   ├── eval_results.md    # Baseline summary, caveats and regression thresholds
│   └── baselines/
│       └── phase0_fast_mode.json  # Committed Phase 0 baseline report (per-question)
├── eval_judge_cache/      # Diskcache for LLM-as-a-Judge (ignored by git)
└── .streamlit             # for dark mode switch in streamlit
```

## Requirements

- Python 3.14 is recommended for the current development setup.
- The Python packages listed in `requirements.txt`.
- Access to the local embedding and reranker model files.
- **Tesseract is NOT required.** The OCR path uses TextLens, which ships a self-contained pure-Python engine and downloads its model (~31 MB) on first use.
- An API endpoint and credentials compatible with the answer-generation code.

## Installation

Clone the repository:

```bash
git clone https://github.com/SinaPars9/DocLens.git
cd DocLens
```

Install the dependencies:

```bash
pip install -r requirements.txt
```
## Download Local Models:
Ensure the ONNX models are placed in your local directory (e.g., E:\models\). Update the paths in config.py if necessary

## Configuration

DocLens uses local model files for embedding and reranking. Configure their paths to match your environment.

If answer generation requires an API key, configure it using the environment-variable names expected by the code. Keep credentials in your local `.env` file or environment, and **never commit secrets to GitHub**.
Open `config.py` to update model paths, chunking thresholds (`SEMANTIC_THRESHOLD_PERCENTILE`), and retrieval limits (`TOP_K_RETRIEVE`).

Before running the project, verify that:

- The embedding model path is correct.
- The reranker model and tokenizer paths are correct.
- The API endpoint, model name, and credentials are configured.
- The configured model and API are accessible.

## Running the Application

Start the Streamlit interface:
*Note: The system automatically creates an `llm_cache/` folder to store previous responses. If you want to clear the cache and force the system to fetch fresh answers from the API, simply delete this folder. Answers cached before a change to how parent context is built (e.g. table handling) are not refreshed automatically, so delete `llm_cache/` and the `semantic_cache` collection in `chroma_db/` after such a change.*
```bash
streamlit run app.py
```

Open the local URL printed in the terminal.

Upload one or two PDFs, build the vector database, ask a question, and inspect the retrieved chunks alongside the generated answer.



## Limitations

**Complex PDF Layouts (Nested Tables):** While Camelot handles standard bordered tables perfectly, deeply nested tables or highly irregular multi-column layouts may still require vision-based extraction (e.g., GPT-4o Vision) in future iterations.

**Tables in Scanned PDFs:** Unlike native PDFs (where tables become separate `type="table"` documents), tables in scanned PDFs are kept inline as HTML `<table>` blocks inside the page Markdown. Semantic chunking handles them fine, but they are not isolated as atomic chunks.

**Mixed-Intent Meta-Queries:** Questions that combine metadata retrieval with content explanation (e.g., "what year is this from and what is it about?") may fail the reranker threshold and trigger an abstention. Workaround: ask the two questions separately. Slated for improvement in the Adaptive Routing phase.

**Small Talk Handling:** The query rewriter (Gpt-6-luna) sometimes over-eagerly resolves greetings or gratitude (e.g., "thank you") back to the previous query, causing a duplicate response. A system prompt fix is planned.

**Multilingual Support:** The current pipeline is optimized for English. Future iterations will focus on Persian/Arabic RTL support, requiring different embedding models (e.g., BGE-M3) and updated regex patterns for the verifier.

## 🛠️ Tech Stack

- **UI:** Streamlit
- **PDF Processing:** PyMuPDF, pdfplumber, **Camelot** (for structured table extraction), **TextLens OCR** (for scanned PDFs)
- **Data Transformation:** Pandas, Tabulate (for Markdown table conversion)
- **Vector Store:** ChromaDB
- **Keyword Search:** rank_bm25
- **Local Inference:** ONNX Runtime, Tokenizers
- **LLMs:** Claude Haiku 5.5 (Generation), Gpt-6-luna (Query Rewriting)
- **Verification & Evaluation:** Pure-Python (Deterministic Regex), Custom LLM Judge
- **Caching & Data Logging:** Diskcache, JSON (for HITL Golden Dataset feedback)

