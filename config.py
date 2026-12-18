from pathlib import Path

# ==========================================
# Local Model Paths
# ==========================================
EMBEDDING_MODEL_DIR = Path(r"E:\models\bekko-embedding-v1-a8m")
RERANKER_MODEL_DIR = Path(r"E:\models\reranker")

# ==========================================
# RAG & Chunking Settings
# ==========================================

SEMANTIC_BUFFER_SIZE = 2
SEMANTIC_THRESHOLD_PERCENTILE = 70
# Floor for a semantic break. Measured on the three eval PDFs: adjacent
# two-sentence windows sit at 0.42-0.92 cosine distance for this embedding
# model (p50 = 0.62, p70 = 0.72, p85 = 0.80, p95 = 0.87), so the percentile rule
# alone splits pages whose windows are all equally (dis)similar. 0.80 keeps the
# break at the largest jumps only. Re-measure when the embedding model changes.
SEMANTIC_ABSOLUTE_DISTANCE = 0.80
# Sentence groups smaller than this join a neighbour instead of becoming a
# chunk that is too short to retrieve well.
MIN_CHUNK_CHARS = 250
# Repeat the last N sentences of the previous chunk for boundary cases.
SEMANTIC_CHUNK_OVERLAP_SENTENCES = 1


FALLBACK_CHUNK_SIZE = 1000
FALLBACK_CHUNK_OVERLAP = 150

TOP_K_RETRIEVE = 25
TOP_K_FINAL = 10

# ==========================================
# Cache Versioning
# ==========================================

# Bump when retrieval, chunking or verification output changes in a way the
# cache keys cannot see (the PDF hash and prompt hash do not cover them).
PIPELINE_VERSION = "v2"
# Semantic-cache entries older than this are ignored and not served.
SEMANTIC_CACHE_TTL_SECONDS = 7 * 24 * 60 * 60
