"""Cached model revisions observed locally; downloads require explicit opt-in."""
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
NLI_REVISION = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"

# Small alternatives for retrieval experiments (CPU, local cache only).
BGE_EMBEDDER = "BAAI/bge-small-en-v1.5"
BGE_EMBEDDING_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MINILM_L12_RERANKER = "cross-encoder/ms-marco-MiniLM-L12-v2"
MINILM_L12_REVISION = "7b0235231ca2674cb8ca8f022859a6eba2b1c968"
