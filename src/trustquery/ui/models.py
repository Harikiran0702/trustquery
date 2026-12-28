"""Opt-in startup for the two pinned search models."""
import logging

import streamlit as st

from trustquery.hybrid_candidate_sections import models
from trustquery.model_settings import (
    BGE_EMBEDDER, BGE_EMBEDDING_REVISION, MINILM_L12_RERANKER, MINILM_L12_REVISION,
)


@st.cache_resource(show_spinner=False)
def download_search_models():
    try:
        from huggingface_hub import snapshot_download

        for repo, revision in ((BGE_EMBEDDER, BGE_EMBEDDING_REVISION),
                               (MINILM_L12_RERANKER, MINILM_L12_REVISION)):
            snapshot_download(repo_id=repo, revision=revision, token=False,
                              allow_patterns=['*.json', '*.txt', '*.safetensors', '*.model'])
        models(BGE_EMBEDDER, BGE_EMBEDDING_REVISION, MINILM_L12_RERANKER, MINILM_L12_REVISION)
    except Exception as exc:
        logging.getLogger(__name__).warning('Search model startup failed (%s)', type(exc).__name__)
        return False
    return True
