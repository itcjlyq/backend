"""FAISS 向量库加载与相似度检索；嵌入模型与索引路径来自 config。"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

from langchain_core.documents import Document

from app.config import get_settings

if TYPE_CHECKING:
    from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_embeddings():
    """懒加载 HuggingFace 中文嵌入模型（进程内单例）。"""
    from langchain_community.embeddings import HuggingFaceEmbeddings

    s = get_settings()
    return HuggingFaceEmbeddings(
        model_name=s.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=4)
def _load_faiss_cached(path_str: str) -> FAISS:
    """从磁盘加载 FAISS 索引；path 作为缓存键。"""
    from langchain_community.vectorstores import FAISS

    return FAISS.load_local(path_str, _get_embeddings(), allow_dangerous_deserialization=True)


def clear_vectorstore_cache() -> None:
    """重建索引后调用，避免服务仍使用旧向量库。"""
    _load_faiss_cached.cache_clear()


def get_store() -> FAISS | None:
    """若 faiss_dir 不存在或加载失败则返回 None（检索结果为空）。"""
    path = get_settings().faiss_dir
    if not path.exists():
        clear_vectorstore_cache()
        return None
    try:
        return _load_faiss_cached(str(path.resolve()))
    except Exception:
        logger.exception("加载 FAISS 失败")
        return None


def retrieve_with_scores(query: str, k: int | None = None) -> list[tuple[Document, float]]:
    """
    对用户问题做 top-k 相似度检索。

    返回 (Document, score) 列表；无索引或异常时返回空列表。
    """
    s = get_settings()
    k = k if k is not None else s.rag_top_k
    store = get_store()
    if store is None:
        return []
    try:
        return store.similarity_search_with_score(query, k=k)
    except Exception:
        logger.exception("检索失败")
        return []
