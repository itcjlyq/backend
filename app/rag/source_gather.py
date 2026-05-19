"""检索编排：本地 FAISS 优先，不足时回退 Tavily 联网搜索。"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Literal

from langchain_core.documents import Document

from app.config import Settings, get_settings
from app.rag.retriever import retrieve_with_scores
from app.rag.tavily_search import tavily_search

logger = logging.getLogger(__name__)

SourceMode = Literal["kb", "web", "kb_insufficient"]


@dataclass
class RetrievalResult:
    """一次用户提问对应的上下文来源。"""

    kb_docs: list[tuple[Document, float]]
    web_docs: list[tuple[Document, float]]
    mode: SourceMode
    used_web: bool


def _is_placeholder(doc: Document) -> bool:
    src = str(doc.metadata.get("source", ""))
    return src.endswith("_placeholder.md") or src == "_placeholder.md"


def is_kb_insufficient(docs: list[tuple[Document, float]], settings: Settings | None = None) -> bool:
    """
    判断本地知识库是否不足以回答问题。

    - 无结果、仅占位文档、或最佳 L2 距离大于阈值（越大越不相似）时视为不足。
    """
    settings = settings or get_settings()
    if not docs:
        return True
    real = [(d, s) for d, s in docs if not _is_placeholder(d)]
    if not real:
        return True
    best_distance = min(s for _, s in real)
    return best_distance > settings.rag_score_threshold


async def gather_sources(user_text: str) -> RetrievalResult:
    """
    先检索本地知识库；不足且已配置 TAVILY_API_KEY 时联网搜索。
    """
    settings = get_settings()
    kb_docs = await asyncio.to_thread(retrieve_with_scores, user_text)

    if not is_kb_insufficient(kb_docs, settings):
        return RetrievalResult(kb_docs=kb_docs, web_docs=[], mode="kb", used_web=False)

    if not settings.tavily_api_key.strip():
        logger.info("知识库不足且未配置 TAVILY_API_KEY，跳过联网搜索")
        return RetrievalResult(kb_docs=kb_docs, web_docs=[], mode="kb_insufficient", used_web=False)

    web_docs = await asyncio.to_thread(tavily_search, user_text)
    if web_docs:
        return RetrievalResult(kb_docs=kb_docs, web_docs=web_docs, mode="web", used_web=True)

    logger.warning("知识库不足且 Tavily 未返回结果")
    return RetrievalResult(kb_docs=kb_docs, web_docs=[], mode="kb_insufficient", used_web=False)
