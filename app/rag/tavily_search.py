"""Tavily 联网搜索：知识库检索不足时作为补充来源。"""

from __future__ import annotations

import logging

from langchain_core.documents import Document

from app.config import get_settings

logger = logging.getLogger(__name__)


def tavily_search(query: str, max_results: int | None = None) -> list[tuple[Document, float]]:
    """
    调用 Tavily Search API，返回与 FAISS 检索相同结构的 (Document, score) 列表。

    metadata: source=url, title, url, origin=tavily
    """
    settings = get_settings()
    api_key = settings.tavily_api_key.strip()
    if not api_key:
        return []

    k = max_results if max_results is not None else settings.tavily_max_results

    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=api_key)
        res = client.search(
            query=query,
            max_results=k,
            search_depth=settings.tavily_search_depth,
            include_answer=False,
        )
    except Exception:
        logger.exception("Tavily 搜索失败")
        return []

    out: list[tuple[Document, float]] = []
    for i, item in enumerate(res.get("results") or []):
        content = (item.get("content") or "").strip()
        if not content:
            continue
        title = (item.get("title") or "网络来源").strip()
        url = (item.get("url") or "").strip()
        label = f"{title} | {url}" if url else title
        score_raw = item.get("score")
        score = float(score_raw) if score_raw is not None else max(0.0, 1.0 - i * 0.05)
        out.append(
            (
                Document(
                    page_content=content,
                    metadata={
                        "source": label,
                        "title": title,
                        "url": url,
                        "origin": "tavily",
                    },
                ),
                score,
            )
        )
    return out
