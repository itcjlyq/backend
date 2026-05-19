"""
RAG 对话核心链路：检索知识库 →（不足时）Tavily 联网搜索 → 拼装提示 → DeepSeek → 落库。
被 app.api.chat 调用；会话/用户辅助函数也被 sessions 路由复用。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.db.models import ChatSession, Message, MessageCitation, User
from app.rag.prompts import DEFAULT_EEG_SUMMARY, DEFAULT_VOICE_SUMMARY, RAG_SYSTEM_TEMPLATE
from app.rag.retriever import retrieve_with_scores
from app.rag.source_gather import RetrievalResult, gather_sources, is_kb_insufficient
from app.rag.tavily_search import tavily_search
from app.utils.text_clean import strip_markdown_asterisks

logger = logging.getLogger(__name__)


def _chunk_text(piece: object) -> str:
    """从 LangChain 流式块中提取文本（兼容 str / 多模态 list）。"""
    if piece is None:
        return ""
    if isinstance(piece, str):
        return piece
    if isinstance(piece, list):
        parts: list[str] = []
        for block in piece:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(piece)


def _format_doc_block(docs: list[tuple[Document, float]], *, label: str, tag: str) -> str:
    """将文档块格式化为带编号的摘录文本。"""
    if not docs:
        return f"（无{label}）"
    lines: list[str] = []
    for i, (d, score) in enumerate(docs, start=1):
        src = d.metadata.get("source", "unknown")
        lines.append(
            f"[{tag}-{i}] 来源: {src}\n{d.page_content}\n"
            f"（相关度分数: {float(score):.4f}，仅供参考）"
        )
    return "\n\n".join(lines)


def citations_payload(docs: list[tuple[Document, float]]) -> list[dict[str, Any]]:
    """构造 API/SSE 返回用的引用列表，snippet 截断至 800 字符。"""
    out: list[dict[str, Any]] = []
    for d, score in docs:
        origin = d.metadata.get("origin", "kb")
        title = str(d.metadata.get("source", "unknown"))
        if origin == "tavily" and d.metadata.get("title"):
            url = d.metadata.get("url") or ""
            title = f"{d.metadata['title']} | {url}" if url else str(d.metadata["title"])
        out.append(
            {
                "doc_title": title,
                "snippet": d.page_content[:800],
                "score": float(score),
            }
        )
    return out


def _prompt_blocks_from_retrieval(retrieval: RetrievalResult) -> tuple[str, str, list[dict[str, Any]]]:
    """根据检索结果生成系统提示中的本地/网络摘录块与对外 citations。"""
    if retrieval.used_web:
        kb_block = _format_doc_block(retrieval.kb_docs, label="本地相关摘录", tag="本地")
        if retrieval.kb_docs and is_kb_insufficient(retrieval.kb_docs):
            kb_block = "（本地知识库未找到足够相关依据）\n" + kb_block
        web_block = _format_doc_block(retrieval.web_docs, label="网络检索结果", tag="网络")
        cites = citations_payload(retrieval.web_docs)
        return kb_block, web_block, cites

    kb_block = _format_doc_block(retrieval.kb_docs, label="匹配指南摘录", tag="本地")
    web_block = "（本次未启用；仅使用本地知识库）"
    cites = citations_payload(retrieval.kb_docs)
    return kb_block, web_block, cites


def _system_content(settings: Settings, guidelines_block: str, web_guidelines_block: str) -> str:
    """填充 RAG 系统提示模板。"""
    return RAG_SYSTEM_TEMPLATE.format(
        disclaimer=settings.medical_disclaimer,
        guidelines=guidelines_block,
        web_guidelines=web_guidelines_block,
        voice_summary=DEFAULT_VOICE_SUMMARY,
        eeg_summary=DEFAULT_EEG_SUMMARY,
    )


async def _gather_sources_for_stream(user_text: str) -> tuple[RetrievalResult, list[tuple[str, Any]]]:
    """
    流式场景下的检索：返回 RetrievalResult 及需要先下发的 status 事件列表。
    """
    settings = get_settings()
    statuses: list[tuple[str, Any]] = []
    kb_docs = await asyncio.to_thread(retrieve_with_scores, user_text)

    if not is_kb_insufficient(kb_docs, settings):
        return RetrievalResult(kb_docs=kb_docs, web_docs=[], mode="kb", used_web=False), statuses

    if not settings.tavily_api_key.strip():
        statuses.append(
            (
                "status",
                {
                    "phase": "kb_insufficient",
                    "message": "知识库暂无足够依据（未配置联网搜索）…",
                },
            )
        )
        return (
            RetrievalResult(kb_docs=kb_docs, web_docs=[], mode="kb_insufficient", used_web=False),
            statuses,
        )

    statuses.append(
        (
            "status",
            {"phase": "web_search", "message": "知识库暂无足够依据，正在联网搜索…"},
        )
    )
    web_docs = await asyncio.to_thread(tavily_search, user_text)
    if web_docs:
        return (
            RetrievalResult(kb_docs=kb_docs, web_docs=web_docs, mode="web", used_web=True),
            statuses,
        )

    statuses.append(
        ("status", {"phase": "web_empty", "message": "联网搜索未获得结果，将基于有限依据回答…"})
    )
    return (
        RetrievalResult(kb_docs=kb_docs, web_docs=[], mode="kb_insufficient", used_web=False),
        statuses,
    )


def _build_llm(*, stream: bool) -> ChatOpenAI:
    """创建 DeepSeek 兼容的 ChatOpenAI 客户端；未配置 API Key 时抛 RuntimeError。"""
    s = get_settings()
    key = s.deepseek_api_key.strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY 未配置")
    return ChatOpenAI(
        api_key=key,
        base_url=s.deepseek_base_url.rstrip("/"),
        model=s.deepseek_model,
        temperature=0.9,
        streaming=stream,
    )


async def _history_messages(db: AsyncSession, session_id: UUID, limit: int) -> list[BaseMessage]:
    """读取最近 limit 条历史消息，转为 LangChain HumanMessage/AIMessage 列表。"""
    q = (
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at.desc())
        .limit(limit)
    )
    r = await db.execute(q)
    rows = list(r.scalars().all())
    rows.reverse()
    msgs: list[BaseMessage] = []
    for m in rows:
        if m.role == "user":
            msgs.append(HumanMessage(content=m.content))
        elif m.role == "assistant":
            msgs.append(AIMessage(content=m.content))
    return msgs


async def get_or_create_user(db: AsyncSession, device_id: str) -> User:
    """按 device_id 查找用户，不存在则插入并 flush（不 commit）。"""
    r = await db.execute(select(User).where(User.device_id == device_id))
    u = r.scalar_one_or_none()
    if u:
        return u
    u = User(device_id=device_id)
    db.add(u)
    await db.flush()
    return u


async def resolve_session(
    db: AsyncSession, *, user: User, session_id: UUID | None
) -> ChatSession:
    """
    解析目标会话：传入 session_id 时校验归属；为 None 时新建会话。
    不存在或越权时抛出 ValueError。
    """
    if session_id is not None:
        r = await db.execute(
            select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user.id)
        )
        s = r.scalar_one_or_none()
        if s is None:
            raise ValueError("会话不存在或不属于当前设备")
        return s
    s = ChatSession(user_id=user.id, title=None)
    db.add(s)
    await db.flush()
    return s


async def run_chat(
    db: AsyncSession,
    *,
    device_id: str,
    session_id: UUID | None,
    user_text: str,
) -> tuple[UUID, UUID, str, list[dict[str, Any]], str]:
    """
    非流式完整对话：检索 →（可选 Tavily）→ LLM 一次生成 → 写库 commit。

    返回 (session_id, assistant_message_id, answer, citations, disclaimer)。
    """
    settings = get_settings()
    if not settings.deepseek_api_key.strip():
        raise RuntimeError("DEEPSEEK_API_KEY 未配置")

    user = await get_or_create_user(db, device_id)
    session = await resolve_session(db, user=user, session_id=session_id)

    retrieval = await gather_sources(user_text)
    guidelines, web_guidelines, cites = _prompt_blocks_from_retrieval(retrieval)
    system = _system_content(settings, guidelines, web_guidelines)

    history = await _history_messages(db, session.id, settings.chat_history_limit)
    llm_messages: list[BaseMessage] = [SystemMessage(content=system), *history, HumanMessage(content=user_text)]

    user_msg = Message(session_id=session.id, role="user", content=user_text, modality="text")
    db.add(user_msg)
    if not session.title:
        session.title = user_text.strip()[:64] or "新对话"
    session.updated_at = datetime.now(UTC)
    await db.flush()

    llm = _build_llm(stream=False)
    try:
        resp = await llm.ainvoke(llm_messages)
    except Exception:
        logger.exception("LLM 调用失败")
        await db.rollback()
        raise

    answer = strip_markdown_asterisks(str(resp.content))
    usage_raw = getattr(resp, "response_metadata", None) or {}
    token_usage: dict[str, Any] | None = {"raw": usage_raw} if usage_raw else None

    asst = Message(
        session_id=session.id,
        role="assistant",
        content=answer,
        modality="text",
        token_usage=token_usage,
    )
    db.add(asst)
    await db.flush()

    for c in cites:
        db.add(
            MessageCitation(
                message_id=asst.id,
                doc_title=c["doc_title"],
                chunk_text=c["snippet"],
                score=c.get("score"),
            )
        )
    session.updated_at = datetime.now(UTC)
    await db.commit()
    await db.refresh(asst)
    return session.id, asst.id, answer, cites, settings.medical_disclaimer


async def stream_chat(
    db: AsyncSession,
    *,
    device_id: str,
    session_id: UUID | None,
    user_text: str,
) -> AsyncIterator[tuple[str, Any]]:
    """
    流式对话生成器。

    产出 (kind, payload) 元组：
    - status: phase（retrieving / web_search / generating）进度提示
    - meta: session_id、disclaimer、citations
    - token: 增量文本片段
    - final: assistant_message_id
    - error: {message: ...}
    """
    settings = get_settings()
    if not settings.deepseek_api_key.strip():
        yield ("error", {"message": "DEEPSEEK_API_KEY 未配置"})
        return

    try:
        yield ("status", {"phase": "preparing", "message": "正在准备会话…"})
        user = await get_or_create_user(db, device_id)
        session = await resolve_session(db, user=user, session_id=session_id)

        yield ("status", {"phase": "retrieving", "message": "正在检索知识库…"})
        retrieval, extra_statuses = await _gather_sources_for_stream(user_text)
        for ev in extra_statuses:
            yield ev

        guidelines, web_guidelines, cites = _prompt_blocks_from_retrieval(retrieval)
        system = _system_content(settings, guidelines, web_guidelines)
        history = await _history_messages(db, session.id, settings.chat_history_limit)
        llm_messages: list[BaseMessage] = [SystemMessage(content=system), *history, HumanMessage(content=user_text)]

        user_msg = Message(session_id=session.id, role="user", content=user_text, modality="text")
        db.add(user_msg)
        if not session.title:
            session.title = user_text.strip()[:64] or "新对话"
        session.updated_at = datetime.now(UTC)
        await db.flush()

        yield (
            "meta",
            {
                "session_id": str(session.id),
                "disclaimer": settings.medical_disclaimer,
                "citations": cites,
                "source_mode": retrieval.mode,
                "used_web_search": retrieval.used_web,
            },
        )

        yield ("status", {"phase": "generating", "message": "正在生成回答…"})
        llm = _build_llm(stream=True)
        buf: list[str] = []
        async for chunk in llm.astream(llm_messages):
            piece = _chunk_text(chunk.content)
            if piece:
                buf.append(piece)
                yield ("token", piece)

        answer = strip_markdown_asterisks("".join(buf))
        asst = Message(
            session_id=session.id,
            role="assistant",
            content=answer,
            modality="text",
            token_usage=None,
        )
        db.add(asst)
        await db.flush()
        for c in cites:
            db.add(
                MessageCitation(
                    message_id=asst.id,
                    doc_title=c["doc_title"],
                    chunk_text=c["snippet"],
                    score=c.get("score"),
                )
            )
        session.updated_at = datetime.now(UTC)
        await db.commit()
        yield ("final", {"assistant_message_id": str(asst.id)})
    except Exception as e:
        logger.exception("流式对话失败")
        await db.rollback()
        yield ("error", {"message": str(e)})
