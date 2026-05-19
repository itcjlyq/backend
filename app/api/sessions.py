"""会话 CRUD：创建会话、按设备列出会话、拉取会话内历史消息。"""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.chains.rag_chat import get_or_create_user
from app.db.models import ChatSession, Message, User
from app.deps import DbSession
from app.schemas.chat import MessageCitationOut, MessageOut, SessionCreate, SessionOut

router = APIRouter(prefix="/api/v1", tags=["sessions"])


@router.post("/sessions", response_model=SessionOut)
async def create_session(db: DbSession, body: SessionCreate) -> ChatSession:
    """为 device_id 对应用户新建空会话（无首条消息）。"""
    user = await get_or_create_user(db, body.device_id)
    s = ChatSession(user_id=user.id, title=None)
    db.add(s)
    await db.commit()
    await db.refresh(s)
    return s


@router.get("/sessions", response_model=list[SessionOut])
async def list_sessions(db: DbSession, device_id: str = Query(..., min_length=1)) -> list[ChatSession]:
    """按 updated_at 倒序返回该设备下的全部会话。"""
    user = await get_or_create_user(db, device_id)
    r = await db.execute(
        select(ChatSession)
        .where(ChatSession.user_id == user.id)
        .order_by(ChatSession.updated_at.desc())
    )
    return list(r.scalars().all())


@router.get("/sessions/{session_id}/messages", response_model=list[MessageOut])
async def list_messages(
    db: DbSession,
    session_id: UUID,
    device_id: str = Query(..., min_length=1),
) -> list[MessageOut]:
    """校验会话归属后，按时间正序返回消息及每条 assistant 消息的 citations。"""
    r = await db.execute(
        select(ChatSession)
        .join(User, ChatSession.user_id == User.id)
        .where(ChatSession.id == session_id, User.device_id == device_id)
    )
    if r.scalar_one_or_none() is None:
        raise HTTPException(status_code=404, detail="会话不存在或无权访问")

    r2 = await db.execute(
        select(Message)
        .options(selectinload(Message.citations))
        .where(Message.session_id == session_id)
        .order_by(Message.created_at.asc())
    )
    rows = list(r2.scalars().all())
    out: list[MessageOut] = []
    for m in rows:
        cites = [
            MessageCitationOut(doc_title=c.doc_title, snippet=c.chunk_text, score=c.score) for c in m.citations
        ]
        out.append(
            MessageOut(
                id=m.id,
                role=m.role,
                content=m.content,
                modality=m.modality,
                created_at=m.created_at,
                citations=cites,
            )
        )
    return out
