"""对话 API：支持非流式 JSON 与 SSE 流式两种响应。"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from sse_starlette import EventSourceResponse
from sse_starlette.event import ServerSentEvent

from app.chains.rag_chat import run_chat, stream_chat
from app.deps import DbSession
from app.schemas.chat import ChatRequest, ChatResponse, MessageCitationOut

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.post("/chat", response_model=None)
async def chat(db: DbSession, body: ChatRequest) -> ChatResponse | EventSourceResponse:
    """
    发送用户消息并获取助手回复。

    - stream=false：等待完整生成后返回 ChatResponse
    - stream=true：SSE 事件序列 status → meta → token* → final（或 error）
    """
    if body.stream:

        async def sse() -> Any:
            """将 rag_chat.stream_chat 产出映射为 Server-Sent Events。"""
            async for kind, payload in stream_chat(
                db,
                device_id=body.device_id,
                session_id=body.session_id,
                user_text=body.message,
            ):
                if kind == "token":
                    yield ServerSentEvent(
                        data=json.dumps({"type": "token", "text": payload}, ensure_ascii=False)
                    )
                elif kind == "status":
                    yield ServerSentEvent(
                        data=json.dumps({"type": "status", **payload}, ensure_ascii=False)
                    )
                elif kind == "meta":
                    yield ServerSentEvent(
                        data=json.dumps({"type": "meta", **payload}, ensure_ascii=False)
                    )
                elif kind == "final":
                    yield ServerSentEvent(
                        data=json.dumps({"type": "final", **payload}, ensure_ascii=False)
                    )
                elif kind == "error":
                    yield ServerSentEvent(
                        data=json.dumps({"type": "error", **payload}, ensure_ascii=False)
                    )

        return EventSourceResponse(
            sse(),
            ping=15,
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        sid, mid, answer, cites, disclaimer = await run_chat(
            db,
            device_id=body.device_id,
            session_id=body.session_id,
            user_text=body.message,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception:
        logger.exception("非流式对话失败")
        raise HTTPException(status_code=500, detail="对话失败") from None

    return ChatResponse(
        session_id=sid,
        assistant_message_id=mid,
        answer=answer,
        citations=[MessageCitationOut.model_validate(c) for c in cites],
        disclaimer=disclaimer,
    )
