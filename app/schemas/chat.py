"""API 请求/响应 Pydantic 模型，与路由层和前端 JSON 字段对应。"""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class SessionCreate(BaseModel):
    """POST /api/v1/sessions 请求体。"""

    device_id: str = Field(..., min_length=1, max_length=128)


class SessionOut(BaseModel):
    """会话列表/创建接口的返回结构。"""

    id: uuid.UUID
    user_id: uuid.UUID
    title: str | None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class MessageCitationOut(BaseModel):
    """单条 RAG 引用：文档路径/标题、片段、相似度分数。"""

    doc_title: str
    snippet: str
    score: float | None = None


class MessageOut(BaseModel):
    """历史消息（含 citations 列表）。"""

    id: uuid.UUID
    role: str
    content: str
    modality: str
    created_at: datetime
    citations: list[MessageCitationOut] = []

    model_config = {"from_attributes": True}


class ChatRequest(BaseModel):
    """POST /api/v1/chat；stream=true 时返回 SSE 而非 JSON。"""

    device_id: str = Field(..., min_length=1, max_length=128)
    session_id: uuid.UUID | None = None
    message: str = Field(..., min_length=1, max_length=32000)
    stream: bool = False


class ChatResponse(BaseModel):
    """非流式对话完整响应。"""

    session_id: uuid.UUID
    assistant_message_id: uuid.UUID
    answer: str
    citations: list[MessageCitationOut]
    disclaimer: str


class AnalyzeRequest(BaseModel):
    """统一分析 DTO：首期仅使用 text；其余字段为后续多模态预留。"""

    text: str = Field(..., min_length=1)
    audio_url: str | None = None
    eeg_payload: dict | None = None
