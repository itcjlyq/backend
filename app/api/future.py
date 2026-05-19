"""Phase 2+ 预留路由：多模态统一分析入口，当前返回 501。"""

from fastapi import APIRouter, HTTPException

from app.schemas.chat import AnalyzeRequest

router = APIRouter(prefix="/api/v1", tags=["future"])


@router.post("/analyze")
async def analyze_multimodal(_body: AnalyzeRequest) -> None:
    """语音韵律 / EEG 等统一分析接口占位，尚未实现。"""
    raise HTTPException(
        status_code=501,
        detail="Phase 2+ 多模态（语音韵律 / EEG 等）尚未启用；当前仅支持文本问答。",
    )
