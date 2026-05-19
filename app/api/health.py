"""健康检查与连通性探针，无需数据库。"""

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    """负载均衡/容器探活用，返回 status=ok。"""
    return {"status": "ok"}


@router.get("/api/v1/hello")
def hello() -> dict[str, str]:
    """简单连通测试，确认 API 进程已启动。"""
    return {"message": "zsAgent backend is running"}
