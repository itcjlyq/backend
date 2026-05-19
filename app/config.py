"""应用配置：从 backend/.env 读取环境变量，由 pydantic-settings 校验与缓存。"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/ 目录绝对路径，用于默认 FAISS 索引位置
BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """全局配置项；字段名与环境变量同名（大写），如 DATABASE_URL。"""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "zsAgent API"
    cors_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:8081,http://127.0.0.1:8081,"
        "http://localhost:19006,http://127.0.0.1:19006"
    )

    database_url: str = Field(
        default="postgresql+asyncpg://zsagent:zsagent@127.0.0.1:5432/zsagent",
        description="Async SQLAlchemy URL (asyncpg)",
    )

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    faiss_dir: Path = Field(default=BACKEND_DIR / "data" / "faiss")
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    rag_top_k: int = 4
    # FAISS L2 距离阈值：越小越相似；超过则视为知识库不足以回答（触发 Tavily）
    rag_score_threshold: float = 1.05
    chat_history_limit: int = 20

    tavily_api_key: str = ""
    tavily_max_results: int = 5
    tavily_search_depth: str = "basic"

    medical_disclaimer: str = (
        "本回答仅供心理健康科普与自助参考，不构成医学诊断或治疗建议，不能替代持证医疗专业人员。"
        "如出现自伤/伤人念头或紧急情况，请立即联系当地急救或危机干预服务。"
    )


@lru_cache
def get_settings() -> Settings:
    """返回单例配置；进程内缓存，修改 .env 后需重启服务生效。"""
    return Settings()
