"""
离线构建 FAISS 索引 CLI。

在 backend 目录执行:
    uv run python scripts/build_index.py
"""

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.rag.ingest import build_index
from app.rag.retriever import clear_vectorstore_cache


def main() -> None:
    """构建索引并清空运行中服务可能缓存的旧 FAISS 实例。"""
    build_index()
    clear_vectorstore_cache()


if __name__ == "__main__":
    main()
