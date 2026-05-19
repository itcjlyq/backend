"""离线知识库入库：Markdown → 文本切块 → 嵌入 → 写入 FAISS 目录。"""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings

logger = logging.getLogger(__name__)


def _load_markdown_documents(knowledge_dir: Path) -> list[Document]:
    """递归加载 knowledge_dir 下全部 .md 文件为 LangChain Document。"""
    if not knowledge_dir.is_dir():
        logger.warning("知识库目录不存在: %s", knowledge_dir)
        return []
    loader = DirectoryLoader(
        str(knowledge_dir),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        silent_errors=True,
    )
    return loader.load()


def build_index() -> Path:
    """
    从 backend/knowledge/ 读取 Markdown，切块后写入 settings.faiss_dir。

    无文档时写入占位块，避免检索层完全不可用。
    返回索引目录路径。
    """
    settings = get_settings()
    knowledge_dir = Path(__file__).resolve().parents[2] / "knowledge"
    settings.faiss_dir.mkdir(parents=True, exist_ok=True)

    docs = _load_markdown_documents(knowledge_dir)
    if not docs:
        logger.warning("未找到任何 .md 文档，将创建空向量库占位（检索结果为空）。")
        docs = [
            Document(
                page_content="（占位）当前知识库暂无指南文本。请将权威指南 Markdown 放入 knowledge/ 目录后重新运行索引脚本。",
                metadata={"source": "_placeholder.md"},
            )
        ]

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    splits = splitter.split_documents(docs)

    emb = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vs = FAISS.from_documents(splits, emb)
    vs.save_local(str(settings.faiss_dir))
    logger.info("FAISS 索引已写入 %s", settings.faiss_dir)
    return settings.faiss_dir
