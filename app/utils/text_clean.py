"""模型输出后处理：去除 Markdown 星号强调等。"""

from __future__ import annotations

import re


def strip_markdown_asterisks(text: str) -> str:
    """去掉 **粗体**、*斜体*、__粗体__ 等标记，保留正文。"""
    if not text:
        return text
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.DOTALL)
        text = re.sub(r"__(.+?)__", r"\1", text, flags=re.DOTALL)
        text = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"\1", text)
    return text
