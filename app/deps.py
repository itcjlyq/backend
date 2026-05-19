"""FastAPI 依赖注入：数据库会话等可复用类型别名。"""

from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db

# 路由函数参数写 db: DbSession 即可自动注入异步 Session
DbSession = Annotated[AsyncSession, Depends(get_db)]
