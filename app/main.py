"""FastAPI 应用工厂：注册路由、CORS、生命周期（关闭时释放数据库连接池）。"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import chat, future, health, sessions
from app.config import get_settings
from app.db.session import engine

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时不做额外初始化；关闭时 dispose 异步引擎。"""
    yield
    await engine.dispose()


app = FastAPI(title=settings.app_name, lifespan=lifespan)

# 允许 Web / Expo 开发端口跨域访问 API
origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(sessions.router)
app.include_router(chat.router)
app.include_router(future.router)
