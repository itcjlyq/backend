"""后端进程入口：通过 uvicorn 启动 FastAPI 应用（app.main:app）。"""

import uvicorn


def main() -> None:
    """以开发模式启动 HTTP 服务，默认监听 0.0.0.0:8000。"""
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()
