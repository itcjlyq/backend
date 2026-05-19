"""SQLAlchemy 2.0 声明式基类，所有 ORM 模型继承 Base。"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """ORM 元数据基类；Alembic 通过此 Base 发现表结构。"""

    pass
