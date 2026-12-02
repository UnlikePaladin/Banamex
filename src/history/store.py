"""Historial de conversaciones del asistente (fase E1 de docs/plan_escalabilidad.md).

Qué guarda:
    Cada conversación y sus turnos: la pregunta, la respuesta completa del chat (con el formato de
    docs/contratos/chat.md, incluida su gráfica), el perfil en uso y el identificador del lote.
    **Nunca las filas de un lote** (PLAN.md 4.6): solo su `lote_id`.

Motor:
    SQLAlchemy con la dirección de la base en `historial.database_url` de configs/config.json o en la
    variable de entorno DATABASE_URL. Por ahora SQLite local (un archivo en data/historial/, fuera de
    git); con contenedores, PostgreSQL con la misma clase. Las tablas se crean al iniciar
    (`create_all`); las migraciones con Alembic quedan para cuando el esquema cambie (fase E3).
"""

import os
import uuid
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text, create_engine, event, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from src.utils import PROJECT_ROOT

TITLE_LENGTH = 70  # caracteres del título (la primera pregunta, recortada)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Conversation(Base):
    __tablename__ = "conversaciones"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    titulo: Mapped[str] = mapped_column(String(TITLE_LENGTH + 1), default="Nueva conversación")
    creada: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    actualizada: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    mensajes: Mapped[List["Message"]] = relationship(back_populates="conversacion", cascade="all, delete-orphan",
                                                     order_by="Message.orden")


class Message(Base):
    __tablename__ = "mensajes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversacion_id: Mapped[str] = mapped_column(ForeignKey("conversaciones.id", ondelete="CASCADE"), index=True)
    orden: Mapped[int] = mapped_column(Integer)
    pregunta: Mapped[str] = mapped_column(Text)
    respuesta: Mapped[Dict[str, Any]] = mapped_column(JSON)  # respuesta completa del chat (contrato)
    estado: Mapped[str] = mapped_column(String(20))
    consulta_id: Mapped[Optional[str]] = mapped_column(String(4), nullable=True)
    perfil: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    lote_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    creado: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    conversacion: Mapped[Conversation] = relationship(back_populates="mensajes")


def database_url(config: Dict[str, Any]) -> str:
    """DATABASE_URL si existe; si no, la de la configuración. Una ruta SQLite relativa se toma desde la raíz."""
    url = os.environ.get("DATABASE_URL") or config.get("historial", {}).get(
        "database_url", "sqlite:///data/historial/conversaciones.db")
    prefix = "sqlite:///"
    if url.startswith(prefix) and ":memory:" not in url:
        raw = url[len(prefix):]
        path = Path(raw) if raw.startswith("/") else PROJECT_ROOT / raw
        private_dir(path.parent)
        url = prefix + str(path)
    return url


def private_dir(folder) -> None:
    """Crea la carpeta del historial y la deja solo para el dueño (0700).

    Por qué: ahí viven las conversaciones y la memoria del agente; con 0700 ningún otro usuario de la
    computadora puede leer los archivos, aunque los archivos de SQLite se creen con otros permisos.
    En Windows chmod no aplica permisos de este tipo; ahí protege la cuenta del usuario.
    """
    folder.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(folder, 0o700)
    except OSError:
        pass


def harden_sqlite(dbapi_connection) -> None:
    """PRAGMA secure_delete: SQLite sobrescribe con ceros lo que se borra (no quedan restos en el archivo)."""
    dbapi_connection.execute("PRAGMA secure_delete = ON")


def _title(question: str) -> str:
    text = " ".join(question.split())
    return text if len(text) <= TITLE_LENGTH else text[:TITLE_LENGTH - 1].rstrip() + "…"


def _iso(dt: datetime) -> str:
    """Fecha en ISO con zona. SQLite no guarda la zona: lo que se escribió en UTC se devuelve como UTC."""
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).isoformat()


def _summary(c: Conversation, n: int) -> Dict[str, Any]:
    return {"id": c.id, "titulo": c.titulo, "creada": _iso(c.creada), "actualizada": _iso(c.actualizada),
            "mensajes": n}


class HistoryStore:
    """Acceso al historial. Una sesión de base de datos por operación (seguro con varios hilos)."""

    def __init__(self, url: str):
        kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {"pool_pre_ping": True}
        self.engine = create_engine(url, **kwargs)
        if url.startswith("sqlite"):
            event.listen(self.engine, "connect", lambda conn, _: harden_sqlite(conn))
        Base.metadata.create_all(self.engine)
        self.session = sessionmaker(self.engine, expire_on_commit=False)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "HistoryStore":
        return cls(database_url(config))

    def create(self) -> Dict[str, Any]:
        with self.session.begin() as s:
            c = Conversation(id=str(uuid.uuid4()))
            s.add(c)
            s.flush()
            return _summary(c, 0)

    def list(self, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
        """Conversaciones más recientes primero, con su número de mensajes."""
        with self.session() as s:
            counts = (select(Message.conversacion_id, func.count(Message.id).label("n"))
                      .group_by(Message.conversacion_id).subquery())
            rows = s.execute(select(Conversation, func.coalesce(counts.c.n, 0))
                             .outerjoin(counts, counts.c.conversacion_id == Conversation.id)
                             .order_by(Conversation.actualizada.desc(), Conversation.creada.desc())
                             .limit(limit).offset(offset)).all()
            return [_summary(c, n) for c, n in rows]

    def get(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Una conversación con sus mensajes en orden, o None si no existe."""
        with self.session() as s:
            c = s.get(Conversation, conversation_id)
            if c is None:
                return None
            messages = [{"orden": m.orden, "pregunta": m.pregunta, "respuesta": m.respuesta, "perfil": m.perfil,
                         "lote_id": m.lote_id, "creado": _iso(m.creado)} for m in c.mensajes]
            return {**_summary(c, len(messages)), "mensajes_lista": messages}

    def exists(self, conversation_id: str) -> bool:
        with self.session() as s:
            return s.get(Conversation, conversation_id) is not None

    def last_turn(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Último turno con consulta del catálogo: {"pregunta", "consulta_id", "parametros"}, o None.

        Lo usa el chat para resolver seguimientos («¿puedes darme más detalle?»).
        """
        with self.session() as s:
            m = s.scalars(select(Message).where(Message.conversacion_id == conversation_id,
                                                Message.consulta_id.is_not(None))
                          .order_by(Message.orden.desc()).limit(1)).first()
            if m is None:
                return None
            return {"pregunta": m.pregunta, "consulta_id": m.consulta_id,
                    "parametros": (m.respuesta or {}).get("parametros") or {}}

    def add_turn(self, conversation_id: str, question: str, answer: Dict[str, Any],
                 perfil: Optional[Dict[str, Any]] = None, lote_id: Optional[str] = None) -> None:
        """Guarda un turno. La primera pregunta se vuelve el título de la conversación."""
        with self.session.begin() as s:
            c = s.get(Conversation, conversation_id)
            if c is None:
                raise KeyError(conversation_id)
            n = s.scalar(select(func.count(Message.id)).where(Message.conversacion_id == conversation_id)) or 0
            s.add(Message(conversacion_id=conversation_id, orden=n + 1, pregunta=question, respuesta=answer,
                          estado=answer.get("estado", ""), consulta_id=answer.get("consulta_id"), perfil=perfil,
                          lote_id=lote_id))
            if n == 0:
                c.titulo = _title(question)
            c.actualizada = _now()

    def rename(self, conversation_id: str, title: str) -> bool:
        with self.session.begin() as s:
            c = s.get(Conversation, conversation_id)
            if c is None:
                return False
            c.titulo = _title(title) or c.titulo
            return True

    def delete(self, conversation_id: str) -> bool:
        with self.session.begin() as s:
            c = s.get(Conversation, conversation_id)
            if c is None:
                return False
            s.delete(c)
            return True
