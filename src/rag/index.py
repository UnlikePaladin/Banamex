"""Índice vectorial local (Chroma) de la base documental, con embeddings de Ollama.

Decisión del proyecto: los embeddings se calculan en la máquina con Ollama y el modelo
nomic-embed-text (configs/config.json, clave "ollama"). Nunca se usa la función de
embeddings por defecto de Chroma, porque descarga un modelo de internet la primera vez.
La telemetría de Chroma se desactiva. Así, indexar y buscar no sale de localhost.

nomic-embed-text distingue documentos y preguntas con un prefijo: "search_document: "
para lo que se indexa y "search_query: " para lo que se busca.
"""

import os
import threading
from typing import Any, Dict, List, Optional

import chromadb
import ollama
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings
from chromadb.utils.embedding_functions import register_embedding_function

from src.rag.chunking import knowledge_hash, load_fragments, term_aliases, validate_fragments
from src.utils import get_path

DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

# Separador de los nombres de búsqueda dentro de los metadatos de Chroma (solo admite
# textos, números y booleanos, no listas).
ALIAS_SEPARATOR = " | "


def resolve_host(config: Dict[str, Any]) -> str:
    """Dirección del servidor de Ollama: la variable de entorno OLLAMA_HOST, si existe, o config["ollama"]["host"]."""
    return os.environ.get("OLLAMA_HOST") or config["ollama"]["host"]


def embedding_model(config: Dict[str, Any]) -> str:
    """Nombre del modelo de embeddings (config["ollama"]["embedding_model"])."""
    return config["ollama"]["embedding_model"]


def collection_name(config: Dict[str, Any]) -> str:
    """Nombre de la colección de Chroma (config["ollama"]["chroma_collection"])."""
    return config["ollama"]["chroma_collection"]


@register_embedding_function
class OllamaPrefixedEmbedding(EmbeddingFunction[Documents]):
    """Función de embeddings de Chroma que llama a Ollama local con los prefijos de nomic-embed-text.

    __call__ se usa al indexar (prefijo "search_document: ") y embed_query al buscar
    (prefijo "search_query: "); Chroma elige cuál según la operación.
    """

    def __init__(self, host: str, model: str, timeout: float = 60) -> None:
        self.host = host
        self.model = model
        self.timeout = timeout
        self._client = ollama.Client(host=host, timeout=timeout)

    def _embed(self, texts: List[str], prefix: str) -> Embeddings:
        response = self._client.embed(model=self.model, input=[prefix + t for t in texts])
        return [list(map(float, v)) for v in response["embeddings"]]

    def __call__(self, input: Documents) -> Embeddings:
        return self._embed(list(input), DOCUMENT_PREFIX)

    def embed_query(self, input: Documents) -> Embeddings:
        return self._embed(list(input), QUERY_PREFIX)

    @staticmethod
    def name() -> str:
        return "ollama_prefijos_local"

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> List[str]:
        return ["cosine"]

    def get_config(self) -> Dict[str, Any]:
        # El host no se guarda en el índice: se resuelve al abrirlo (OLLAMA_HOST o config).
        return {"model": self.model, "timeout": self.timeout}

    @staticmethod
    def build_from_config(config: Dict[str, Any]) -> "OllamaPrefixedEmbedding":
        host = os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        return OllamaPrefixedEmbedding(host=host, model=config["model"], timeout=config.get("timeout", 60))


def make_embedding_function(config: Dict[str, Any]) -> OllamaPrefixedEmbedding:
    """Crea la función de embeddings con el host, el modelo y el tiempo de espera de la configuración."""
    return OllamaPrefixedEmbedding(
        host=resolve_host(config),
        model=embedding_model(config),
        timeout=config["ollama"].get("timeout_seconds", 60),
    )


_CLIENT_LOCK = threading.Lock()


def get_client(config: Dict[str, Any]) -> "chromadb.ClientAPI":
    """Cliente persistente de Chroma en get_path(config, "chroma_dir"), sin telemetría.

    Con candado: el agente puede pedir dos definiciones a la vez (LangGraph corre en hilos las llamadas
    paralelas a herramientas) y Chroma falla si dos hilos abren el mismo índice al mismo tiempo
    («Could not connect to tenant default_tenant»). Chroma reutiliza el cliente ya abierto por ruta.
    """
    path = get_path(config, "chroma_dir")
    path.mkdir(parents=True, exist_ok=True)
    with _CLIENT_LOCK:
        return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def check_ollama(config: Dict[str, Any], timeout: float = 5) -> Dict[str, Any]:
    """Comprueba que el servidor de Ollama responda y que el modelo de embeddings esté descargado.

    Devuelve:
        {"ok": bool, "host": str, "modelo": str, "problema": texto o None, "pasos": [textos]}
        donde "pasos" son las instrucciones exactas para resolver el problema.
    """
    host, model = resolve_host(config), embedding_model(config)
    result = {"ok": False, "host": host, "modelo": model, "problema": None, "pasos": []}
    try:
        listed = ollama.Client(host=host, timeout=timeout).list()
    except Exception as exc:  # noqa: BLE001 - cualquier falla de conexión significa "no responde"
        result["problema"] = f"El servidor de Ollama no responde en {host} ({type(exc).__name__}: {exc})."
        result["pasos"] = [
            "Instala Ollama si no está instalado: https://ollama.com/download (programa aparte del paquete de Python).",
            "Inicia el servidor en otra terminal: ollama serve   (o abre la aplicación de Ollama).",
            f"Comprueba que responde: curl {host}/api/tags",
            "Si usas otro host o puerto, define la variable de entorno OLLAMA_HOST o cambia ollama.host en configs/config.json.",
        ]
        return result
    names = [m.model for m in listed.models]
    wanted = model if ":" in model else f"{model}:latest"
    if wanted not in names and model not in names:
        result["problema"] = f"El modelo de embeddings '{model}' no está descargado en Ollama ({host})."
        result["pasos"] = [
            f"Descárgalo una sola vez: ollama pull {model}",
            "Comprueba que aparece en la lista: ollama list",
        ]
        return result
    result["ok"] = True
    return result


def build_index(config: Dict[str, Any], knowledge_dir: Optional[Any] = None) -> Dict[str, Any]:
    """Reconstruye desde cero la colección de Chroma con los fragmentos de la base documental.

    Pasos: lee y valida los fragmentos (si hay errores lanza ValueError); borra la
    colección si ya existe (solo la colección, no la carpeta); la crea con la función de
    embeddings de Ollama y distancia coseno; y agrega cada fragmento. Lo que se convierte
    en vector es "título. texto", para que el título también cuente en la búsqueda; lo
    que se guarda como documento es solo el texto.

    Parámetros:
        config: configuración cargada con load_config().
        knowledge_dir: carpeta de documentos; por defecto get_path(config, "knowledge_dir").

    Devuelve:
        {"coleccion", "ruta", "fragmentos", "documentos", "base_documental", "modelo_embeddings"}.
    """
    knowledge_dir = knowledge_dir if knowledge_dir is not None else get_path(config, "knowledge_dir")
    fragments = load_fragments(knowledge_dir)
    errors = validate_fragments(fragments)
    if not fragments:
        errors.append(f"No hay fragmentos en {knowledge_dir}.")
    if errors:
        raise ValueError("La base documental tiene errores:\n  - " + "\n  - ".join(errors))

    client = get_client(config)
    name = collection_name(config)
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)

    ef = make_embedding_function(config)
    base_hash = knowledge_hash(knowledge_dir)
    collection = client.create_collection(
        name=name,
        embedding_function=ef,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"base_documental": base_hash, "modelo_embeddings": embedding_model(config)},
    )
    collection.add(
        ids=[f["id"] for f in fragments],
        documents=[f["texto"] for f in fragments],
        embeddings=ef([f"{f['titulo']}. {f['texto']}" for f in fragments]),
        metadatas=[
            {"fuente": f["fuente"], "titulo": f["titulo"], "alias": ALIAS_SEPARATOR.join(term_aliases(f))}
            for f in fragments
        ],
    )
    return {
        "coleccion": name,
        "ruta": str(get_path(config, "chroma_dir")),
        "fragmentos": collection.count(),
        "documentos": len({f["fuente"] for f in fragments}),
        "base_documental": base_hash,
        "modelo_embeddings": embedding_model(config),
    }


def open_collection(config: Dict[str, Any]) -> "chromadb.Collection":
    """Abre la colección ya indexada. Lanza LookupError si todavía no existe."""
    client = get_client(config)
    name = collection_name(config)
    if name not in [c.name for c in client.list_collections()]:
        raise LookupError(
            f"No existe el índice '{name}' en {get_path(config, 'chroma_dir')}; "
            "créalo con: python scripts/05b_asistente/09_indexar_chroma.py"
        )
    return client.get_collection(name=name, embedding_function=make_embedding_function(config))
