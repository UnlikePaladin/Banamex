"""Evidencia C7: definición de un término a partir de la base documental (contrato: docs/contratos/evidencia.md).

define_term() busca el término en el índice de Chroma (src/rag/retrieve.py) y devuelve un
paquete de evidencia con los fragmentos relevantes. Con listar=True devuelve, en cambio, la
lista de términos de la base documental (list_terms(), leída de los archivos, sin Chroma). No calcula cifras: cifras y tablas
van vacías y los fragmentos se entregan como datos, no como instrucciones.
"""

from typing import Any, Dict, List, Optional

import re

import httpx
import ollama

from src.rag.chunking import knowledge_hash, load_documents, split_fragments
from src.rag.index import embedding_model, open_collection, resolve_host
from src.rag.retrieve import rank_fragments
from src.utils import get_path, load_config

# Similitud vectorial mínima para que un fragmento sin coincidencia por nombre cuente como
# relevante. Qué representa: similitud coseno (0 a 1) con nomic-embed-text. Por qué 0.68:
# al calibrar con la base actual, preguntas ajenas al tema (recetas, deportes, clima,
# inflación) quedaron como máximo en 0.64 con cualquier fragmento; 0.68 deja un margen sobre
# ese ruido. Con este modelo la similitud de fondo es alta (cerca de 0.6 aun sin relación),
# por eso la coincidencia por nombre pesa más que el vector. Revisar si cambia el modelo.
MIN_SIMILARITY = 0.68

REINDEX_HINT = "python scripts/05b_asistente/09_indexar_chroma.py"


def _package(termino: Any, estado: str, fragmentos: List[Dict[str, Any]], versiones: Dict[str, str],
             motivo: Optional[str], listar: bool = False) -> Dict[str, Any]:
    """Arma el paquete C7 con exactamente los campos del contrato."""
    return {
        "consulta_id": "C7",
        "estado": estado,
        "funcion": "evidence.define_term",
        "parametros": {"termino": termino, "listar": True} if listar else {"termino": termino},
        "cifras": {},
        "tablas": [],
        "frases_base": [],
        "fragmentos": fragmentos,
        "versiones": versiones,
        "motivo": motivo,
        "simulado": False,
    }


def _first_sentence(text: str) -> str:
    """Primera oración de un párrafo (hasta el primer punto seguido de espacio o el final)."""
    paragraph = text.split("\n\n", 1)[0].strip()
    match = re.search(r"^(.+?[.!?])(\s|$)", paragraph)
    return match.group(1) if match else paragraph


def list_terms(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Paquete C7 con la lista de términos de la base documental (un fragmento por documento).

    Cada fragmento trae el título del documento y la primera oración de su primera sección,
    leídos de data/knowledge; no usa Chroma ni Ollama, así que responde aunque el índice no exista.
    """
    config = config if config is not None else load_config()
    knowledge_dir = get_path(config, "knowledge_dir")
    versiones = {"base_documental": knowledge_hash(knowledge_dir), "modelo_embeddings": embedding_model(config)}
    fragmentos = []
    for doc in load_documents(knowledge_dir):
        sections = [f for f in split_fragments(doc["markdown"], doc["fuente"]) if f["texto"]]
        title = next((line[2:].strip() for line in doc["markdown"].splitlines() if line.startswith("# ")), None)
        if sections:
            fragmentos.append({"fuente": doc["fuente"], "titulo": title or sections[0]["titulo"],
                               "texto": _first_sentence(sections[0]["texto"])})
    if not fragmentos:
        return _package(None, "sin_evidencia", [], versiones, "La base documental está vacía.", listar=True)
    return _package(None, "ok", fragmentos, versiones, None, listar=True)


def define_term(termino: str, config: Optional[Dict[str, Any]] = None, k: int = 3,
                listar: bool = False) -> Dict[str, Any]:
    """Devuelve el paquete de evidencia C7 con la definición de un término.

    Parámetros:
        termino: término o pregunta corta ("GCL", "¿Qué significa MOB?").
        config: configuración; si es None se lee configs/config.json.
        k: máximo de fragmentos que se devuelven.
        listar: True para pedir la lista de términos del glosario en vez de un término (list_terms).

    Devuelve:
        Paquete que cumple src.evidence.validate_evidence:
        - estado "ok" con 1 a k fragmentos {"fuente", "titulo", "texto", "puntaje"}: los que
          coinciden por nombre con el término o tienen similitud >= MIN_SIMILARITY;
        - estado "sin_evidencia" con motivo si no hay término, si ningún fragmento es
          relevante, si el índice no existe o está desactualizado, o si Ollama no responde.
        versiones = {"base_documental": hash corto del contenido de data/knowledge,
                     "modelo_embeddings": modelo de embeddings de la configuración}.
    """
    if listar:
        return list_terms(config)
    config = config if config is not None else load_config()
    base_hash = knowledge_hash(get_path(config, "knowledge_dir"))
    versiones = {"base_documental": base_hash, "modelo_embeddings": embedding_model(config)}

    if not isinstance(termino, str) or not termino.strip():
        return _package(termino, "sin_evidencia", [], versiones, "No se indicó un término para definir.")

    try:
        indexed_hash = (open_collection(config).metadata or {}).get("base_documental")
        if indexed_hash != base_hash:
            return _package(termino, "sin_evidencia", [], versiones,
                            "El índice de la base documental no corresponde a los documentos actuales; "
                            f"reconstrúyelo con: {REINDEX_HINT}")
        ranked = rank_fragments(termino, config)
    except LookupError as exc:
        return _package(termino, "sin_evidencia", [], versiones, f"La base documental no está indexada. {exc}")
    except (ConnectionError, httpx.HTTPError, ollama.ResponseError) as exc:
        return _package(termino, "sin_evidencia", [], versiones,
                        f"No se pudo consultar la base documental: Ollama no responde en {resolve_host(config)} "
                        f"o no tiene el modelo {embedding_model(config)} ({type(exc).__name__}).")

    relevant = [r for r in ranked if r["nivel_lexico"] > 0 or r["similitud"] >= MIN_SIMILARITY][: max(0, k)]
    if not relevant:
        return _package(termino, "sin_evidencia", [], versiones,
                        f"La base documental no tiene una definición para '{termino.strip()}'.")
    fragmentos = [{key: r[key] for key in ("fuente", "titulo", "texto", "puntaje")} for r in relevant]
    return _package(termino, "ok", fragmentos, versiones, None)
