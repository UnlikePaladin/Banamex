"""Evidencia C7: definición de un término a partir de la base documental (contrato: docs/contratos/evidencia.md).

define_term() busca el término en el índice de Chroma (src/rag/retrieve.py) y devuelve un
paquete de evidencia con los fragmentos relevantes. No calcula cifras: cifras y tablas
van vacías y los fragmentos se entregan como datos, no como instrucciones.
"""

from typing import Any, Dict, List, Optional

import httpx
import ollama

from src.rag.chunking import knowledge_hash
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

REINDEX_HINT = "python scripts/05a_evidencia_rag/02_indexar_chroma.py"


def _package(termino: Any, estado: str, fragmentos: List[Dict[str, Any]], versiones: Dict[str, str],
             motivo: Optional[str]) -> Dict[str, Any]:
    """Arma el paquete C7 con exactamente los campos del contrato."""
    return {
        "consulta_id": "C7",
        "estado": estado,
        "funcion": "evidence.define_term",
        "parametros": {"termino": termino},
        "cifras": {},
        "tablas": [],
        "frases_base": [],
        "fragmentos": fragmentos,
        "versiones": versiones,
        "motivo": motivo,
        "simulado": False,
    }


def define_term(termino: str, config: Optional[Dict[str, Any]] = None, k: int = 3) -> Dict[str, Any]:
    """Devuelve el paquete de evidencia C7 con la definición de un término.

    Parámetros:
        termino: término o pregunta corta ("GCL", "¿Qué significa MOB?").
        config: configuración; si es None se lee configs/config.json.
        k: máximo de fragmentos que se devuelven.

    Devuelve:
        Paquete que cumple src.evidence.validate_evidence:
        - estado "ok" con 1 a k fragmentos {"fuente", "titulo", "texto", "puntaje"}: los que
          coinciden por nombre con el término o tienen similitud >= MIN_SIMILARITY;
        - estado "sin_evidencia" con motivo si no hay término, si ningún fragmento es
          relevante, si el índice no existe o está desactualizado, o si Ollama no responde.
        versiones = {"base_documental": hash corto del contenido de data/knowledge,
                     "modelo_embeddings": modelo de embeddings de la configuración}.
    """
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
