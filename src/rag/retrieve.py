"""Búsqueda en la base documental: híbrida (por nombre del término + vectorial) y determinista.

Cómo se ordena un fragmento frente a una pregunta:
    1. Coincidencia por nombre (léxica). Pregunta y nombres de búsqueda (term_aliases) se
       comparan en su forma lexical_key (minúsculas, sin acentos, sin plural simple). A la
       pregunta se le quitan las frases de pregunta ("qué significa", "qué es"…) y los
       artículos. Si lo que queda es exactamente un nombre del fragmento, la coincidencia es
       exacta (nivel 2). Si el nombre aparece completo dentro de la pregunta, o si es un
       nombre de 2 o más palabras de contenido y todas están en la pregunta, es parcial
       (nivel 1). Si no, no hay coincidencia (nivel 0). Cuando las palabras de un nombre
       están contenidas en las de otro nombre que también coincidió ("daria" dentro de
       "daria 2.0"), solo cuenta el más largo.
    2. Similitud vectorial: similitud coseno entre la pregunta y el fragmento, con los
       embeddings locales de Ollama (src/rag/index.py), recortada a [0, 1].

    Orden final: nivel léxico (mayor primero), largo en palabras del nombre que coincidió
    (más específico primero), puntaje y, para empates, el id del fragmento.

Puntaje (0 a 1, redondeado a 2 decimales):
    puntaje = similitud                si no hay coincidencia por nombre
    puntaje = max(similitud, 0.90)     si el nombre aparece dentro de la pregunta
    puntaje = 1.00                     si la pregunta es exactamente el nombre
"""

from typing import Any, Dict, List, Optional

from src.rag.chunking import lexical_key, normalize_text
from src.rag.index import ALIAS_SEPARATOR, open_collection
from src.utils import load_config

# Puntaje mínimo de una coincidencia parcial por nombre (ver docstring del módulo).
LEXICAL_PARTIAL_SCORE = 0.90

# Frases de pregunta que se quitan antes de comparar con los nombres (ya normalizadas).
QUESTION_PHRASES = [
    "a que se refiere", "que quiere decir", "que significa", "que significan", "que es", "que son",
    "como se calcula", "como se define", "definicion de", "significado de", "define", "explica",
    "explicame", "dime", "por que",
]
# Palabras sin contenido para la comparación por nombre (en forma lexical_key: "cuales" -> "cuale").
STOPWORDS = {
    "el", "la", "los", "las", "un", "uno", "una", "unos", "unas", "de", "del", "lo", "al", "en", "y", "o",
    "que", "cual", "cuale", "como", "es", "son", "se", "hay", "tiene", "tienen", "termino", "significa",
}


def query_core(query: str) -> str:
    """Pregunta en forma lexical_key, sin frases de pregunta ni artículos.

    Ejemplo: "¿Qué significa GCL?" -> "gcl"; "¿Qué son las vintages?" -> "vintage".
    """
    text = f" {normalize_text(query)} "
    for phrase in QUESTION_PHRASES:
        text = text.replace(f" {phrase} ", " ")
    return " ".join(w for w in lexical_key(text).split() if w not in STOPWORDS)


def _contains(haystack: str, needle: str) -> bool:
    """True si `needle` aparece en `haystack` como palabras completas y seguidas."""
    return f" {needle} " in f" {haystack} "


def lexical_matches(query: str, aliases_by_id: Dict[str, List[str]]) -> Dict[str, Dict[str, Any]]:
    """Fragmentos cuyo nombre de búsqueda aparece en la pregunta (reglas en el docstring del módulo).

    Parámetros:
        query: pregunta tal como la escribió el usuario.
        aliases_by_id: id del fragmento -> nombres de búsqueda (term_aliases).

    Devuelve:
        id -> {"nivel": 1 o 2, "alias": nombre que coincidió, "palabras": sus palabras de contenido}.
        Los fragmentos sin coincidencia no aparecen.
    """
    full, core = lexical_key(query), query_core(query)
    query_words = set(full.split())
    hits = []  # (id, nombre, nivel, palabras de contenido)
    for frag_id, aliases in aliases_by_id.items():
        for alias in aliases:
            key = lexical_key(alias)
            content = frozenset(w for w in key.split() if w not in STOPWORDS)
            if not content:
                continue
            if key in (core, full) or " ".join(sorted(content)) == " ".join(sorted(core.split())):
                hits.append((frag_id, key, 2, content))
            elif _contains(full, key) or (len(content) >= 2 and content <= query_words):
                hits.append((frag_id, key, 1, content))
    # Se descartan los nombres cuyas palabras están contenidas en otro nombre que también coincidió.
    hits = [h for h in hits if not any(h[3] < o[3] for o in hits)]
    best: Dict[str, Dict[str, Any]] = {}
    for frag_id, key, level, content in hits:
        info = {"nivel": level, "alias": key, "palabras": len(content)}
        current = best.get(frag_id)
        if current is None or (level, info["palabras"]) > (current["nivel"], current["palabras"]):
            best[frag_id] = info
    return best


def rank_fragments(query: str, config: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Ordena todos los fragmentos del índice frente a la pregunta (ver docstring del módulo).

    Devuelve:
        Lista de {"id", "fuente", "titulo", "texto", "puntaje", "similitud", "nivel_lexico"},
        del más relevante al menos relevante. Lanza LookupError si no existe el índice.
    """
    config = config if config is not None else load_config()
    collection = open_collection(config)
    total = collection.count()
    if total == 0 or not query.strip():
        return []
    stored = collection.get(include=["metadatas"])
    aliases_by_id = {
        frag_id: [a for a in meta.get("alias", "").split(ALIAS_SEPARATOR) if a]
        for frag_id, meta in zip(stored["ids"], stored["metadatas"])
    }
    lexical = lexical_matches(query, aliases_by_id)

    # La base es pequeña: se pide la similitud de todos los fragmentos para que el orden
    # híbrido no dependa de un corte previo de la búsqueda vectorial.
    result = collection.query(query_texts=[query], n_results=total, include=["documents", "metadatas", "distances"])
    rows = []
    for frag_id, text, meta, dist in zip(
        result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        # Distancia coseno de Chroma: d = 1 − cos(pregunta, fragmento) -> similitud = 1 − d.
        similarity = min(1.0, max(0.0, 1.0 - float(dist)))
        hit = lexical.get(frag_id)
        level = hit["nivel"] if hit else 0
        if level == 2:
            score = 1.0
        elif level == 1:
            score = max(similarity, LEXICAL_PARTIAL_SCORE)
        else:
            score = similarity
        rows.append({
            "id": frag_id,
            "fuente": meta["fuente"],
            "titulo": meta["titulo"],
            "texto": text,
            "puntaje": round(score, 2),
            "similitud": round(similarity, 4),
            "nivel_lexico": level,
            "_palabras": hit["palabras"] if hit else 0,
        })
    rows.sort(key=lambda r: (-r["nivel_lexico"], -r["_palabras"], -r["puntaje"], -r["similitud"], r["id"]))
    for row in rows:
        del row["_palabras"]
    return rows


def retrieve(query: str, k: int = 3, config: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Devuelve los k fragmentos más relevantes para la pregunta.

    Parámetros:
        query: pregunta en lenguaje natural o término ("¿Qué significa GCL?", "GCL").
        k: número de fragmentos.
        config: configuración; si es None se lee configs/config.json.

    Devuelve:
        Lista de {"fuente", "titulo", "texto", "puntaje"}, con puntaje entre 0 y 1
        redondeado a 2 decimales. Lanza LookupError si el índice no existe y errores de
        conexión si Ollama no responde.
    """
    return [
        {key: row[key] for key in ("fuente", "titulo", "texto", "puntaje")}
        for row in rank_fragments(query, config)[: max(0, k)]
    ]
