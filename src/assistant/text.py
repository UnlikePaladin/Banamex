"""Normalización de texto y búsqueda de valores de catálogo dentro de una pregunta.

Qué hace:
    Quita acentos y mayúsculas para comparar textos, y encuentra en una pregunta las
    menciones de valores del catálogo (productos, canales, estrategias, …) con sus alias
    en español ("sucursal" -> Branch, "mayores de 30" -> "03| Mature >30").

Por qué:
    El clasificador (modelo de lenguaje) elige la consulta, pero los parámetros se
    validan y se completan de forma determinista contra src/data/profiles.py, para que un
    error del modelo no llegue nunca a la función de evidencia.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.data import profiles


def normalize_text(text: str) -> str:
    """Minúsculas, sin acentos y con espacios simples: 'Clásica  Oro' -> 'clasica oro'."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text.lower()).strip()


# Alias adicionales por dimensión: alias en español (ya normalizado) -> valor del catálogo.
# Los valores del catálogo, normalizados, también son alias de sí mismos.
EXTRA_ALIASES: Dict[str, Dict[str, str]] = {
    "estrategia": {
        "recalibration 1.0": "14.Recalibration 1.0", "recalibracion 1.0": "14.Recalibration 1.0",
        "recalibration 2.0": "15.Recalibration 2.0", "recalibracion 2.0": "15.Recalibration 2.0",
        "reca champ": "r.Reca champ", "champion": "r.Reca champ",
    },
    "producto": {"homedepot": "Home Depot"},
    "canal": {
        "sucursal": "Branch", "sucursales": "Branch", "telemarketing": "TMK",
        "cara a cara": "F2F", "aeropuertos": "Aeropuerto", "otros": "Others", "homedepot": "Home Depot",
    },
    "rango_edad": {
        "menores de 25": "01| Young < 25", "menos de 25": "01| Young < 25", "young < 25": "01| Young < 25",
        "entre 25 y 30": "02| Young 25-30", "de 25 a 30": "02| Young 25-30", "25 a 30": "02| Young 25-30",
        "young 25-30": "02| Young 25-30",
        "mayores de 30": "03| Mature >30", "mas de 30": "03| Mature >30", "mature >30": "03| Mature >30",
    },
}

DIMENSIONES = ["estrategia", "segmento_estrategia", "producto", "canal", "rango_edad", "rango_score"]


@dataclass
class Mention:
    """Un tramo de la pregunta que nombra uno o más valores de catálogo.

    values: dimensión -> valor del catálogo (un mismo texto, como "Costco", puede ser
    producto, canal y segmento a la vez).
    """

    start: int
    end: int
    text: str
    values: Dict[str, str] = field(default_factory=dict)


def _alias_table() -> List[Tuple[str, str, str]]:
    """Lista (alias normalizado, dimensión, valor) ordenada del alias más largo al más corto."""
    rows = []
    for dim in DIMENSIONES:
        for value in profiles.values_for(dim):
            rows.append((normalize_text(value), dim, value))
        for alias, value in EXTRA_ALIASES.get(dim, {}).items():
            rows.append((normalize_text(alias), dim, value))
    return sorted(set(rows), key=lambda r: (-len(r[0]), r[0], r[1]))


_ALIASES = _alias_table()


def find_mentions(question: str) -> List[Mention]:
    """Encuentra los valores de catálogo nombrados en la pregunta, en orden de aparición.

    Cómo: recorre los alias del más largo al más corto; cada alias se busca con límites de
    palabra en el texto normalizado y no puede pisar un tramo ya tomado por un alias más
    largo (así "Costco - LE" no se cuenta también como "Costco"). Un mismo tramo acumula
    todas las dimensiones donde ese texto es válido.
    """
    text = normalize_text(question)
    taken: List[Tuple[int, int]] = []
    by_span: Dict[Tuple[int, int], Mention] = {}
    for alias, dim, value in _ALIASES:
        pattern = r"(?<![\w.])" + re.escape(alias) + r"(?![\w])"
        for match in re.finditer(pattern, text):
            span = (match.start(), match.end())
            if span not in by_span and any(s < span[1] and span[0] < e for s, e in taken):
                continue
            if span not in by_span:
                taken.append(span)
                by_span[span] = Mention(span[0], span[1], text[span[0]:span[1]])
            by_span[span].values.setdefault(dim, value)
    return sorted(by_span.values(), key=lambda m: m.start)


def match_value(text: Optional[str], dim: str) -> Optional[str]:
    """Convierte un texto libre al valor del catálogo de una dimensión, o None si no hay uno claro."""
    if not text:
        return None
    norm = normalize_text(str(text))
    for alias, d, value in _ALIASES:
        if d == dim and norm == alias:
            return value
    candidates = {m.values[dim] for m in find_mentions(str(text)) if dim in m.values}
    return candidates.pop() if len(candidates) == 1 else None


MESES = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
    "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
}


def find_vintage(question: str) -> Optional[int]:
    """Busca una vintage AAAAMM en la pregunta ('202506' o 'junio de 2025'); None si no hay."""
    text = normalize_text(question)
    match = re.search(r"(?<!\d)(20\d{2})(0[1-9]|1[0-2])(?!\d)", text)
    if match:
        return int(match.group(1) + match.group(2))
    match = re.search(r"\b(" + "|".join(MESES) + r")\s+(?:de\s+|del\s+)?(20\d{2})\b", text)
    if match:
        return int(match.group(2)) * 100 + MESES[match.group(1)]
    return None
