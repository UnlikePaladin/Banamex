"""Barrera numérica: toda cifra del texto redactado debe estar en el paquete de evidencia.

Qué hace:
    1. Quita del texto los nombres que contienen números y no son cifras (nombres de
       catálogo como "DARIA 1.6" o "141-150", valores de texto del paquete, "Over30", "S3").
    2. Extrae cada número que queda (enteros, decimales, separador de miles, coma decimal,
       con o sin signo y con o sin %).
    3. Compara cada número con los valores permitidos del paquete (cifras y tablas, con las
       conversiones del contrato) y devuelve los que no tienen respaldo.
    4. Revisa que el texto no use lenguaje causal.

Conversiones permitidas (docs/contratos/evidencia.md, "Convenciones de las cifras"):
    - El valor tal cual y su valor absoluto (una diferencia de −0.015 puede decirse "1.5 puntos menos").
    - Para fracciones (float con |v| ≤ 1): v × 100, exacto o redondeado a 1 decimal
      (0.087 -> 8.7 %; 0.95 -> 95 %).
    - Separador de miles y coma decimal se normalizan antes de comparar.
    - En C7, además, los números que aparecen en los fragmentos recuperados (son la evidencia
      de esa consulta, que no trae cifras).
"""

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Set

from src.assistant.text import EXTRA_ALIASES
from src.data import profiles

# Número: con separador de miles (41,250,000 o 41,250,000.5) o simple (8.7, 8,7, 15, -0.4).
# Los lookbehind evitan tomar dígitos pegados a letras o a otro número ("S3", "llama3").
NUMBER_RE = re.compile(
    r"(?<![\w.,])[-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,]\d)"
    r"|(?<![\w.,])[-−]?\d+(?:[.,]\d+)?(?![\w])"
)

# Textos con números que no son cifras.
NON_FIGURE_PATTERNS = [r"over\s*-?\s*30", r"\b[SC][1-7]\b", r"llama\s*3\.1(?::8b)?", r"\bP(50|80|95)\b"]

# Lenguaje causal que el texto no puede usar (sobre texto en minúsculas).
CAUSAL_PATTERNS = [
    r"\bcausa\w*\b", r"\bprovoca\w*\b", r"\bocasiona\w*\b", r"\bhace que\b", r"\bdebido a\b",
    r"\bgenera(n)? (más|mayor|menor) (impago|riesgo)\b", r"\bproduce(n)? (más|mayor|menor)\b",
    r"\bpor culpa de\b", r"\bes responsable de\b", r"\bya que\b", r"\bporque\b", r"\bdebido\b",
]
# Expresiones de negación que hacen aceptable una palabra causal ("no establecen relaciones causales").
CAUSAL_OK = [r"no (establece\w*|indica\w*|implica\w*|afirma\w*|significa\w*)[^.]*caus", r"no caus", r"sin (lenguaje|relaci\w+) caus"]


@dataclass
class GuardResult:
    """Resultado de la barrera: aprobada si no hay cifras sin respaldo ni lenguaje causal."""

    aprobada: bool
    cifras_sin_respaldo: List[str] = field(default_factory=list)
    lenguaje_causal: List[str] = field(default_factory=list)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _walk_strings(obj: Any) -> Iterable[str]:
    """Todos los textos dentro de un objeto anidado (dict, lista)."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _walk_strings(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _walk_strings(value)


def _walk_numbers(obj: Any) -> Iterable[float]:
    """Todos los números dentro de un objeto anidado, incluidos textos que son solo un número."""
    if _is_number(obj):
        yield obj
    elif isinstance(obj, str) and re.fullmatch(r"-?\d+(\.\d+)?", obj.strip()):
        yield float(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _walk_numbers(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _walk_numbers(value)


def parse_number(token: str) -> float:
    """Convierte un número del texto a float: '41,250,000' -> 41250000; '8,7' -> 8.7; '−1.5' -> -1.5."""
    token = token.replace("−", "-")
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", token):
        return float(token.replace(",", ""))
    return float(token.replace(",", "."))


def allowed_values(paquete: Dict[str, Any]) -> Set[float]:
    """Valores numéricos que el texto puede citar, con las conversiones del contrato."""
    sources: List[Any] = [paquete.get("cifras", {}), [t.get("filas", []) for t in paquete.get("tablas", [])]]
    values: Set[float] = set()
    for v in _walk_numbers(sources):
        values.update({float(v), abs(float(v))})
        if isinstance(v, float) and abs(v) <= 1:
            for scaled in (v * 100, abs(v) * 100):
                values.update({scaled, round(scaled, 1)})
    if paquete.get("consulta_id") == "C7":
        for frag in paquete.get("fragmentos", []):
            for token in NUMBER_RE.findall(frag.get("texto", "")):
                values.add(abs(parse_number(token)))
    return values


def names_to_strip(paquete: Dict[str, Any]) -> List[str]:
    """Nombres con dígitos que no son cifras: catálogo y textos del paquete (parámetros, cifras, tablas)."""
    texts = set(profiles.catalog_names())
    # Alias en español de los rangos de edad ("mayores de 30", "25 a 30"): son nombres, no cifras.
    texts.update(alias for alias in EXTRA_ALIASES["rango_edad"])
    texts.update(_walk_strings([paquete.get("parametros", {}), paquete.get("cifras", {}),
                                [t.get("filas", []) for t in paquete.get("tablas", [])]]))
    # Solo interesan los textos con algún dígito que no son un número solo
    # (un texto que es solo un número, como "6", ya está entre los valores permitidos).
    keep = [t.strip() for t in texts if re.search(r"\d", t) and not re.fullmatch(r"-?\d+(\.\d+)?", t.strip())]
    return sorted(set(keep), key=len, reverse=True)


def strip_non_figures(text: str, paquete: Dict[str, Any]) -> str:
    """Reemplaza por un espacio los nombres con dígitos que no son cifras."""
    for name in names_to_strip(paquete):
        text = re.sub(re.escape(name), " ", text, flags=re.I)
    for pattern in NON_FIGURE_PATTERNS:
        text = re.sub(pattern, " ", text, flags=re.I)
    return text


def extract_numbers(text: str, paquete: Dict[str, Any]) -> List[str]:
    """Números del texto (como aparecen) después de quitar los nombres que no son cifras."""
    return NUMBER_RE.findall(strip_non_figures(text, paquete))


def _supported(value: float, allowed: Set[float]) -> bool:
    return any(math.isclose(value, a, rel_tol=1e-9, abs_tol=1e-9) for a in allowed)


def find_causal_language(text: str) -> List[str]:
    """Expresiones causales del texto, ignorando las frases que niegan la causalidad."""
    lower = text.lower()
    for pattern in CAUSAL_OK:
        lower = re.sub(pattern + r"[^.]*", " ", lower)
    found = []
    for pattern in CAUSAL_PATTERNS:
        found += [m.group(0) for m in re.finditer(pattern, lower)]
    return found


def check(text: str, paquete: Dict[str, Any]) -> GuardResult:
    """Aplica la barrera a un texto redactado.

    Devuelve:
        GuardResult con aprobada = True solo si todas las cifras tienen respaldo en el
        paquete y no hay lenguaje causal.
    """
    allowed = allowed_values(paquete)
    unsupported = [tok for tok in extract_numbers(text, paquete) if not _supported(parse_number(tok), allowed)]
    causal = find_causal_language(text)
    return GuardResult(aprobada=not unsupported and not causal,
                       cifras_sin_respaldo=list(dict.fromkeys(unsupported)), lenguaje_causal=causal)
