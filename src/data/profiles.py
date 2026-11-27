"""Perfiles en español sobre el catálogo del contrato (src/data/catalog.py, de Luis).

Qué contiene:
    Las claves del perfil que usan la API, la app y el agente (estrategia, segmento_estrategia,
    producto, canal, rango_edad, rango_score), su correspondencia con las columnas reales, los
    valores permitidos de cada clave y la validación de un perfil.

Por qué es un módulo aparte:
    src/data/catalog.py es la fuente única de los valores (nombres de columna reales, en inglés);
    este módulo solo traduce a las claves en español de los contratos (api/schemas.py y
    docs/contratos/evidencia.md) y no repite ningún valor de catálogo.
"""

from typing import Any, Dict, List, Optional, Sequence

from src.data import catalog as cat
from src.data.cohorts import is_mature as _is_mature

FAMILIA_RECALIBRATION = cat.RECALIBRATION
FAMILIA_DARIA = cat.DARIA
ESTRATEGIAS: Dict[str, str] = cat.STRATEGY_FAMILY
ESTRATEGIAS_NO_EVALUABLES_RIESGO = tuple(cat.NOT_RISK_EVALUABLE)
SEGMENTOS: Dict[str, List[str]] = cat.SEGMENTS_BY_FAMILY
SCORES: Dict[str, List[str]] = cat.SCORES_BY_FAMILY
PRODUCTOS: List[str] = cat.PRODUCTS
CANALES: List[str] = cat.CHANNELS
RANGOS_EDAD: List[str] = cat.AGE_TAGS
VINTAGE_MIN, VINTAGE_MAX = cat.VINTAGE_MIN, cat.VINTAGE_MAX
HORIZONTE_MOB = 6

# ===== Claves del perfil (contratos docs/contratos/evidencia.md y api/schemas.py) =====
# Qué guarda: clave en español del perfil -> nombre real de la columna en los datos.
PERFIL_A_COLUMNA: Dict[str, str] = {
    "estrategia": "STRATEGY",
    "segmento_estrategia": "STRATEGY_SEGMENT",
    "producto": "PRODUCT",
    "canal": "CHANNEL",
    "rango_edad": "AGE_TAG",
    "rango_score": "SCORE_TAG",
}
PERFIL_CLAVES: List[str] = list(PERFIL_A_COLUMNA)
# Dimensiones compartidas entre familias: sobre ellas se comparan estrategias (C4, S4).
PERFIL_CLAVES_COMPARTIDAS: List[str] = ["producto", "canal", "rango_edad"]

# Variables de entrada de los modelos, con la etiqueta que ve el usuario.
VARIABLES_ENTRADA: Dict[str, str] = {
    "estrategia": "estrategia",
    "segmento_estrategia": "segmento de estrategia",
    "producto": "producto",
    "canal": "canal",
    "rango_edad": "rango de edad",
    "rango_score": "rango de score",
    "mes_booking": "mes de booking",
}


def normalize_value(value: Any) -> Any:
    """Quita espacios al inicio y al final de un texto; deja igual cualquier otro tipo."""
    return value.strip() if isinstance(value, str) else value


def max_mob(vintage: int) -> int:
    """MOB máximo observable de una vintage al corte (delegado en src/data/catalog.py)."""
    return cat.max_mob(vintage)


def is_mature(vintage: int, horizon: int = HORIZONTE_MOB) -> bool:
    """True si la vintage ya se observó hasta el MOB del horizonte (src/data/cohorts.py)."""
    return _is_mature(vintage, horizon)


def strategies_for_vintage(vintage: int) -> List[str]:
    """Estrategias posibles para una vintage (lista vacía si está fuera de rango)."""
    return list(cat.allowed_strategies(vintage) or [])


def family_of(strategy: str) -> Optional[str]:
    """Familia (Recalibration o DARIA) de una estrategia, o None si no está en el catálogo."""
    return cat.family_of(normalize_value(strategy))


def booking_month(vintage: int) -> int:
    """Mes de booking (1–12) derivado de la vintage AAAAMM (src/data/catalog.py)."""
    return cat.booking_month(vintage)


def vintages() -> List[int]:
    """Devuelve las vintages AAAAMM desde VINTAGE_MIN hasta VINTAGE_MAX, en orden."""
    out, year, month = [], VINTAGE_MIN // 100, VINTAGE_MIN % 100
    while year * 100 + month <= VINTAGE_MAX:
        out.append(year * 100 + month)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


def is_valid_vintage(vintage: Any) -> bool:
    """True si vintage es un entero AAAAMM dentro del rango de los datos."""
    return isinstance(vintage, int) and not isinstance(vintage, bool) and vintage in vintages()


def all_segments() -> List[str]:
    """Todos los segmentos de ambas familias, sin repetir y en orden."""
    return list(dict.fromkeys(SEGMENTOS[FAMILIA_RECALIBRATION] + SEGMENTOS[FAMILIA_DARIA]))


def all_scores() -> List[str]:
    """Todos los rangos de score de ambas familias."""
    return SCORES[FAMILIA_RECALIBRATION] + SCORES[FAMILIA_DARIA]


def values_for(key: str) -> List[str]:
    """Valores de catálogo de una clave del perfil (sin distinguir familia)."""
    catalogs = {
        "estrategia": list(ESTRATEGIAS),
        "segmento_estrategia": all_segments(),
        "producto": PRODUCTOS,
        "canal": CANALES,
        "rango_edad": RANGOS_EDAD,
        "rango_score": all_scores(),
    }
    if key not in catalogs:
        raise KeyError(f"'{key}' no es una dimensión del perfil; usa una de {', '.join(catalogs)}.")
    return list(catalogs[key])


def catalog_names() -> List[str]:
    """Todos los nombres de catálogo, útiles para no confundir sus números con cifras."""
    names = list(ESTRATEGIAS) + all_segments() + PRODUCTOS + CANALES + RANGOS_EDAD + all_scores()
    return list(dict.fromkeys(names))


def validate_profile(perfil: Dict[str, Any], required: Sequence[str] = PERFIL_CLAVES) -> List[str]:
    """Revisa un perfil contra los catálogos.

    Parámetros:
        perfil: diccionario con claves del perfil (estrategia, segmento_estrategia, …) y,
            opcionalmente, vintage y cuentas_planeadas.
        required: claves obligatorias. Para C4 basta con PERFIL_CLAVES_COMPARTIDAS.

    Devuelve:
        Lista de errores en español (vacía si el perfil es válido). Cada error dice qué falló
        y qué hacer.
    """
    errors = []
    if not isinstance(perfil, dict):
        return ["El perfil debe ser un objeto con las claves del perfil."]
    for key in required:
        if perfil.get(key) in (None, ""):
            errors.append(f"Falta '{key}'. Indica un valor del catálogo.")

    # Cada clave presente debe estar en su catálogo.
    for key in PERFIL_CLAVES:
        value = normalize_value(perfil.get(key))
        if value in (None, ""):
            continue
        if value not in values_for(key):
            errors.append(f"'{key}' = '{value}' no está en el catálogo. Usa uno de: {', '.join(values_for(key))}.")

    # Segmento y score deben pertenecer a la familia de la estrategia.
    family = family_of(perfil.get("estrategia") or "")
    if family is not None:
        for key, catalog in (("segmento_estrategia", SEGMENTOS[family]), ("rango_score", SCORES[family])):
            value = normalize_value(perfil.get(key))
            if value not in (None, "") and value in values_for(key) and value not in catalog:
                errors.append(f"'{key}' = '{value}' no corresponde a la familia {family} de la estrategia "
                              f"'{perfil['estrategia']}'. Usa uno de: {', '.join(catalog)}.")

    # Vintage opcional: rango y estrategia que le corresponde.
    vintage = perfil.get("vintage")
    if vintage is not None:
        if not is_valid_vintage(vintage):
            errors.append(f"'vintage' = {vintage!r} no es válida. Usa un entero AAAAMM entre {VINTAGE_MIN} y {VINTAGE_MAX}.")
        elif perfil.get("estrategia") and normalize_value(perfil["estrategia"]) not in strategies_for_vintage(vintage):
            errors.append(f"La estrategia '{perfil['estrategia']}' no corresponde a la vintage {vintage}. "
                          f"Para esa vintage usa: {', '.join(strategies_for_vintage(vintage))}.")

    # Cuentas planeadas opcionales: entero no negativo.
    cuentas = perfil.get("cuentas_planeadas")
    if cuentas is not None and (not isinstance(cuentas, int) or isinstance(cuentas, bool) or cuentas < 0):
        errors.append(f"'cuentas_planeadas' = {cuentas!r} debe ser un entero mayor o igual a 0.")
    return errors
