"""Catálogos de las dimensiones del dataset (fuente: data/contracts/diccionario_variables.csv).

Qué contiene:
    Los valores permitidos de cada dimensión (estrategia, segmento, producto, canal,
    rango de edad y rango de score), la estrategia que corresponde a cada vintage y
    funciones para validar un perfil contra estos catálogos.

Por qué está escrito a mano y no se lee del CSV en cada llamada:
    El diccionario describe los valores dentro de un texto libre; copiarlos aquí deja
    los catálogos legibles y versionados. tests/test_catalog.py vuelve a extraerlos del
    diccionario y comprueba que coinciden, así que si el diccionario cambia la prueba falla.

Decisión sobre espacios al final:
    El diccionario trae "Brands-NonPayroll-OffUs&LE " y "AAC Off Us Non-Payroll " con un
    espacio al final. Aquí se guardan **sin** el espacio (normalize_value aplica strip).
    Provisional: falta confirmarlo contra el CSV de datos en la Fase 1; si los datos traen
    el espacio, el cargador debe aplicar .str.strip() a las columnas categóricas.
"""

from typing import Any, Dict, List, Optional, Sequence

# ===== Familias de estrategia =====
# Qué guarda: estrategia -> familia. Por qué: segmentos y rangos de score dependen de la familia.
FAMILIA_RECALIBRATION = "Recalibration"
FAMILIA_DARIA = "DARIA"

ESTRATEGIAS: Dict[str, str] = {
    "14.Recalibration 1.0": FAMILIA_RECALIBRATION,
    "15.Recalibration 2.0": FAMILIA_RECALIBRATION,
    "r.Reca champ": FAMILIA_RECALIBRATION,
    "DARIA 1.6": FAMILIA_DARIA,
    "DARIA 2.0": FAMILIA_DARIA,
}

# DARIA 2.0 solo tiene MOB 0 y 1: hay línea asignada, pero no desempeño de riesgo a 6 meses.
ESTRATEGIAS_NO_EVALUABLES_RIESGO = ("DARIA 2.0",)

SEGMENTOS: Dict[str, List[str]] = {
    FAMILIA_RECALIBRATION: [
        "Brands-NonPayroll-OffUs&LE",
        "Brands-NonPayroll-OnUs",
        "Brands-Payroll-OffUs&LE",
        "Brands-Payroll-OnUs",
        "Costco",
        "HomeDepot & Affinity",
        "Priority & Affluent",
    ],
    FAMILIA_DARIA: [
        "AAC Off Us Non-Payroll",
        "AAC Off Us Payroll",
        "AAC On Us",
        "Affinity",
        "Affluent",
        "Costco - Young <31",
        "Costco - Non-LE",
        "Costco - LE",
        "Home Depot - Young <31",
        "Home Depot - LE",
        "Home Depot - Non-LE",
        "LE Commun. & NTR",
        "LE Inq Only & No Hit",
        "LE Thin",
        "Priority Qualified",
        "Young < 25",
        "Young 25-30",
    ],
}

# Rangos de score en orden creciente (el orden importa para la posición relativa 0–1).
SCORES: Dict[str, List[str]] = {
    FAMILIA_RECALIBRATION: ["<130", "130-140", "141-150", "151-160", "161-170", "171-180", "181-190", "190+"],
    FAMILIA_DARIA: [
        "a.<=154", "b.155-159", "c.160-164", "d.165-169", "e.170-174",
        "f.175-189", "g.190-199", "h.200-204", "i.205+",
    ],
}

PRODUCTOS: List[str] = [
    "Affinity", "Clasica", "Conquista", "Costco", "Descubre", "Explora",
    "Home Depot", "Joy", "Oro", "Platinum", "Teleton", "Beyond",
]

CANALES: List[str] = [
    "Aeropuerto", "Affinity", "Beyond/Prestige", "Branch", "Costco", "F2F",
    "Home Depot", "Internet", "One Click", "Others", "TMK", "Turismo",
]

# Rango de edad en orden: su posición + 1 es la codificación ordinal (1 a 3) de CLAUDE.md §7.
RANGOS_EDAD: List[str] = ["01| Young < 25", "02| Young 25-30", "03| Mature >30"]

# ===== Vintages y estrategia según vintage =====
VINTAGE_MIN = 202401
VINTAGE_MAX = 202609  # corte estático de los datos
HORIZONTE_MOB = 6
VINTAGE_MADURA_MAX = 202603  # última vintage observada hasta MOB = 6 al corte 202609

# (vintage inicial, vintage final, estrategias posibles). Fuente: diccionario, variable STRATEGY.
ESTRATEGIA_POR_VINTAGE = [
    (202401, 202405, ["14.Recalibration 1.0"]),
    (202406, 202507, ["15.Recalibration 2.0"]),
    (202508, 202510, ["r.Reca champ"]),
    (202511, 202607, ["r.Reca champ", "DARIA 1.6"]),
    (202608, 202609, ["r.Reca champ", "DARIA 2.0"]),
]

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


def max_mob(vintage: int) -> int:
    """MOB máximo observable de una vintage al corte: meses entre la vintage y VINTAGE_MAX.

    Fórmula: (año_corte − año_v) × 12 + (mes_corte − mes_v); 202401 -> 32, 202609 -> 0.
    """
    return (VINTAGE_MAX // 100 - vintage // 100) * 12 + (VINTAGE_MAX % 100 - vintage % 100)


def is_mature(vintage: int, horizon: int = HORIZONTE_MOB) -> bool:
    """True si la vintage ya se observó hasta el MOB del horizonte."""
    return max_mob(vintage) >= horizon


def booking_month(vintage: int) -> int:
    """Mes de booking (1–12) derivado de la vintage AAAAMM."""
    return vintage % 100


def strategies_for_vintage(vintage: int) -> List[str]:
    """Estrategias posibles para una vintage según el diccionario (lista vacía si está fuera de rango)."""
    for start, end, strategies in ESTRATEGIA_POR_VINTAGE:
        if start <= vintage <= end:
            return list(strategies)
    return []


def family_of(strategy: str) -> Optional[str]:
    """Familia (Recalibration o DARIA) de una estrategia, o None si no está en el catálogo."""
    return ESTRATEGIAS.get(normalize_value(strategy))


def score_position(score: str, family: str) -> float:
    """Posición relativa del rango de score dentro de su familia, entre 0 y 1.

    Fórmula: posición = índice / (n − 1), con índice el lugar del rango en SCORES[family]
    (0 el más bajo) y n el número de rangos de la familia.
    """
    scores = SCORES[family]
    return scores.index(normalize_value(score)) / (len(scores) - 1)


def age_ordinal(age_tag: str) -> int:
    """Codificación ordinal del rango de edad: 1, 2 o 3."""
    return RANGOS_EDAD.index(normalize_value(age_tag)) + 1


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
