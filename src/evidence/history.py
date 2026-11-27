"""Evidencia sobre el histórico con pandas: C3 (compare_groups) y C5 (vintage_evolution).

Entrada común:
    El DataFrame estándar del histórico (data/processed/base_estandar.csv, src.evidence.inputs.
    load_history): una fila por cohorte y MOB, con los nombres reales de columna (VINTAGE,
    STRATEGY, STRATEGY_SEGMENT, PRODUCT, CHANNEL, AGE_TAG, SCORE_TAG, MOB, ENRACCTS,
    OVER30ACCTS, …).

Tasa de Over30 a H meses (S3, CLAUDE.md §6):
    tasa = Σ OVER30ACCTS / Σ ENRACCTS sobre las filas con MOB = H. Como OVER30ACCTS es
    acumulado, es la tasa acumulada de Over30 hasta el MOB H.

Pregunta abierta (CLAUDE.md §6 y §12, punto 4):
    El numerador es acumulado y el denominador (ENRACCTS, cuentas con saldo) es el vigente
    en ese MOB, así que puede haber cohortes con OVER30ACCTS > ENRACCTS. Si la Fase 1 muestra
    que es frecuente y se decide usar ACCOUNTS como denominador, basta cambiar
    DENOMINATOR_COLUMN (y los nombres de "cuentas_expuestas" en el texto).
"""

from typing import Any, Dict, List, Optional

import pandas as pd

from src.data import profiles
from src.evidence.packaging import (
    as_count,
    build_package,
    pct_text,
    pp_text,
    round_rate,
    table,
)

NUMERATOR_COLUMN = "OVER30ACCTS"
DENOMINATOR_COLUMN = "ENRACCTS"
NO_INDICADO = "no_indicado"

# Artículo para la etiqueta de cada dimensión en las frases ("la estrategia", "el canal").
ARTICLES = {"estrategia": "la"}


def _versions(datos_sha256: Optional[str], horizon: int) -> Dict[str, Any]:
    """Versiones de la evidencia del histórico (mismas claves que data/mock/evidencia_c3.json)."""
    return {"datos_sha256": datos_sha256 or NO_INDICADO, "horizonte_mob": int(horizon)}


def mature_rows(df: pd.DataFrame, horizon: int = profiles.HORIZONTE_MOB) -> pd.DataFrame:
    """Filas en MOB = horizon de vintages maduras (profiles.is_mature)."""
    is_mature = df["VINTAGE"].astype(int).map(lambda v: profiles.is_mature(int(v), horizon))
    return df[is_mature & (df["MOB"].astype(int) == int(horizon))]


def _with_booking_month(df: pd.DataFrame) -> pd.DataFrame:
    """Copia con la columna mes_booking (1–12) derivada de VINTAGE, como texto."""
    out = df.copy()
    out["mes_booking"] = out["VINTAGE"].astype(int).map(profiles.booking_month).astype(str)
    return out


def _column_for(dimension: str) -> str:
    """Columna del histórico de una dimensión del perfil o de mes_booking."""
    return "mes_booking" if dimension == "mes_booking" else profiles.PERFIL_A_COLUMNA[dimension]


def observed_rates_by(df: pd.DataFrame, variable: str, horizon: int = profiles.HORIZONTE_MOB) -> pd.DataFrame:
    """Tasa observada de Over30 a H meses por valor de una variable, en cohortes maduras.

    Parámetros:
        df: histórico estándar.
        variable: clave de profiles.VARIABLES_ENTRADA (dimensión del perfil o mes_booking).
        horizon: MOB del horizonte.

    Devuelve:
        DataFrame con columnas valor, cuentas_expuestas, cuentas_over30 y tasa_observada
        (= cuentas_over30 / cuentas_expuestas, sin redondear), solo los valores con
        cuentas expuestas > 0. Orden: el del catálogo (mes_booking de 1 a 12).
    """
    if variable not in profiles.VARIABLES_ENTRADA:
        raise ValueError(f"'{variable}' no es una variable de entrada; usa una de {', '.join(profiles.VARIABLES_ENTRADA)}.")
    sub = mature_rows(_with_booking_month(df), horizon)
    column = _column_for(variable)
    grouped = (sub.assign(valor=sub[column].astype(str).str.strip())
               .groupby("valor", sort=False)[[DENOMINATOR_COLUMN, NUMERATOR_COLUMN]].sum())
    grouped = grouped[grouped[DENOMINATOR_COLUMN] > 0]
    out = pd.DataFrame({
        "valor": grouped.index.astype(str),
        "cuentas_expuestas": grouped[DENOMINATOR_COLUMN].to_numpy(),
        "cuentas_over30": grouped[NUMERATOR_COLUMN].to_numpy(),
    })
    out["tasa_observada"] = out["cuentas_over30"] / out["cuentas_expuestas"]
    order = ([str(m) for m in range(1, 13)] if variable == "mes_booking" else profiles.values_for(variable))
    rank = {v: i for i, v in enumerate(order)}
    out["_orden"] = out["valor"].map(lambda v: rank.get(v, len(rank)))
    return out.sort_values(["_orden", "valor"], kind="mergesort").drop(columns="_orden").reset_index(drop=True)


# ===== C3 =====
def compare_groups(df: pd.DataFrame, dimension: str, valor_a: str, valor_b: str,
                   horizon: int = profiles.HORIZONTE_MOB, datos_sha256: Optional[str] = None) -> Dict[str, Any]:
    """C3: compara la tasa de Over30 a H meses de dos valores de una dimensión, en cohortes maduras.

    Parámetros:
        df: histórico estándar (nombres reales de columna).
        dimension: clave del perfil ("producto", "canal", "estrategia", …).
        valor_a, valor_b: dos valores del catálogo de esa dimensión.
        horizon: MOB del horizonte (6).
        datos_sha256: versión de los datos (src.evidence.inputs.data_sha256); "no_indicado" si es None.

    Fórmulas (por grupo g = a, b; filas con MOB = horizon de vintages maduras y dimensión = g):
        cuentas_expuestas_g = Σ ENRACCTS;  cuentas_over30_g = Σ OVER30ACCTS
        tasa_g = cuentas_over30_g / cuentas_expuestas_g             (cifras: redondeada a 3 decimales)
        diferencia = tasa_a − tasa_b, con las tasas sin redondear   (cifras: redondeada a 3 decimales)
        cohortes_maduras = número de filas (cohortes) de los dos grupos en MOB = horizon.
    Ver en el docstring del módulo la pregunta abierta sobre el denominador (ENRACCTS vs ACCOUNTS).

    Devuelve:
        Paquete C3 (ok); sin_evidencia si la dimensión o un valor no son válidos, si los dos
        valores son iguales o si algún grupo no tiene cuentas expuestas en cohortes maduras.
    """
    parametros = {"dimension": dimension, "valor_a": valor_a, "valor_b": valor_b}
    versiones = _versions(datos_sha256, horizon)

    def no_evidence(motivo: str) -> Dict[str, Any]:
        return build_package("C3", "sin_evidencia", parametros, versiones=versiones, motivo=motivo)

    if dimension not in profiles.PERFIL_A_COLUMNA:
        return no_evidence(f"La dimensión '{dimension}' no se puede comparar; usa una de "
                           f"{', '.join(profiles.PERFIL_A_COLUMNA)}.")
    a, b = profiles.normalize_value(valor_a), profiles.normalize_value(valor_b)
    catalog_values = profiles.values_for(dimension)
    invalid = [str(v) for v in (a, b) if v not in catalog_values]
    if invalid:
        return no_evidence(f"{', '.join(invalid)} no está en el catálogo de {profiles.VARIABLES_ENTRADA[dimension]}.")
    if a == b:
        return no_evidence("Indica dos valores distintos para comparar.")

    column = profiles.PERFIL_A_COLUMNA[dimension]
    sub = mature_rows(df, horizon)
    values = sub[column].astype(str).str.strip()
    groups = {g: sub[values == g] for g in (a, b)}
    exposed = {g: float(groups[g][DENOMINATOR_COLUMN].sum()) for g in (a, b)}
    over30 = {g: float(groups[g][NUMERATOR_COLUMN].sum()) for g in (a, b)}
    empty = [g for g in (a, b) if exposed[g] <= 0]
    if empty:
        return no_evidence(f"No hay cohortes maduras a {horizon} meses con cuentas expuestas para "
                           f"{' ni para '.join(empty)}.")

    raw_rate = {g: over30[g] / exposed[g] for g in (a, b)}
    rate = {g: round_rate(raw_rate[g]) for g in (a, b)}
    diff = round_rate(raw_rate[a] - raw_rate[b])
    cifras = {
        "tasa_a": rate[a],
        "tasa_b": rate[b],
        "diferencia": diff,
        "cuentas_expuestas_a": as_count(exposed[a]),
        "cuentas_expuestas_b": as_count(exposed[b]),
        "cohortes_maduras": int(len(groups[a]) + len(groups[b])),
        "horizonte_meses": int(horizon),
    }
    filas = [[g, as_count(exposed[g]), as_count(over30[g]), rate[g]] for g in (a, b)]
    tablas = [table(f"comparacion_over30_mob{horizon}",
                    [dimension, "cuentas_expuestas", "cuentas_over30", "tasa_over30"], filas)]
    label = profiles.VARIABLES_ENTRADA[dimension]
    article = ARTICLES.get(dimension, "el")
    frases = [
        f"En cohortes maduras, la tasa de Over30 a {horizon} meses es {pct_text(rate[a])} en {a} "
        f"y {pct_text(rate[b])} en {b}.",
        f"La diferencia observada es de {pp_text(diff)} puntos porcentuales ({a} menos {b}).",
        f"Es una comparación descriptiva; no indica que {article} {label} cause la diferencia.",
    ]
    return build_package("C3", "ok", parametros, cifras, tablas, frases, versiones)


# ===== C5 =====
def vintage_evolution(df: pd.DataFrame, vintage: int, horizon: int = profiles.HORIZONTE_MOB,
                      datos_sha256: Optional[str] = None) -> Dict[str, Any]:
    """C5: evolución de la tasa acumulada de Over30 por MOB en una vintage.

    Parámetros:
        df: histórico estándar (nombres reales de columna).
        vintage: AAAAMM entre 202401 y 202609.
        horizon: MOB del horizonte (6); la tabla va de MOB 0 a horizon.
        datos_sha256: versión de los datos; "no_indicado" si es None.

    Fórmulas (filas de la vintage, sumando todas sus cohortes; en la ventana aleatoria
    mezcla las dos estrategias de esa vintage):
        para cada MOB m: cuentas_expuestas_m = Σ ENRACCTS; cuentas_over30_m = Σ OVER30ACCTS;
        tasa_over30_m = cuentas_over30_m / cuentas_expuestas_m (redondeada a 3 decimales;
        None si no hay cuentas expuestas en ese MOB).
        tasa_over30_mob<H> = tasa en MOB = horizon; mob_maximo_observado = máximo MOB de la
        vintage; cuentas_mob0 = Σ ENRACCTS en MOB 0.
    Ver en el docstring del módulo la pregunta abierta sobre el denominador (ENRACCTS vs ACCOUNTS).

    Devuelve:
        Paquete C5 (ok); sin_evidencia si la vintage está fuera de rango, si no tiene filas
        o si todavía no llega al MOB del horizonte con cuentas expuestas (no es madura).
    """
    parametros = {"vintage": vintage}
    versiones = _versions(datos_sha256, horizon)

    def no_evidence(motivo: str) -> Dict[str, Any]:
        return build_package("C5", "sin_evidencia", parametros, versiones=versiones, motivo=motivo)

    if not profiles.is_valid_vintage(vintage):
        return no_evidence(f"La vintage {vintage!r} está fuera del rango de los datos "
                           f"({profiles.VINTAGE_MIN} a {profiles.VINTAGE_MAX}).")
    sub = df[df["VINTAGE"].astype(int) == vintage]
    if sub.empty:
        return no_evidence(f"El histórico no tiene filas de la vintage {vintage}.")

    by_mob = sub.groupby(sub["MOB"].astype(int))[[DENOMINATOR_COLUMN, NUMERATOR_COLUMN]].sum().sort_index()
    mob_max = int(by_mob.index.max())
    if horizon not in by_mob.index or by_mob.loc[horizon, DENOMINATOR_COLUMN] <= 0:
        return no_evidence(f"La vintage {vintage} solo se ha observado hasta el MOB {mob_max}: todavía no "
                           f"tiene la tasa de Over30 a {horizon} meses (no es madura).")

    filas: List[list] = []
    for mob, row in by_mob.loc[by_mob.index <= horizon].iterrows():
        exposed, over30 = float(row[DENOMINATOR_COLUMN]), float(row[NUMERATOR_COLUMN])
        rate = round_rate(over30 / exposed) if exposed > 0 else None
        filas.append([int(mob), as_count(exposed), as_count(over30), rate])
    rate_h = round_rate(by_mob.loc[horizon, NUMERATOR_COLUMN] / by_mob.loc[horizon, DENOMINATOR_COLUMN])
    mob0 = by_mob.loc[0, DENOMINATOR_COLUMN] if 0 in by_mob.index else 0
    cifras = {
        "vintage": int(vintage),
        "horizonte_meses": int(horizon),
        f"tasa_over30_mob{horizon}": rate_h,
        "mob_maximo_observado": mob_max,
        "cuentas_mob0": as_count(mob0),
    }
    tablas = [table("over30_por_mob", ["mob", "cuentas_expuestas", "cuentas_over30", "tasa_over30"], filas)]
    frases = [
        f"En la vintage {vintage}, la tasa acumulada de Over30 llega a {pct_text(rate_h)} en el MOB {horizon}.",
        f"Esta vintage se ha observado hasta el MOB {mob_max}.",
    ]
    return build_package("C5", "ok", parametros, cifras, tablas, frases, versiones)

