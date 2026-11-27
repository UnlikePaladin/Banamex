"""Evidencia C6 (summarize_batch): resumen de un lote de resultados cargado en la sesión.

Entrada:
    El lote que guardó la API al predecir (src.evidence.batches.get_batch): un DataFrame con
    las columnas de batches.RESULT_COLUMNS (estado, tasa_impago, nivel_riesgo, monto_total,
    cuentas_planeadas, modelo_s1, modelo_s3, datos_sha256, horizonte_mob, simulado, …).
"""

from typing import Any, Dict, List

import pandas as pd

from src.evidence.batches import get_batch
from src.evidence.packaging import (
    amount_text,
    build_package,
    pct_text,
    plural,
    round_amount,
    round_rate,
    table,
)

NIVELES_RIESGO = ["Bajo", "Medio", "Alto", "Crítico"]
NO_INDICADO = "no_indicado"


def _version_value(batch: pd.DataFrame, column: str) -> Any:
    """Valor único de una columna de versión del lote; varios se unen con ", "."""
    values = [v for v in batch[column].dropna().unique().tolist() if v != ""]
    if not values:
        return NO_INDICADO
    if column == "horizonte_mob":
        return int(values[0]) if len(values) == 1 else ", ".join(str(int(v)) for v in sorted(values))
    return str(values[0]) if len(values) == 1 else ", ".join(sorted(str(v) for v in values))


def weighted_mean_rate(evaluated: pd.DataFrame) -> Dict[str, Any]:
    """Tasa media del lote sobre los perfiles evaluados con tasa.

    Fórmula:
        Si todos esos perfiles traen cuentas_planeadas > 0:
            tasa_media = Σ (tasa_impago_i × cuentas_planeadas_i) / Σ cuentas_planeadas_i
        Si alguno no las trae, promedio simple: tasa_media = Σ tasa_impago_i / n.
        Por qué: con cuentas planeadas, la tasa media es la fracción esperada de cuentas en
        Over30 del lote completo; si falta alguna, ponderar solo con las que hay dejaría fuera
        perfiles, así que se usa el promedio simple de todos y la frase lo dice.

    Devuelve:
        {"tasa": float o None (sin perfiles con tasa), "ponderada": bool}
    """
    rated = evaluated[evaluated["tasa_impago"].notna()]
    if rated.empty:
        return {"tasa": None, "ponderada": False}
    rates = rated["tasa_impago"].astype(float)
    weights = pd.to_numeric(rated["cuentas_planeadas"], errors="coerce")
    if weights.notna().all() and (weights > 0).all():
        return {"tasa": float((rates * weights).sum() / weights.sum()), "ponderada": True}
    return {"tasa": float(rates.mean()), "ponderada": False}


def summarize_batch(lote_id: str) -> Dict[str, Any]:
    """C6: resume el lote de resultados lote_id.

    Cifras:
        perfiles_totales = filas del lote; perfiles_evaluados = filas con estado "ok";
        perfiles_no_evaluables = totales − evaluados;
        monto_total_esperado = Σ monto_total de las filas que lo traen (se omite si ninguna);
        tasa_media_ponderada = ver weighted_mean_rate (se omite si no hay perfiles evaluados con tasa);
        perfiles_riesgo_critico = filas con nivel_riesgo "Crítico".
    Tabla perfiles_por_nivel_de_riesgo: perfiles evaluados por nivel (Bajo, Medio, Alto, Crítico).
    Versiones: modelo_s1, modelo_s3, datos_sha256 y horizonte_mob tomados del lote.
    simulado: True si alguna fila del lote viene de predicciones simuladas (prediction_mode =
    "mock"), para que el agente no presente como reales cifras de un lote simulado.

    Devuelve:
        Paquete C6 (ok); sin_evidencia si el lote no existe o está vacío.
    """
    parametros = {"lote_id": lote_id}
    batch = get_batch(lote_id) if isinstance(lote_id, str) else None
    if batch is None:
        return build_package("C6", "sin_evidencia", parametros, motivo=(
            f"No hay un lote cargado con el identificador {lote_id!r} en esta sesión; carga un archivo de perfiles."))
    if batch.empty:
        return build_package("C6", "sin_evidencia", parametros, motivo="El lote cargado no tiene perfiles.")

    versiones = {c: _version_value(batch, c) for c in ("modelo_s1", "modelo_s3", "datos_sha256", "horizonte_mob")}
    simulado = bool(batch["simulado"].fillna(False).astype(bool).any())

    total = int(len(batch))
    evaluated = batch[batch["estado"] == "ok"]
    n_eval = int(len(evaluated))
    n_no_eval = total - n_eval
    critical = int((batch["nivel_riesgo"] == "Crítico").sum())
    montos = pd.to_numeric(batch["monto_total"], errors="coerce").dropna()
    mean_rate = weighted_mean_rate(evaluated)

    cifras: Dict[str, Any] = {
        "perfiles_totales": total,
        "perfiles_evaluados": n_eval,
        "perfiles_no_evaluables": n_no_eval,
    }
    if not montos.empty:
        cifras["monto_total_esperado"] = round_amount(montos.sum())
    if mean_rate["tasa"] is not None:
        cifras["tasa_media_ponderada"] = round_rate(mean_rate["tasa"])
    cifras["perfiles_riesgo_critico"] = critical

    counts = evaluated["nivel_riesgo"].value_counts()
    filas = [[nivel, int(counts.get(nivel, 0))] for nivel in NIVELES_RIESGO]
    tablas = [table("perfiles_por_nivel_de_riesgo", ["nivel_riesgo", "perfiles"], filas)]

    frases: List[str] = [
        f"El lote tiene {total} {plural(total, 'perfil', 'perfiles')}; {n_eval} "
        f"{plural(n_eval, 'se evaluó', 'se evaluaron')} y {n_no_eval} {plural(n_no_eval, 'no es evaluable', 'no son evaluables')}."
    ]
    rate_part = None
    if "tasa_media_ponderada" in cifras:
        kind = ("La tasa media ponderada de impago esperada" if mean_rate["ponderada"] else
                "La tasa media de impago esperada (promedio simple: no todos los perfiles traen cuentas planeadas)")
        rate_part = f"{kind} es {pct_text(cifras['tasa_media_ponderada'])}"
    amount_part = (f"el monto total esperado es {amount_text(cifras['monto_total_esperado'])} pesos"
                   if "monto_total_esperado" in cifras else None)
    if rate_part and amount_part:
        frases.append(f"{rate_part} y {amount_part}.")
    elif rate_part:
        frases.append(f"{rate_part}; ningún perfil trae cuentas planeadas, así que no hay monto total.")
    elif amount_part:
        frases.append(f"Ningún perfil evaluado tiene tasa de impago; {amount_part}.")
    if critical:
        frases.append(f"{critical} {plural(critical, 'perfil tiene', 'perfiles tienen')} riesgo Crítico y "
                      f"{plural(critical, 'requiere', 'requieren')} revisión.")
    else:
        frases.append("Ningún perfil tiene riesgo Crítico.")
    return build_package("C6", "ok", parametros, cifras, tablas, frases, versiones, simulado=simulado)
