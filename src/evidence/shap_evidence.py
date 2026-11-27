"""Evidencia apoyada en SHAP de S3: C1 (explain_profile) y C2 (variable_effect).

Son funciones de empaquetado: reciben los insumos ya calculados (predicción del perfil,
contribuciones SHAP, importancia global, tasas observadas) y arman el paquete del contrato.
Los insumos los calcula src/serving/engine.py con los modelos y tablas de las Fases 2 y 3.

SHAP de S3 está en escala logit y explica el modelo sin calibrar: se usa su signo y su tamaño
relativo, no se traduce a puntos porcentuales.
"""

from typing import Any, Dict, Optional

import pandas as pd

from src.data import profiles
from src.evidence.packaging import as_count, build_package, pct_text, round_amount, round_rate, table
from src.evidence.shap_phrases import NOTA_CAUSALIDAD, contribution_rows, reading_phrases, variable_label

MOTIVO_DARIA_20 = ("DARIA 2.0 solo tiene MOB 0 y 1: tiene línea asignada pero todavía no hay desempeño de "
                   "riesgo a 6 meses.")
MOTIVO_FUERA_DOMINIO = "El perfil está fuera del dominio de entrenamiento del modelo de tasa de impago."
PREDICTION_KEYS = ("tasa_s3", "nivel_riesgo", "confianza", "cuentas_maduras_similares")

# Artículo para la etiqueta de cada variable en las frases ("La estrategia", "El canal").
ARTICLES = {"estrategia": "La"}


# ===== C1 =====
def explain_profile(perfil: Dict[str, Any], prediccion: Optional[Dict[str, Any]],
                    contribuciones: Optional[pd.DataFrame], versiones: Dict[str, Any]) -> Dict[str, Any]:
    """C1: por qué un perfil tiene la tasa de impago estimada que tiene (factores de S3).

    Parámetros:
        perfil: claves estrategia, segmento_estrategia, producto, canal, rango_edad y
            rango_score (opcionales vintage y cuentas_planeadas).
        prediccion: salida de S3 con las reglas de consistencia, o None si no hay predicción
            para el perfil. Claves: estado ("ok" o "no_evaluable"), motivo (texto o None),
            tasa_s3 (fracción), nivel_riesgo (Bajo/Medio/Alto/Crítico), confianza
            (Alta/Media/Baja), cuentas_maduras_similares (entero) y, opcional,
            linea_promedio_s1 (pesos).
        contribuciones: DataFrame con una fila por variable original: variable, valor y
            contribucion (SHAP logit). Ver src.explain.phrases.
        versiones: {"modelo_s1", "modelo_s3", "datos_sha256", "horizonte_mob"}.

    Devuelve:
        Paquete C1. no_evaluable si la estrategia es DARIA 2.0 o si prediccion["estado"] es
        "no_evaluable" (perfil fuera de dominio); sin_evidencia si el perfil no es válido o
        faltan la predicción o las contribuciones.
    """
    parametros = {"perfil": perfil}
    versiones = dict(versiones)
    horizon = int(versiones.get("horizonte_mob", profiles.HORIZONTE_MOB))

    def other(estado: str, motivo: str) -> Dict[str, Any]:
        return build_package("C1", estado, parametros, versiones=versiones, motivo=motivo)

    errors = profiles.validate_profile(perfil)
    if errors:
        return other("sin_evidencia", "El perfil no es válido: " + " ".join(errors))
    if profiles.normalize_value(perfil["estrategia"]) in profiles.ESTRATEGIAS_NO_EVALUABLES_RIESGO:
        return other("no_evaluable", MOTIVO_DARIA_20)
    if prediccion is None:
        return other("sin_evidencia", "No hay predicción de la tasa de impago para este perfil.")
    if prediccion.get("estado") == "no_evaluable":
        return other("no_evaluable", prediccion.get("motivo") or MOTIVO_FUERA_DOMINIO)
    missing = [k for k in PREDICTION_KEYS if prediccion.get(k) is None]
    if missing:
        raise ValueError(f"A la predicción del perfil le faltan: {', '.join(missing)}.")
    if contribuciones is None or len(contribuciones) == 0:
        return other("sin_evidencia", "No hay contribuciones SHAP para este perfil.")

    tasa = round_rate(prediccion["tasa_s3"])
    cifras: Dict[str, Any] = {
        "tasa_s3": tasa,
        "nivel_riesgo": str(prediccion["nivel_riesgo"]),
        "confianza": str(prediccion["confianza"]),
        "cuentas_maduras_similares": as_count(prediccion["cuentas_maduras_similares"]),
    }
    if prediccion.get("linea_promedio_s1") is not None:
        cifras["linea_promedio_s1"] = round_amount(prediccion["linea_promedio_s1"])
    cifras["horizonte_meses"] = horizon
    tablas = [table("contribuciones_principales", ["variable", "valor", "direccion", "contribucion_logit"],
                    contribution_rows(contribuciones))]
    frases = [f"La tasa de impago estimada a {horizon} meses para este perfil es {pct_text(tasa)}, "
              f"nivel de riesgo {cifras['nivel_riesgo']}."] + reading_phrases(contribuciones)
    return build_package("C1", "ok", parametros, cifras, tablas, frases, versiones)


# ===== C2 =====
def variable_effect(variable: str, importancia: Optional[pd.DataFrame], tasas_observadas: Optional[pd.DataFrame],
                    versiones: Dict[str, Any]) -> Dict[str, Any]:
    """C2: cómo se relaciona una variable con la tasa de impago (importancia SHAP y tasas observadas).

    Parámetros:
        variable: clave de profiles.VARIABLES_ENTRADA ("canal", "producto", "mes_booking", …).
        importancia: DataFrame con columnas variable e importancia (media de |SHAP| de S3),
            una fila por variable original del modelo.
        tasas_observadas: DataFrame con una fila por valor de la variable y columnas valor,
            cuentas_expuestas, tasa_observada (fracción, cohortes maduras a H meses) y
            shap_medio (SHAP medio de S3 para ese valor; puede faltar). Se puede armar con
            src.evidence.history.observed_rates_by + la tabla de SHAP por valor.
        versiones: {"modelo_s1", "modelo_s3", "datos_sha256", "horizonte_mob"}.

    Cifras:
        posicion_importancia = lugar de la variable al ordenar importancia de mayor a menor (1 = la
        más importante; empates en el orden de entrada); variables_totales = filas de importancia.

    Devuelve:
        Paquete C2 (ok); sin_evidencia si la variable no es de entrada, no está en la
        importancia o no hay tasas observadas.
    """
    parametros = {"variable": variable}
    versiones = dict(versiones)

    def no_evidence(motivo: str) -> Dict[str, Any]:
        return build_package("C2", "sin_evidencia", parametros, versiones=versiones, motivo=motivo)

    if variable not in profiles.VARIABLES_ENTRADA:
        return no_evidence(f"'{variable}' no es una variable de entrada del modelo; usa una de "
                           f"{', '.join(profiles.VARIABLES_ENTRADA)}.")
    if importancia is None or variable not in set(importancia["variable"]):
        return no_evidence(f"No hay importancia SHAP para la variable {variable_label(variable)}.")
    if tasas_observadas is None or len(tasas_observadas) == 0:
        return no_evidence(f"No hay tasas observadas en cohortes maduras para la variable {variable_label(variable)}.")

    ranked = importancia.sort_values("importancia", ascending=False, kind="mergesort").reset_index(drop=True)
    position = int(ranked.index[ranked["variable"] == variable][0]) + 1
    total = int(len(ranked))

    rates = tasas_observadas.copy()
    if "shap_medio" not in rates.columns:
        rates["shap_medio"] = None
    filas = []
    for r in rates.itertuples(index=False):
        shap_value = None if r.shap_medio is None or pd.isna(r.shap_medio) else round(float(r.shap_medio), 3)
        filas.append([str(r.valor), as_count(r.cuentas_expuestas), round_rate(r.tasa_observada), shap_value])
    cifras = {"posicion_importancia": position, "variables_totales": total}
    tablas = [table(f"tasa_observada_por_{variable}",
                    [variable, "cuentas_expuestas", "tasa_observada", "shap_medio"], filas)]

    label = variable_label(variable)
    article = ARTICLES.get(variable, "El")
    frases = [f"{article} {label} es la variable {position} de {total} por importancia en el modelo de tasa de impago."]
    if len(filas) >= 2:
        # Valor con la tasa (redondeada) más alta y más baja; con empates, el primero de la tabla.
        highest = max(filas, key=lambda f: f[2])
        lowest = min(filas, key=lambda f: f[2])
        if highest[2] != lowest[2]:
            frases.append(f"Entre los valores de {label} mostrados, {highest[0]} tiene la tasa observada más alta "
                          f"({pct_text(highest[2])}) y {lowest[0]} la más baja ({pct_text(lowest[2])}).")
        else:
            frases.append(f"Los valores de {label} mostrados tienen la misma tasa observada ({pct_text(highest[2])}).")
    frases.append(NOTA_CAUSALIDAD)
    return build_package("C2", "ok", parametros, cifras, tablas, frases, versiones)
