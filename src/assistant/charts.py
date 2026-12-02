"""Herramienta de gráficas del asistente: genera una gráfica a partir del paquete de evidencia.

Qué hace:
    Dado un paquete de evidencia con estado "ok", arma la especificación de una gráfica (un dict
    JSON, sin depender de Plotly) que la interfaz dibuja. Cada consulta tiene su gráfica:

    C1  factores    qué características suben o bajan la tasa estimada del perfil (SHAP)
    C2  barras      tasa observada por valor de la variable (de cada 100 cuentas)
    C3  barras      tasa de los dos grupos comparados
    C4  estrategia  atrasos por estrategia y la diferencia con su intervalo
    C5  linea       Over30 acumulado por mes desde la apertura (MOB)
    C6  barras      perfiles del lote por nivel de riesgo
    C7  (ninguna: es una definición)

Por qué es determinista y no la dibuja el modelo de lenguaje:
    Las cifras de la gráfica salen solo de `cifras` y `tablas` del paquete, igual que las que
    puede citar el texto. Así la gráfica no puede mostrar un número sin respaldo.
"""

import re
from typing import Any, Dict, List, Optional

from src.assistant.text import normalize_text

# Palabras con las que el usuario pide una gráfica.
PATRON_GRAFICA = r"\b(grafic\w*|graph\w*|visualiz\w*|dibuj\w*|plot\w*|diagrama\w*|chart)\b"


def wants_chart(question: str) -> bool:
    """True si la pregunta pide explícitamente una gráfica."""
    return bool(re.search(PATRON_GRAFICA, normalize_text(question)))


def _table(paquete: Dict[str, Any], index: int = 0) -> Optional[Dict[str, Any]]:
    tablas = paquete.get("tablas") or []
    return tablas[index] if len(tablas) > index else None


def _rows(tabla: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [dict(zip(tabla["columnas"], fila)) for fila in tabla["filas"]]


def chart_for(paquete: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Especificación de la gráfica para un paquete, o None si la consulta no tiene gráfica.

    Formatos (todas las tasas como fracción; la interfaz las muestra "de cada 100"):
        {"tipo": "barras", "titulo", "categorias", "valores", "formato": "tasa"|"conteo", "colores": "riesgo"|None, "nota"}
        {"tipo": "linea", "titulo", "x", "y", "eje_x", "formato": "tasa", "nota"}
        {"tipo": "factores", "titulo", "filas": [{"variable", "valor", "contribucion"}], "nota"}
        {"tipo": "estrategia", "titulo", "tasas": {estrategia: tasa}, "diferencia", "inferior", "superior", "nota"}
    """
    if paquete.get("estado") != "ok":
        return None
    if paquete.get("funcion") == "assistant.compare_profiles":
        rows = [r for r in paquete.get("comparacion", []) if r["estado"] == "ok" and r["tasa"] is not None]
        return {"tipo": "barras", "titulo": "Riesgo estimado de cada perfil: atrasos de más de 30 días en 6 meses",
                "categorias": [r["nombre"] for r in rows], "valores": [r["tasa"] for r in rows], "formato": "tasa",
                "niveles": [r["nivel"] for r in rows],
                "nota": "Color por nivel de riesgo. Estimación del modelo publicado; describe, no indica causas."}
    cid = paquete.get("consulta_id")
    cifras = paquete.get("cifras", {})
    tabla = _table(paquete)

    if cid == "C1" and tabla:
        filas = [{"variable": r["variable"], "valor": str(r["valor"]), "contribucion": r["contribucion_logit"]}
                 for r in _rows(tabla)]
        return {"tipo": "factores", "titulo": "¿Qué características pesan más en la estimación de este perfil?",
                "filas": filas, "nota": "Describe cómo usa las variables el modelo; no indica causas."}
    if cid == "C2" and tabla:
        variable = tabla["columnas"][0]
        rows = [r for r in _rows(tabla) if r.get("tasa_observada") is not None]
        return {"tipo": "barras", "titulo": f"Cuentas que se atrasan más de 30 días en 6 meses, por {variable.replace('_', ' ')}",
                "categorias": [str(r[variable]) for r in rows], "valores": [r["tasa_observada"] for r in rows],
                "formato": "tasa", "colores": "extremos", "ordenar": True,
                "nota": "Tasas observadas en cohortes maduras. Es una comparación descriptiva, no causal."}
    if cid == "C3" and tabla:
        rows = _rows(tabla)
        name = tabla["columnas"][0]
        return {"tipo": "barras", "titulo": "Cuentas que se atrasan más de 30 días en 6 meses",
                "categorias": [str(r[name]) for r in rows], "valores": [r["tasa_over30"] for r in rows],
                "formato": "tasa", "colores": None,
                "nota": "Cohortes maduras a 6 meses. Es una comparación descriptiva, no causal."}
    if cid == "C4" and tabla:
        observed = {r["estrategia"]: r["tasa_over30"] for r in _rows(tabla) if r["metodo"] == "observado"}
        spec = {"tipo": "estrategia", "titulo": "Cuentas que se atrasaron más de 30 días en 6 meses, por estrategia",
                "tasas": observed, "sugerida": cifras.get("estrategia_sugerida"),
                "nota": "Ventana de asignación aleatoria 202511–202607. Es una sugerencia, no una decisión."}
        if "intervalo_inferior" in cifras:
            spec.update(diferencia=cifras["diferencia_tasa"], inferior=cifras["intervalo_inferior"],
                        superior=cifras["intervalo_superior"])
        return spec
    if cid == "C5" and tabla:
        rows = _rows(tabla)
        return {"tipo": "linea", "titulo": f"Over30 acumulado de la vintage {cifras.get('vintage', '')}, mes a mes",
                "x": [r["mob"] for r in rows], "y": [r["tasa_over30"] for r in rows],
                "eje_x": "Meses desde la apertura (MOB)", "formato": "tasa",
                "nota": "Acumulado: cuentas que han llegado a Over30 hasta cada mes."}
    if cid == "C6" and tabla:
        rows = _rows(tabla)
        return {"tipo": "barras", "titulo": "Perfiles del lote por nivel de riesgo",
                "categorias": [str(r["nivel_riesgo"]) for r in rows], "valores": [r["perfiles"] for r in rows],
                "formato": "conteo", "colores": "riesgo", "nota": "Crítico solo implica revisión, nunca rechazo."}
    return None
