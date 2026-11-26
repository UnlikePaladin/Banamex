"""Lotes de resultados cargados en la sesión (los usa la API al predecir y C6 al resumir).

Qué guarda:
    En memoria del proceso, lote_id -> DataFrame de resultados con las columnas
    RESULT_COLUMNS (las de salida de api/schemas.py, tarea 4.1).

Por qué en memoria y no en disco:
    Los registros no deben guardar el contenido de los lotes (PLAN.md 4.6). El lote vive
    mientras corre la API; al cerrarla se pierde.
"""

import threading
import uuid
from typing import Dict, List, Optional

import pandas as pd

# Columnas de salida por perfil (mismo orden que la exportación a CSV de la app).
RESULT_COLUMNS: List[str] = [
    "id_perfil", "estrategia", "segmento_estrategia", "producto", "canal", "rango_edad", "rango_score",
    "vintage", "cuentas_planeadas", "linea_promedio", "monto_total", "tasa_impago", "nivel_riesgo",
    "estrategia_sugerida", "intervalo_inferior", "intervalo_superior", "confianza", "estado", "motivo",
    "alerta_revision", "frase_lectura", "modelo_s1", "modelo_s3", "datos_sha256", "horizonte_mob", "simulado",
]

_LOCK = threading.Lock()
_BATCHES: Dict[str, pd.DataFrame] = {}
MAX_BATCHES = 20  # se descartan los más antiguos para no acumular memoria


def new_batch_id() -> str:
    """Identificador nuevo de lote: 'lote_' + 8 caracteres hexadecimales."""
    return "lote_" + uuid.uuid4().hex[:8]


def register_batch(results: pd.DataFrame, lote_id: Optional[str] = None) -> str:
    """Guarda un lote de resultados y devuelve su identificador."""
    missing = [c for c in RESULT_COLUMNS if c not in results.columns]
    if missing:
        raise ValueError(f"Al lote le faltan columnas de resultado: {', '.join(missing)}.")
    lote_id = lote_id or new_batch_id()
    with _LOCK:
        _BATCHES[lote_id] = results[RESULT_COLUMNS].copy()
        while len(_BATCHES) > MAX_BATCHES:
            _BATCHES.pop(next(iter(_BATCHES)))
    return lote_id


def get_batch(lote_id: str) -> Optional[pd.DataFrame]:
    """Devuelve una copia del lote, o None si no existe."""
    with _LOCK:
        batch = _BATCHES.get(lote_id)
        return None if batch is None else batch.copy()


def clear_batches() -> None:
    """Borra todos los lotes (útil en pruebas)."""
    with _LOCK:
        _BATCHES.clear()
