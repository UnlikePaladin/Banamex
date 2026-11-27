"""Cargadores de los insumos de la evidencia real basada en el histórico (C2, C3 y C5).

C1, C2 (importancia y SHAP por valor) y C4 usan la inferencia real de src/serving/engine.py, que
lee los modelos y tablas de las Fases 2 y 3.

Cada cargador lee un archivo que genera una fase anterior y, si no existe, lanza
FileNotFoundError con un mensaje que dice qué falta y qué fase y script lo generan. Así
get_evidence() (modo "real") y los scripts de la Fase 5A pueden explicar por qué no hay
evidencia todavía.

Formato esperado de los archivos de las Fases 2 y 3:
    Es **provisional**: los scripts de esas fases todavía no existen. Se documenta en cada
    cargador para que, al escribirlos, produzcan estas columnas (o se ajuste aquí).
"""

import functools
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import pandas as pd

from src.data import profiles
from src.utils import PROJECT_ROOT, get_path

# ===== Archivos de insumo (en data/processed/ salvo los modelos) =====
HISTORY_FILE = "base_estandar.csv"

# Qué fase y script generan cada insumo (texto para el mensaje de error).
GENERATED_BY = {
    HISTORY_FILE: "lo genera la Fase 1 (scripts/01_datos/01_carga_y_diccionario.py)",
}

# Columnas mínimas del histórico estándar (nombres reales, CLAUDE.md §5).
HISTORY_COLUMNS = ["VINTAGE", "STRATEGY", "STRATEGY_SEGMENT", "PRODUCT", "CHANNEL", "AGE_TAG", "SCORE_TAG",
                   "MOB", "ENRACCTS", "OVER30ACCTS"]


def _relative(path: Path) -> str:
    """Ruta relativa a la raíz del repo (para los mensajes)."""
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _require(path: Path, what: str, generated_by: str) -> Path:
    """Devuelve la ruta si existe; si no, lanza FileNotFoundError con qué falta y quién lo genera."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Falta {_relative(path)} ({what}): {generated_by}.")
    return Path(path)


def _require_columns(df: pd.DataFrame, columns: Iterable[str], path: Path) -> None:
    """Lanza ValueError si al archivo le faltan columnas."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"A {_relative(path)} le faltan columnas: {', '.join(missing)}.")


# ===== Versión de datos =====
@functools.lru_cache(maxsize=8)
def _file_sha256(path: str, size: int, mtime_ns: int) -> str:
    """SHA-256 del archivo; size y mtime_ns forman parte de la llave del caché."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    """SHA-256 de un archivo, recalculado solo si cambió (tamaño o fecha de modificación)."""
    stat = Path(path).stat()
    return _file_sha256(str(path), stat.st_size, stat.st_mtime_ns)


def data_sha256(config: Dict[str, Any]) -> str:
    """Versión de los datos del histórico: SHA-256 del CSV crudo (CLAUDE.md §7).

    Si el CSV crudo (data/raw/base_cards_sintetica.csv) no está pero sí la base estándar,
    devuelve el SHA-256 de base_estandar.csv (en ese caso no coincide con el datos_sha256
    del metadata.json de los modelos, que se calcula sobre el crudo).
    """
    raw = get_path(config, "raw_data")
    if raw.exists():
        return file_sha256(raw)
    history = _require(get_path(config, "processed_dir") / HISTORY_FILE, "histórico estándar",
                       GENERATED_BY[HISTORY_FILE])
    return file_sha256(history)


# ===== Histórico (C2, C3, C5) =====
@functools.lru_cache(maxsize=2)
def _read_history(path: str, size: int, mtime_ns: int) -> pd.DataFrame:
    """Lee base_estandar.csv una vez por versión del archivo."""
    df = pd.read_csv(path, encoding="utf-8")
    _require_columns(df, HISTORY_COLUMNS, Path(path))
    return df


def load_history(config: Dict[str, Any]) -> pd.DataFrame:
    """Lee el DataFrame estándar del histórico (data/processed/base_estandar.csv).

    Formato: una fila por cohorte (VINTAGE, STRATEGY, STRATEGY_SEGMENT, PRODUCT, CHANNEL,
    AGE_TAG, SCORE_TAG) y MOB, con los nombres reales de columna (CLAUDE.md §5).

    Devuelve:
        Copia del DataFrame (la lectura se guarda en caché mientras el archivo no cambie).

    Lanza:
        FileNotFoundError si el archivo no existe (lo genera la Fase 1).
        ValueError si le faltan columnas de HISTORY_COLUMNS.
    """
    path = _require(get_path(config, "processed_dir") / HISTORY_FILE, "histórico estándar",
                    GENERATED_BY[HISTORY_FILE])
    stat = path.stat()
    return _read_history(str(path), stat.st_size, stat.st_mtime_ns).copy()
