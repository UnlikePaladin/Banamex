"""Cargadores de los insumos de la evidencia real (C1–C5).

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

from src.data import catalog
from src.utils import PROJECT_ROOT, get_path

# ===== Archivos de insumo (en data/processed/ salvo los modelos) =====
HISTORY_FILE = "base_estandar.csv"
PROFILE_PREDICTIONS_FILE = "s3_predicciones_perfiles.csv"
PROFILE_SHAP_FILE = "shap_s3_perfiles.csv"
SHAP_IMPORTANCE_FILE = "shap_s3_importancia.csv"
SHAP_BY_VALUE_FILE = "shap_s3_por_valor.csv"
S4_FILE = "s4_por_perfil.csv"

# Qué fase y script generan cada insumo (texto para el mensaje de error).
GENERATED_BY = {
    HISTORY_FILE: "lo genera la Fase 1 (scripts/01_datos/01_carga_y_diccionario.py)",
    PROFILE_PREDICTIONS_FILE: "lo generan las Fases 2 y 3 (modelo S3 de scripts/02_modelos_prediccion/05_s3_xgboost.py "
                              "con las reglas de scripts/03_estrategia_y_explicabilidad/05_reglas_consistencia.py)",
    PROFILE_SHAP_FILE: "lo genera la Fase 3 (scripts/03_estrategia_y_explicabilidad/08_shap_perfil.py)",
    SHAP_IMPORTANCE_FILE: "lo genera la Fase 3 (scripts/03_estrategia_y_explicabilidad/06_shap_global.py)",
    SHAP_BY_VALUE_FILE: "lo genera la Fase 3 (scripts/03_estrategia_y_explicabilidad/06_shap_global.py)",
    S4_FILE: "lo genera la Fase 3 (scripts/03_estrategia_y_explicabilidad/04_s4_sugerencia_y_validacion.py)",
    "s1": "lo genera la Fase 2 (scripts/02_modelos_prediccion/02_s1_xgboost.py)",
    "s3": "lo genera la Fase 2 (scripts/02_modelos_prediccion/05_s3_xgboost.py)",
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


# ===== Modelos publicados (C1, C2, C4) =====
def _model_version(config: Dict[str, Any], salida: str) -> Dict[str, Any]:
    """Lee models/<salida>/actual.json y el metadata.json de esa versión.

    Formato esperado (provisional, lo fija src/models/registry.py en la Fase 2):
        actual.json = {"version": "<carpeta de la versión>", ...}
        <versión>/metadata.json con, entre otros, "datos_sha256".
    """
    models_dir = get_path(config, "models_dir")
    actual = _require(models_dir / salida / "actual.json", f"versión publicada del modelo {salida.upper()}",
                      GENERATED_BY[salida])
    with open(actual, "r", encoding="utf-8") as f:
        version = json.load(f).get("version")
    if not version:
        raise ValueError(f"{_relative(actual)} no indica la versión publicada (clave 'version').")
    metadata_path = _require(models_dir / salida / str(version) / "metadata.json",
                             f"metadata del modelo {salida.upper()} {version}", GENERATED_BY[salida])
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return {"modelo": f"{salida}/{version}", "datos_sha256": metadata.get("datos_sha256", "no_registrado")}


def load_model_versions(config: Dict[str, Any]) -> Dict[str, Any]:
    """Versiones de los modelos publicados: {"modelo_s1", "modelo_s3", "datos_sha256", "horizonte_mob"}.

    datos_sha256 sale del metadata de S3 (el modelo de riesgo, que es el que usan C1, C2 y C4).

    Lanza:
        FileNotFoundError si falta actual.json o metadata.json de S1 o de S3 (Fase 2).
    """
    s1 = _model_version(config, "s1")
    s3 = _model_version(config, "s3")
    return {"modelo_s1": s1["modelo"], "modelo_s3": s3["modelo"], "datos_sha256": s3["datos_sha256"],
            "horizonte_mob": int(config.get("horizon_mob", catalog.HORIZONTE_MOB))}


# ===== Tablas de las Fases 2 y 3 =====
def _read_processed(config: Dict[str, Any], filename: str, what: str, columns: Iterable[str]) -> pd.DataFrame:
    """Lee un CSV de data/processed/ con las claves del perfil como texto y revisa sus columnas."""
    path = _require(get_path(config, "processed_dir") / filename, what, GENERATED_BY[filename])
    text_columns = {c: str for c in catalog.PERFIL_CLAVES + ["variable", "valor", "estado", "motivo",
                                                             "nivel_riesgo", "confianza"]}
    df = pd.read_csv(path, encoding="utf-8", dtype=text_columns, keep_default_na=False, na_values=[""])
    _require_columns(df, columns, path)
    return df


def load_profile_predictions(config: Dict[str, Any]) -> pd.DataFrame:
    """Predicciones de S3 por perfil, ya con las reglas de consistencia (insumo de C1).

    Archivo: data/processed/s3_predicciones_perfiles.csv. Una fila por perfil con las seis
    claves del perfil (estrategia, segmento_estrategia, producto, canal, rango_edad,
    rango_score), opcionalmente mes_booking, y: estado ("ok" o "no_evaluable"), motivo,
    tasa_s3 (fracción), nivel_riesgo, confianza, cuentas_maduras_similares y linea_promedio_s1.
    """
    columns = catalog.PERFIL_CLAVES + ["estado", "tasa_s3", "nivel_riesgo", "confianza", "cuentas_maduras_similares"]
    return _read_processed(config, PROFILE_PREDICTIONS_FILE, "predicciones de S3 por perfil", columns)


def load_profile_shap(config: Dict[str, Any]) -> pd.DataFrame:
    """Contribuciones SHAP de S3 por perfil (insumo de C1).

    Archivo: data/processed/shap_s3_perfiles.csv. Una fila por perfil y variable original:
    las seis claves del perfil (y opcionalmente mes_booking), variable (clave de
    catalog.VARIABLES_ENTRADA), valor y contribucion (SHAP en escala logit, ya sumado
    sobre las columnas one-hot).
    """
    columns = catalog.PERFIL_CLAVES + ["variable", "valor", "contribucion"]
    return _read_processed(config, PROFILE_SHAP_FILE, "SHAP de S3 por perfil", columns)


def load_shap_importance(config: Dict[str, Any]) -> pd.DataFrame:
    """Importancia global de S3 por variable original (insumo de C2).

    Archivo: data/processed/shap_s3_importancia.csv con columnas variable e importancia
    (media del valor absoluto de SHAP), una fila por variable original del modelo.
    """
    return _read_processed(config, SHAP_IMPORTANCE_FILE, "importancia global SHAP de S3", ["variable", "importancia"])


def load_shap_by_value(config: Dict[str, Any]) -> pd.DataFrame:
    """SHAP medio de S3 por variable y valor (insumo de C2).

    Archivo: data/processed/shap_s3_por_valor.csv con columnas variable, valor y shap_medio
    (media ponderada de la contribución SHAP de las filas con ese valor).
    """
    return _read_processed(config, SHAP_BY_VALUE_FILE, "SHAP medio de S3 por valor",
                           ["variable", "valor", "shap_medio"])


def load_s4_results(config: Dict[str, Any]) -> pd.DataFrame:
    """Resultados de S4 por perfil compartido (insumo de C4).

    Archivo: data/processed/s4_por_perfil.csv. Una fila por (producto, canal, rango_edad)
    con: diferencia_observada, intervalo_inferior, intervalo_superior, nivel_intervalo,
    diferencia_predicha (todas DARIA 1.6 − r.Reca champ, como fracción), tasa_observada_champ,
    tasa_observada_daria, tasa_predicha_champ, tasa_predicha_daria, cuentas_ventana y,
    opcionalmente, estado ("ok" o "no_evaluable") y motivo.
    """
    columns = catalog.PERFIL_CLAVES_COMPARTIDAS + [
        "diferencia_observada", "intervalo_inferior", "intervalo_superior", "nivel_intervalo",
        "diferencia_predicha", "tasa_observada_champ", "tasa_observada_daria", "tasa_predicha_champ",
        "tasa_predicha_daria", "cuentas_ventana"]
    return _read_processed(config, S4_FILE, "resultados de S4 por perfil", columns)


def find_profile_rows(df: pd.DataFrame, perfil: Dict[str, Any], keys: Iterable[str]) -> pd.DataFrame:
    """Filas de df que coinciden con el perfil en las claves dadas.

    Si df tiene la columna mes_booking y el perfil trae vintage, también filtra por el mes
    de booking derivado de la vintage.
    """
    mask = pd.Series(True, index=df.index)
    for key in keys:
        mask &= df[key].astype(str).str.strip() == str(catalog.normalize_value(perfil.get(key)))
    vintage = perfil.get("vintage")
    if "mes_booking" in df.columns and catalog.is_valid_vintage(vintage):
        mask &= pd.to_numeric(df["mes_booking"], errors="coerce") == catalog.booking_month(vintage)
    return df[mask]


def first_row(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Primera fila como diccionario (NaN -> None), o None si df está vacío."""
    if df.empty:
        return None
    row = df.iloc[0].to_dict()
    return {k: (None if (isinstance(v, float) and pd.isna(v)) else v) for k, v in row.items()}
