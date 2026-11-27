"""Validación de archivos que sube el usuario a la API (CSV de perfiles e histórico).

Qué contiene:
    - read_csv_bytes: lee los bytes de un archivo subido (tamaño, UTF-8, formato CSV).
    - validate_profiles: revisa un CSV de perfiles para predecir (claves en español del perfil).
    - validate_history: revisa un CSV histórico con el esquema del diccionario. **Delega las
      reglas en src/data/validation.py** (contrato de datos de Luis, fuente única de las reglas)
      y solo traduce su reporte al formato de hallazgos de la API.
    - has_blocking y findings_to_frame: utilidades para decidir y mostrar el reporte.

Cada problema encontrado es un *hallazgo* (dict) con:
    regla      identificador corto de la regla (por ejemplo "fuera_de_catalogo").
    severidad  "bloqueante" (impide usar el archivo) o "aviso" (se informa y se sigue).
    fila       número de fila del CSV tal como lo ve el usuario: la 1 es el encabezado, así que
               la primera fila de datos es la 2. None si el hallazgo es de todo el archivo.
    columna    nombre de la columna tal como viene en el archivo, o None.
    que_fallo  qué está mal, en español claro para personal no técnico.
    que_hacer  qué hacer para corregirlo.

Decisiones documentadas:
    - Todo se lee como texto (dtype=str, keep_default_na=False) y aquí se convierte a número.
    - Se quitan espacios al inicio y al final de encabezados y valores (str.strip), igual que el
      cargador de la Fase 1, porque el diccionario trae valores de catálogo con espacio al final.
    - Las filas totalmente vacías de perfiles se descartan con un aviso.
"""

import csv
import io
import re
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypedDict

import numpy as np
import pandas as pd

from src.data import catalog as cat
from src.data import profiles as catalog
from src.data import validation as contract
from src.data.dictionary import column_map, read_dictionary
from src.data.load import ColumnFormatError, standardize_columns, strip_text_dimensions
from src.utils import get_path, load_config

# ===== Constantes =====
BLOQUEANTE = "bloqueante"
AVISO = "aviso"
MAX_FILAS_POR_REGLA = 20
MAX_MB_DEFAULT = 50
TOL_ABS = 0.05
TOL_REL = 1e-9
# Fila del CSV de la primera fila de datos: la fila 1 es el encabezado.
PRIMERA_FILA_DATOS = 2
# Separador interno para comparar pares de valores como un solo texto (no aparece en los catálogos).
_SEP = "\x1f"

FINDING_COLUMNS = ["regla", "severidad", "fila", "columna", "que_fallo", "que_hacer"]

# Perfiles: columnas obligatorias (claves del perfil) y opcionales.
PROFILE_REQUIRED: List[str] = list(catalog.PERFIL_CLAVES)
PROFILE_OPTIONAL: List[str] = ["id_perfil", "vintage", "cuentas_planeadas"]
# Encabezados con nombre real del diccionario que se aceptan en el CSV de perfiles -> clave en español.
PROFILE_REAL_TO_KEY: Dict[str, str] = {**{v: k for k, v in catalog.PERFIL_A_COLUMNA.items()}, "VINTAGE": "vintage"}

# Histórico: columnas de dimensión (nombre real) y llave única de 8 columnas (CLAUDE.md §5).
HISTORY_DIMENSIONS: List[str] = [catalog.PERFIL_A_COLUMNA[k] for k in catalog.PERFIL_CLAVES]
HISTORY_KEY: List[str] = ["VINTAGE"] + HISTORY_DIMENSIONS + ["MOB"]
# Columnas acumuladas que no deberían bajar al subir el MOB dentro de una cohorte (CLAUDE.md §5).
HISTORY_CUMULATIVE: List[str] = ["OVER30ACCTS", "REVENUE"]


class Finding(TypedDict):
    """Un hallazgo de validación (ver el docstring del módulo)."""

    regla: str
    severidad: str
    fila: Optional[int]
    columna: Optional[str]
    que_fallo: str
    que_hacer: str


# ===== Utilidades de hallazgos =====
def _finding(regla: str, severidad: str, que_fallo: str, que_hacer: str,
             fila: Optional[int] = None, columna: Optional[str] = None) -> Finding:
    """Construye un hallazgo con las seis claves del reporte."""
    return {"regla": regla, "severidad": severidad, "fila": fila, "columna": columna,
            "que_fallo": que_fallo, "que_hacer": que_hacer}


def _row_findings(mask: np.ndarray, regla: str, severidad: str, columna: Optional[str],
                  describe: Callable[[int], str], que_hacer: str, max_rows: int) -> List[Finding]:
    """Hallazgos por fila de una regla, agrupados.

    Parámetros:
        mask: arreglo booleano por posición de fila; True donde la regla falla.
        describe: función posición -> texto de "que_fallo" (solo se llama para las filas mostradas,
            así el costo no crece con el tamaño del archivo).
        max_rows: cuántas filas se reportan una por una como máximo.

    Devuelve:
        Hasta max_rows hallazgos con su fila, más un hallazgo resumen (fila = None) si hubo más.
    """
    positions = np.flatnonzero(mask)
    out = [_finding(regla, severidad, describe(int(p)), que_hacer, fila=int(p) + PRIMERA_FILA_DATOS, columna=columna)
           for p in positions[:max_rows]]
    if len(positions) > max_rows:
        where = f" en la columna '{columna}'" if columna else ""
        out.append(_finding(regla, severidad,
                            f"En total, {len(positions):,} filas no cumplen esta regla{where}; "
                            f"arriba se muestran solo las primeras {max_rows}.",
                            que_hacer, columna=columna))
    return out


def _show(value: object, limit: int = 60) -> str:
    """Valor de una celda entre comillas para mostrarlo en un mensaje, recortado si es muy largo."""
    text = str(value)
    return f"'{text[:limit]}…'" if len(text) > limit else f"'{text}'"


def _fmt_number(value: float) -> str:
    """Número legible: entero sin decimales o con hasta 2 decimales, con separador de miles."""
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


def has_blocking(hallazgos: Sequence[Finding]) -> bool:
    """True si algún hallazgo es bloqueante."""
    return any(h["severidad"] == BLOQUEANTE for h in hallazgos)


def findings_to_frame(hallazgos: Sequence[Finding]) -> pd.DataFrame:
    """Convierte la lista de hallazgos en una tabla (columnas regla, severidad, fila, columna,
    que_fallo, que_hacer); la fila queda como entero nullable (Int64)."""
    frame = pd.DataFrame(list(hallazgos), columns=FINDING_COLUMNS)
    frame["fila"] = frame["fila"].astype("Int64")
    return frame


# ===== Lectura del archivo =====
def read_csv_bytes(data: bytes, max_mb: int = MAX_MB_DEFAULT) -> Tuple[Optional[pd.DataFrame], List[Finding]]:
    """Lee un CSV subido como bytes, todo como texto.

    Revisa en orden: tamaño (1 MB = 1024 × 1024 bytes), codificación UTF-8 (acepta BOM), que no
    esté vacío, encabezados repetidos y que pandas pueda leerlo como CSV separado por comas.
    Las líneas vacías al final del archivo se ignoran.

    Parámetros:
        data: contenido del archivo.
        max_mb: tamaño máximo admitido en MB.

    Devuelve:
        (DataFrame con todas las columnas como texto, hallazgos). El DataFrame es None si hubo un
        hallazgo bloqueante.
    """
    if len(data) > max_mb * 1024 * 1024:
        size_mb = len(data) / (1024 * 1024)
        return None, [_finding("tamano_archivo", BLOQUEANTE,
                               f"El archivo pesa {size_mb:,.1f} MB y el máximo admitido es {max_mb} MB.",
                               "Divide el archivo en partes más pequeñas o quita filas que no necesites.")]
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        line = data[:error.start].count(b"\n") + 1
        return None, [_finding("codificacion", BLOQUEANTE,
                               f"El archivo no está en UTF-8: hay un carácter que no se puede leer en la línea {line}.",
                               "Guarda el archivo como 'CSV UTF-8 (delimitado por comas)' y vuelve a subirlo.",
                               fila=line)]
    if not text.strip():
        return None, [_finding("archivo_vacio", BLOQUEANTE, "El archivo está vacío.",
                               "Sube un CSV con una fila de encabezados y al menos una fila de datos.")]

    try:
        header = [name.strip() for name in next(csv.reader(io.StringIO(text)))]
    except csv.Error as error:
        return None, [_finding("formato_csv", BLOQUEANTE, f"No se pudo leer el encabezado del CSV ({error}).",
                               "Revisa que el archivo sea un CSV separado por comas.", fila=1)]
    repeated = sorted({name for name in header if name and header.count(name) > 1})
    if repeated:
        return None, [_finding("columna_repetida", BLOQUEANTE, f"La columna '{name}' aparece más de una vez en el encabezado.",
                               "Deja una sola columna con ese nombre.", fila=1, columna=name) for name in repeated]

    extra_columns = ("Revisa que todas las filas tengan el mismo número de columnas separadas por comas "
                     "y que los textos con comas estén entre comillas.")
    try:
        # skip_blank_lines=False conserva las líneas vacías como filas para no recorrer la numeración.
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, skip_blank_lines=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as error:
        match = re.search(r"line (\d+)", str(error))
        line = int(match.group(1)) if match else None
        where = f" en la línea {line}" if line else ""
        return None, [_finding("formato_csv", BLOQUEANTE,
                               f"El archivo no se pudo leer como CSV{where}: alguna fila tiene más columnas que el encabezado.",
                               extra_columns, fila=line)]
    if not isinstance(df.index, pd.RangeIndex):
        # pandas usa la primera columna como índice cuando la primera fila de datos trae una columna de más.
        return None, [_finding("formato_csv", BLOQUEANTE,
                               "El archivo no se pudo leer como CSV: la fila 2 tiene más columnas que el encabezado.",
                               extra_columns, fila=2)]
    if df.shape[1] == 1 and ";" in str(df.columns[0]):
        return None, [_finding("formato_csv", BLOQUEANTE, "El archivo parece estar separado por punto y coma (;), no por comas.",
                               "Guarda el archivo como 'CSV UTF-8 (delimitado por comas)' y vuelve a subirlo.", fila=1)]

    # Filas más cortas que el encabezado quedan con NaN: se tratan como celdas vacías.
    df = df.fillna("")
    blank = (df == "").all(axis=1).to_numpy()
    # Quita solo las filas vacías del final (por ejemplo, saltos de línea extra al cerrar el archivo).
    last = len(df) - int(np.argmax(~blank[::-1])) if (~blank).any() else 0
    df = df.iloc[:last]
    if df.empty:
        return None, [_finding("archivo_sin_filas", BLOQUEANTE, "El archivo solo tiene encabezados, no trae filas de datos.",
                               "Agrega al menos una fila de datos debajo del encabezado.")]
    return df, []


# ===== Utilidades de columnas y valores =====
def _clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """Copia con encabezados y valores como texto sin espacios al inicio ni al final; vacío si faltaba."""
    out = df.reset_index(drop=True).copy()
    out.columns = [str(c).strip() for c in out.columns]
    for col in out.columns:
        out[col] = out[col].fillna("").astype(str).str.strip()
    return out


def _map_headers(columns: Sequence[str], mapping: Dict[str, str], que_hacer_undeclared: str
                 ) -> Tuple[Dict[str, str], List[str], List[Finding]]:
    """Asigna cada encabezado a su nombre interno.

    Parámetros:
        columns: encabezados del archivo (ya sin espacios).
        mapping: encabezado aceptado -> nombre interno.

    Devuelve:
        (nombre interno -> encabezado original, columnas descartadas, hallazgos). Los hallazgos son
        un aviso por columna no declarada y un bloqueante si dos encabezados significan lo mismo.
    """
    found: Dict[str, str] = {}
    dropped: List[str] = []
    findings: List[Finding] = []
    for col in columns:
        internal = mapping.get(col)
        if internal is None:
            dropped.append(col)
            findings.append(_finding("columna_no_declarada", AVISO,
                                     f"La columna '{col}' no está declarada y se descartó.",
                                     que_hacer_undeclared, columna=col))
        elif internal in found:
            findings.append(_finding("columna_repetida", BLOQUEANTE,
                                     f"Las columnas '{found[internal]}' y '{col}' son la misma variable ({internal}).",
                                     "Deja solo una de las dos columnas.", fila=1, columna=col))
        else:
            found[internal] = col
    return found, dropped, findings


def _blank_rows(work: pd.DataFrame, max_rows: int) -> Tuple[np.ndarray, List[Finding]]:
    """Detecta filas en las que todas las celdas están vacías; se descartan con un aviso.

    Devuelve:
        (máscara de filas activas, hallazgos).
    """
    blank = (work == "").all(axis=1).to_numpy() if work.shape[1] else np.zeros(len(work), dtype=bool)
    findings = _row_findings(blank, "fila_vacia", AVISO, None, lambda p: "La fila está vacía y se descartó.",
                             "Si la fila no debía estar vacía, llénala; si sobra, bórrala.", max_rows)
    return ~blank, findings


def _parse_number(values: pd.Series) -> np.ndarray:
    """Convierte texto a número (float64); NaN si está vacío, no es numérico o es infinito."""
    num = pd.to_numeric(values, errors="coerce").to_numpy(dtype="float64")
    num[~np.isfinite(num)] = np.nan
    return num


def _is_integer(num: np.ndarray) -> np.ndarray:
    """True donde el número es finito, entero y representable sin pérdida (|x| < 2^53)."""
    with np.errstate(invalid="ignore"):
        return np.isfinite(num) & (num == np.floor(num)) & (np.abs(num) < 2 ** 53)


def _differs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """True donde a y b difieren más que la tolerancia; False si alguno es NaN.

    Fórmula: |a − b| > TOL_ABS + TOL_REL × max(|a|, |b|), con a = valor reportado y b = valor esperado.
    """
    with np.errstate(invalid="ignore"):
        return np.abs(a - b) > TOL_ABS + TOL_REL * np.maximum(np.abs(a), np.abs(b))


# ===== Reglas compartidas entre perfiles e histórico =====
def _check_dimensions(work: pd.DataFrame, cols: Dict[str, str], shown: Dict[str, str], active: np.ndarray,
                      required: bool, max_rows: int) -> Tuple[List[Finding], Dict[str, np.ndarray]]:
    """Faltantes, catálogo y familia de las seis dimensiones del perfil.

    Parámetros:
        cols: clave del perfil (estrategia, segmento_estrategia, …) -> columna en `work`.
        shown: columna en `work` -> encabezado como lo escribió el usuario (para los mensajes).
        active: filas que se revisan (las vacías no).
        required: True si una celda vacía es falla bloqueante.

    Devuelve:
        (hallazgos, clave -> máscara de filas con valor válido en su catálogo).
    """
    findings: List[Finding] = []
    valid: Dict[str, np.ndarray] = {}
    for key, col in cols.items():
        values = work[col]
        name = shown[col]
        blank = active & (values == "").to_numpy()
        in_catalog = values.isin(catalog.values_for(key)).to_numpy()
        if required:
            findings += _row_findings(blank, "valor_faltante", BLOQUEANTE, name,
                                      lambda p, name=name: f"La celda de '{name}' está vacía.",
                                      "Escribe un valor del catálogo en esa celda.", max_rows)
        bad = active & ~blank & ~in_catalog
        findings += _row_findings(bad, "fuera_de_catalogo", BLOQUEANTE, name,
                                  lambda p, values=values, name=name: f"El valor {_show(values.iat[p])} de '{name}' no está en el catálogo.",
                                  f"Usa uno de estos valores: {', '.join(catalog.values_for(key))}.", max_rows)
        valid[key] = active & in_catalog

    # Segmento y score deben pertenecer a la familia (Recalibration o DARIA) de la estrategia.
    strategy = work[cols["estrategia"]]
    family = strategy.map(catalog.ESTRATEGIAS).fillna("")
    for key, by_family in (("segmento_estrategia", catalog.SEGMENTOS), ("rango_score", catalog.SCORES)):
        values = work[cols[key]]
        name = shown[cols[key]]
        allowed = [f"{fam}{_SEP}{v}" for fam, vals in by_family.items() for v in vals]
        bad = valid["estrategia"] & valid[key] & ~(family + _SEP + values).isin(allowed).to_numpy()
        findings += _row_findings(
            bad, "familia_estrategia", BLOQUEANTE, name,
            lambda p, values=values, name=name: (f"El valor {_show(values.iat[p])} de '{name}' no corresponde a la familia "
                                                 f"{family.iat[p]} de la estrategia {_show(strategy.iat[p])}."),
            "; ".join(f"Para {fam} usa uno de: {', '.join(vals)}" for fam, vals in by_family.items()) + ".", max_rows)
        valid[key] = valid[key] & ~bad
    return findings, valid


def _check_strategy_vintage(vintage: np.ndarray, strategy: pd.Series, ok_vintage: np.ndarray, ok_strategy: np.ndarray,
                            column: str, max_rows: int) -> List[Finding]:
    """Estrategia que no corresponde a su vintage según catalog.ESTRATEGIA_POR_VINTAGE."""
    allowed = [f"{v}{_SEP}{s}" for v in catalog.vintages() for s in catalog.strategies_for_vintage(v)]
    vintage_text = pd.Series(np.where(ok_vintage, np.nan_to_num(vintage), 0).astype("int64"), index=strategy.index).astype(str)
    bad = ok_vintage & ok_strategy & ~(vintage_text + _SEP + strategy).isin(allowed).to_numpy()

    def describe(p: int) -> str:
        v = int(vintage[p])
        return (f"La estrategia {_show(strategy.iat[p])} no corresponde a la vintage {v}; para esa vintage "
                f"las estrategias posibles son: {', '.join(catalog.strategies_for_vintage(v))}.")

    return _row_findings(bad, "estrategia_vintage", BLOQUEANTE, column, describe,
                         "Corrige la estrategia o la vintage para que coincidan con el calendario de estrategias.", max_rows)


# ===== Perfiles para predecir =====
def validate_profiles(df: pd.DataFrame, max_rows: int = MAX_FILAS_POR_REGLA
                      ) -> Tuple[Optional[pd.DataFrame], List[Finding], List[str]]:
    """Valida un CSV de perfiles para predecir.

    Columnas obligatorias: estrategia, segmento_estrategia, producto, canal, rango_edad, rango_score;
    opcionales: id_perfil, vintage, cuentas_planeadas. Como encabezado se aceptan también los nombres
    reales del diccionario (STRATEGY, …, SCORE_TAG, VINTAGE), que se renombran a la clave en español.

    Parámetros:
        df: tabla leída como texto (por ejemplo con read_csv_bytes).
        max_rows: filas que se reportan una por una por cada regla y columna.

    Devuelve:
        (tabla limpia o None si hay bloqueantes, hallazgos, columnas descartadas). La tabla limpia
        tiene id_perfil (texto; si no venía se genera P0001, P0002, …), las seis claves como texto,
        y vintage y cuentas_planeadas como Int64 (nulos si no venían).
    """
    work = _clean_text(df)
    mapping = {**{c: c for c in PROFILE_REQUIRED + PROFILE_OPTIONAL}, **PROFILE_REAL_TO_KEY}
    found, dropped, findings = _map_headers(
        list(work.columns), mapping,
        f"Las columnas admitidas son: {', '.join(PROFILE_REQUIRED + PROFILE_OPTIONAL)}. Si la necesitas, renómbrala.")
    for key in PROFILE_REQUIRED:
        if key not in found:
            real = catalog.PERFIL_A_COLUMNA[key]
            findings.append(_finding("columna_faltante", BLOQUEANTE, f"Falta la columna obligatoria '{key}'.",
                                     f"Agrega la columna '{key}' (también se acepta '{real}').", fila=1, columna=key))
    if has_blocking(findings):
        return None, findings, dropped

    # work queda con las claves en español; shown recupera el encabezado original para los mensajes.
    work = work[list(found.values())].rename(columns={orig: key for key, orig in found.items()})
    shown = {key: orig for key, orig in found.items()}
    active, blank_findings = _blank_rows(work, max_rows)
    findings += blank_findings

    dim_findings, valid = _check_dimensions(work, {k: k for k in PROFILE_REQUIRED}, shown, active, True, max_rows)
    findings += dim_findings
    n = len(work)

    # Vintage opcional: entero AAAAMM dentro del rango de los datos y coherente con la estrategia.
    vintage = np.full(n, np.nan)
    if "vintage" in work:
        raw = work["vintage"]
        vintage = _parse_number(raw)
        given = active & (raw != "").to_numpy()
        ok_vintage = given & _is_integer(vintage) & np.isin(vintage, catalog.vintages())
        findings += _row_findings(
            given & ~ok_vintage, "vintage_invalida", BLOQUEANTE, shown["vintage"],
            lambda p: f"La vintage {_show(raw.iat[p])} no es un mes válido entre {catalog.VINTAGE_MIN} y {catalog.VINTAGE_MAX}.",
            f"Escribe la vintage como entero AAAAMM (por ejemplo 202512), entre {catalog.VINTAGE_MIN} y "
            f"{catalog.VINTAGE_MAX}, o deja la celda vacía.", max_rows)
        findings += _check_strategy_vintage(vintage, work["estrategia"], ok_vintage, valid["estrategia"],
                                            shown["estrategia"], max_rows)
        vintage = np.where(ok_vintage, vintage, np.nan)

    # Cuentas planeadas opcionales: entero mayor o igual a 0.
    accounts = np.full(n, np.nan)
    if "cuentas_planeadas" in work:
        raw_acc = work["cuentas_planeadas"]
        accounts = _parse_number(raw_acc)
        given = active & (raw_acc != "").to_numpy()
        with np.errstate(invalid="ignore"):
            ok_acc = given & _is_integer(accounts) & (accounts >= 0)
        findings += _row_findings(
            given & ~ok_acc, "cuentas_planeadas_invalida", BLOQUEANTE, shown["cuentas_planeadas"],
            lambda p: f"Las cuentas planeadas {_show(raw_acc.iat[p])} no son un número entero mayor o igual a 0.",
            "Escribe un número entero sin decimales ni separadores (por ejemplo 1500), o deja la celda vacía.", max_rows)
        accounts = np.where(ok_acc, accounts, np.nan)

    # Identificador opcional: si la columna viene, cada fila necesita uno y no se puede repetir.
    ids = None
    if "id_perfil" in work and (work.loc[active, "id_perfil"] != "").any():
        ids = work["id_perfil"]
        blank_id = active & (ids == "").to_numpy()
        findings += _row_findings(blank_id, "valor_faltante", BLOQUEANTE, shown["id_perfil"],
                                  lambda p: "La celda de 'id_perfil' está vacía.",
                                  "Escribe un identificador en cada fila, o quita la columna para que se generen solos.",
                                  max_rows)
        considered = active & ~blank_id
        repeated = considered & ids.where(considered).duplicated(keep=False).to_numpy()
        positions_by_id = pd.Series(np.flatnonzero(repeated)).groupby(ids.to_numpy()[repeated]).agg(list) if repeated.any() else {}

        def describe_id(p: int) -> str:
            rows = ", ".join(str(q + PRIMERA_FILA_DATOS) for q in positions_by_id[ids.iat[p]] if q != p)
            return f"El identificador {_show(ids.iat[p])} se repite; también aparece en la(s) fila(s) {rows}."

        findings += _row_findings(repeated, "id_perfil_repetido", BLOQUEANTE, shown["id_perfil"], describe_id,
                                  "Usa un identificador distinto en cada fila.", max_rows)

    if has_blocking(findings):
        return None, findings, dropped

    clean = work.loc[active, PROFILE_REQUIRED].reset_index(drop=True)
    width = max(4, len(str(len(clean))))
    id_values = ids[active].to_numpy() if ids is not None else [f"P{i:0{width}d}" for i in range(1, len(clean) + 1)]
    clean.insert(0, "id_perfil", id_values)
    clean["vintage"] = pd.array(vintage[active], dtype="Float64").astype("Int64")
    clean["cuentas_planeadas"] = pd.array(accounts[active], dtype="Float64").astype("Int64")
    return clean, findings, dropped


# ===== Histórico con el esquema del diccionario =====
@lru_cache(maxsize=1)


def _alias_map() -> Dict[str, str]:
    """Mapa alias dummiN -> nombre real, leído del diccionario (ruta de configs/config.json)."""
    return column_map(read_dictionary(get_path(load_config(), "dictionary")))


def detect_column_naming(columns: Sequence[str]) -> str:
    """'nombres reales' o 'alias dummiN' según el encabezado (src/data/load.py); 'ninguno' si no se reconoce."""
    try:
        return standardize_columns(list(columns), _alias_map())[1]["formato"]
    except ColumnFormatError:
        return "ninguno"


def _contract_findings(report: pd.DataFrame) -> List[Finding]:
    """Traduce el reporte de src/data/validation.validate (una fila por regla) a hallazgos.

    Por regla con filas afectadas, un hallazgo cuya fila es el primer ejemplo y cuyo texto dice
    cuántas filas falló y cuáles (hasta 10 ejemplos, como el reporte de la Fase 1).
    """
    findings: List[Finding] = []
    for r in report[report["filas_afectadas"] > 0].itertuples():
        examples = [int(x) for x in str(r.ejemplo_filas).split(",") if x.strip().isdigit()]
        detail = f" ({r.filas_afectadas:,} filas" + (f"; por ejemplo: {r.ejemplo_filas}" if examples else "") + ")"
        findings.append(_finding(r.regla, BLOQUEANTE if r.severidad == contract.BLOCKING else AVISO,
                                 r.que_fallo + (detail if examples else ""), r.que_hacer,
                                 fila=examples[0] if examples else None))
    return findings


def validate_history(df: pd.DataFrame, max_rows: int = MAX_FILAS_POR_REGLA
                     ) -> Tuple[Optional[pd.DataFrame], List[Finding], List[str]]:
    """Valida un CSV histórico con el esquema del diccionario, con las reglas de la Fase 1.

    Cómo: reconoce el encabezado (nombres reales o alias dummiN) con
    src/data/load.standardize_columns, descarta las columnas no declaradas, quita espacios a las
    dimensiones, convierte las columnas numéricas y aplica src/data/validation.validate.

    Parámetros:
        df: tabla leída como texto (por ejemplo con read_csv_bytes).
        max_rows: se conserva por compatibilidad; el reporte de la Fase 1 lista hasta 10 filas.

    Devuelve:
        (tabla limpia o None si hay bloqueantes, hallazgos, columnas descartadas). La tabla limpia
        tiene los nombres reales, dimensiones como texto y columnas numéricas como número.
    """
    try:
        renames, info = standardize_columns(list(df.columns), _alias_map())
    except ColumnFormatError as exc:
        return None, [_finding("encabezado", BLOQUEANTE, str(exc),
                               "Usa el encabezado del diccionario (nombres reales o alias dummiN, sin mezclar).")], []
    dropped = list(info["no_declaradas"])
    work = df[list(renames)].rename(columns=renames).copy()
    strip_text_dimensions(work)
    non_numeric: List[Finding] = []
    for col in cat.NUMERIC_COLUMNS:
        if col in work.columns:
            text = work[col].astype(str).str.strip()
            values = pd.to_numeric(text.str.replace(",", "", regex=False), errors="coerce")
            bad = values.isna() & (text != "")
            if bad.any():
                non_numeric += _row_findings(bad.to_numpy(), "valor_no_numerico", BLOQUEANTE, col,
                                             lambda pos, c=col: f"El valor de {c} ({_show(df.iloc[pos][[k for k, v in renames.items() if v == c][0]])}) no es un número.",
                                             "Escribe solo números, sin texto.",
                                             max_rows)
            work[col] = values
    for col in cat.TEXT_DIMENSIONS:
        if col in work.columns:
            work[col] = work[col].replace("", np.nan)
    findings = non_numeric + _contract_findings(contract.validate(work))
    if dropped:
        findings.append(_finding("columna_no_declarada", AVISO,
                                 f"Columnas que no están en el diccionario: {', '.join(dropped)}.",
                                 "Se descartaron; si son necesarias, pide que se declaren en el diccionario."))
        findings = [f for f in findings if not (f["regla"] == "columna_no_declarada" and f["fila"] is None
                                                and "Se descartan al cargar" in f["que_hacer"])]
    if has_blocking(findings):
        return None, findings, dropped
    for col in ("VINTAGE", "MOB"):
        work[col] = work[col].astype("int64")
    return work[[c for c in cat.ALL_COLUMNS if c in work.columns]], findings, dropped
