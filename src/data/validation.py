"""Validación de archivos CSV de entrada: perfiles para predecir y datos históricos.

Qué contiene:
    - read_csv_bytes: lee los bytes de un archivo subido (tamaño, UTF-8, formato CSV).
    - validate_profiles: revisa un CSV de perfiles para predecir (claves en español del perfil).
    - validate_history: revisa un CSV histórico con el esquema del diccionario
      (reglas de CLAUDE.md §5, "Reglas de validación").
    - has_blocking y findings_to_frame: utilidades para decidir y mostrar el reporte.

Cada problema encontrado es un *hallazgo* (dict) con:
    regla      identificador corto de la regla (por ejemplo "fuera_de_catalogo").
    severidad  "bloqueante" (impide usar el archivo) o "aviso" (se informa y se sigue).
    fila       número de fila del CSV tal como lo ve el usuario: la 1 es el encabezado, así que
               la primera fila de datos es la 2. None si el hallazgo es de todo el archivo.
    columna    nombre de la columna tal como viene en el archivo, o None.
    que_fallo  qué está mal, en español claro para personal no técnico.
    que_hacer  qué hacer para corregirlo.

Por qué se agrupan los hallazgos:
    En un archivo de un millón de filas una misma falla puede repetirse miles de veces. Por cada
    regla (y columna) se reportan hasta `max_rows` filas y, si hay más, un hallazgo resumen con
    el total (fila = None), para que el reporte siga siendo legible.

Decisiones documentadas:
    - Todo se lee como texto (dtype=str, keep_default_na=False) y aquí se convierte a número, para
      poder decir exactamente qué celda no es numérica.
    - Se quitan espacios al inicio y al final de encabezados y valores (str.strip), igual que
      catalog.normalize_value, porque el diccionario trae valores de catálogo con espacio al final.
    - Las filas totalmente vacías se descartan con un aviso (no cuentan como faltantes).
    - Tolerancia de las igualdades contables (NCL y gastos totales): |a − b| ≤ TOL_ABS + TOL_REL × max(|a|, |b|).
      TOL_ABS = 0.05 cubre el redondeo a centavos de cada sumando (hasta 4 términos × 0.005 = 0.02,
      con margen); TOL_REL = 1e-9 absorbe el error de punto flotante en montos muy grandes.
    - Los números de fila suponen una fila del CSV por línea del archivo; un valor entre comillas
      con saltos de línea dentro recorrería la numeración de las filas siguientes.
"""

import csv
import io
import re
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypedDict

import numpy as np
import pandas as pd

from src.data import catalog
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
def _dictionary_spec() -> Tuple[Tuple[str, ...], Tuple[Tuple[str, str], ...], Tuple[Tuple[str, float, float], ...]]:
    """Lee el diccionario: nombres reales en orden, pares (alias, real) y rangos (real, mínimo, máximo).

    Se devuelven tuplas (inmutables) porque el resultado se guarda en caché y se comparte.
    """
    dic = pd.read_csv(get_path(load_config(), "dictionary"), encoding="utf-8")
    alias_col = dic.columns[0]  # primera columna sin nombre: alias dummiN (vacío para MOB)
    reals = tuple(str(v).strip() for v in dic["Variable"])
    aliases = tuple((str(a).strip(), str(r).strip()) for a, r in zip(dic[alias_col], dic["Variable"]) if pd.notna(a))
    low = pd.to_numeric(dic["Valor Mínimo"], errors="coerce")
    high = pd.to_numeric(dic["Valor Máximo"], errors="coerce")
    ranges = tuple((str(r).strip(), float(lo), float(hi)) for r, lo, hi in zip(dic["Variable"], low, high)
                   if pd.notna(lo) and pd.notna(hi))
    return reals, aliases, ranges


def detect_column_naming(columns: Sequence[str]) -> str:
    """Qué nombres de columna trae un histórico: "reales", "alias", "mixto" o "ninguno".

    MOB no cuenta porque no tiene alias en el diccionario (se llama igual en ambos casos).
    """
    reals, aliases, _ = _dictionary_spec()
    names = {str(c).strip() for c in columns}
    n_real = len(names & (set(reals) - {"MOB"}))
    n_alias = len(names & {a for a, _ in aliases})
    if n_real and n_alias:
        return "mixto"
    return "reales" if n_real else "alias" if n_alias else "ninguno"


def validate_history(df: pd.DataFrame, max_rows: int = MAX_FILAS_POR_REGLA
                     ) -> Tuple[Optional[pd.DataFrame], List[Finding], List[str]]:
    """Valida un CSV histórico con el esquema del diccionario (reglas de CLAUDE.md §5).

    Acepta encabezados con nombres reales o con alias dummiN (MOB se llama igual en ambos) y
    renombra a los nombres reales; usa detect_column_naming para saber cuál trae el archivo.

    Bloqueantes: llave de 8 columnas repetida; columna faltante; celda vacía; categoría fuera de
    catálogo; segmento o score fuera de la familia de la estrategia; estrategia que no corresponde a
    su vintage; valor no numérico, no entero (VINTAGE, MOB) o fuera del rango del diccionario;
    vintage que no es un mes válido; MOB mayor al posible para su vintage;
    NCLAMTS ≠ GCLAMTS − RECOVERYAMTS; EXPENSES_TOTAL ≠ ACQ + VAR + FIX; EXPENSES_ACQ ≠ 0 con MOB ≠ 0.
    Avisos: OVER30ACCTS > ENRACCTS; OVER30ACCTS o REVENUE que bajan al subir el MOB dentro de una
    cohorte; columnas no declaradas (se descartan); filas vacías (se descartan).

    Parámetros:
        df: tabla leída como texto (por ejemplo con read_csv_bytes).
        max_rows: filas que se reportan una por una por cada regla y columna.

    Devuelve:
        (tabla limpia o None si hay bloqueantes, hallazgos, columnas descartadas). La tabla limpia
        tiene los nombres reales en el orden del diccionario, dimensiones como texto, VINTAGE y MOB
        como int64 y el resto como float64.
    """
    reals, aliases, ranges = _dictionary_spec()
    alias_of = {real: alias for alias, real in aliases}
    work = _clean_text(df)
    naming = detect_column_naming(work.columns)
    found, dropped, findings = _map_headers(
        list(work.columns), {**{r: r for r in reals}, **{a: r for a, r in aliases}},
        "Solo se usan las columnas del diccionario de variables (nombre real o alias dummiN).")
    if naming == "mixto":
        findings.append(_finding("encabezado_mixto", AVISO,
                                 "El encabezado mezcla nombres reales y alias dummiN; se renombraron todos a nombres reales.",
                                 "Para evitar confusiones, usa un solo tipo de nombre en todo el encabezado.", fila=1))
    for real in reals:
        if real not in found:
            also = f" (alias {alias_of[real]})" if real in alias_of else ""
            findings.append(_finding("columna_faltante", BLOQUEANTE, f"Falta la columna obligatoria '{real}'{also}.",
                                     "Agrega la columna con el nombre del diccionario.", fila=1, columna=real))
    if has_blocking(findings):
        return None, findings, dropped

    work = work[[found[r] for r in reals]].rename(columns={found[r]: r for r in reals})
    shown = {r: found[r] for r in reals}
    active, blank_findings = _blank_rows(work, max_rows)
    findings += blank_findings

    # ===== Dimensiones categóricas: faltantes, catálogo y familia =====
    dim_findings, valid = _check_dimensions(work, dict(catalog.PERFIL_A_COLUMNA), shown, active, True, max_rows)
    findings += dim_findings

    # ===== Columnas numéricas: faltante, no numérico, no entero y rango del diccionario =====
    num: Dict[str, np.ndarray] = {}
    ok: Dict[str, np.ndarray] = {}
    for col, low, high in ranges:
        raw = work[col]
        values = _parse_number(raw)
        name = shown[col]
        blank = active & (raw == "").to_numpy()
        numeric = active & ~np.isnan(values)
        findings += _row_findings(blank, "valor_faltante", BLOQUEANTE, name, lambda p, name=name: f"La celda de '{name}' está vacía.",
                                  "Escribe un número en esa celda.", max_rows)
        findings += _row_findings(active & ~blank & ~numeric, "valor_no_numerico", BLOQUEANTE, name,
                                  lambda p, raw=raw, name=name: f"El valor {_show(raw.iat[p])} de '{name}' no es un número.",
                                  "Escribe solo el número, con punto decimal y sin separadores de miles ni símbolos ($, %).",
                                  max_rows)
        good = numeric
        if col in ("VINTAGE", "MOB"):
            integer = _is_integer(values)
            findings += _row_findings(numeric & ~integer, "valor_no_entero", BLOQUEANTE, name,
                                      lambda p, raw=raw, name=name: f"El valor {_show(raw.iat[p])} de '{name}' no es un número entero.",
                                      "Escribe un número entero, sin decimales.", max_rows)
            good = numeric & integer
        with np.errstate(invalid="ignore"):
            out_of_range = good & ((values < low) | (values > high))
        findings += _row_findings(out_of_range, "fuera_de_rango", BLOQUEANTE, name,
                                  lambda p, raw=raw, name=name, low=low, high=high:
                                  f"El valor {_show(raw.iat[p])} de '{name}' está fuera del rango permitido "
                                  f"({_fmt_number(low)} a {_fmt_number(high)}).",
                                  "Revisa el valor: debe estar dentro del rango del diccionario de variables.", max_rows)
        num[col] = values
        ok[col] = good & ~out_of_range

    # VINTAGE dentro del rango numérico pero que no es un mes real (por ejemplo 202413).
    vintage, mob = num["VINTAGE"], num["MOB"]
    bad_month = ok["VINTAGE"] & ~np.isin(vintage, catalog.vintages())
    findings += _row_findings(bad_month, "vintage_invalida", BLOQUEANTE, shown["VINTAGE"],
                              lambda p: f"La vintage {int(vintage[p])} no es un mes válido (formato AAAAMM).",
                              "Escribe la vintage como AAAAMM con un mes del 01 al 12.", max_rows)
    ok["VINTAGE"] = ok["VINTAGE"] & ~bad_month

    # ===== Estrategia según vintage y MOB máximo según vintage =====
    findings += _check_strategy_vintage(vintage, work["STRATEGY"], ok["VINTAGE"], valid["estrategia"],
                                        shown["STRATEGY"], max_rows)
    max_mob = pd.Series(vintage).map({float(v): catalog.max_mob(v) for v in catalog.vintages()}).to_numpy(dtype="float64")
    with np.errstate(invalid="ignore"):
        too_late = ok["VINTAGE"] & ok["MOB"] & (mob > max_mob)
    findings += _row_findings(too_late, "mob_mayor_al_posible", BLOQUEANTE, shown["MOB"],
                              lambda p: (f"El MOB {int(mob[p])} es mayor al posible para la vintage {int(vintage[p])} "
                                         f"(máximo {int(max_mob[p])} al corte {catalog.VINTAGE_MAX})."),
                              "Revisa el MOB o la vintage de la fila.", max_rows)

    # ===== Llave única de 8 columnas =====
    key_frame = pd.DataFrame({c: (num[c] if c in ("VINTAGE", "MOB") else work[c].to_numpy()) for c in HISTORY_KEY})
    group = key_frame.groupby(HISTORY_KEY, sort=False, dropna=False).ngroup().to_numpy()
    group_active = np.where(active, group, -1)
    repeated = active & pd.Series(group_active).duplicated(keep=False).to_numpy()

    def describe_key(p: int) -> str:
        others = [str(q + PRIMERA_FILA_DATOS) for q in np.flatnonzero(group_active == group_active[p]) if q != p][:5]
        return f"La combinación de las 8 columnas de la llave ({', '.join(HISTORY_KEY)}) se repite; también aparece en la(s) fila(s) {', '.join(others)}."

    findings += _row_findings(repeated, "llave_repetida", BLOQUEANTE, None, describe_key,
                              "Deja una sola fila por combinación de vintage, estrategia, segmento, producto, canal, "
                              "edad, score y MOB (suma o elimina las filas repetidas).", max_rows)

    # ===== Igualdades contables (con tolerancia TOL_ABS + TOL_REL × max(|a|, |b|)) =====
    # NCLAMTS (pérdida neta) debe ser GCLAMTS (pérdida bruta) − RECOVERYAMTS (recuperación).
    ncl_expected = num["GCLAMTS"] - num["RECOVERYAMTS"]
    bad_ncl = active & _differs(num["NCLAMTS"], ncl_expected)
    findings += _row_findings(bad_ncl, "ncl_inconsistente", BLOQUEANTE, shown["NCLAMTS"],
                              lambda p: (f"NCLAMTS = {_fmt_number(num['NCLAMTS'][p])} no es igual a GCLAMTS − RECOVERYAMTS "
                                         f"= {_fmt_number(ncl_expected[p])}."),
                              "Corrige NCLAMTS, GCLAMTS o RECOVERYAMTS para que la pérdida neta sea la bruta menos la recuperación.",
                              max_rows)
    # EXPENSES_TOTAL debe ser EXPENSES_ACQ + EXPENSES_ECM_VAR + EXPENSES_ECM_FIX.
    total_expected = num["EXPENSES_ACQ"] + num["EXPENSES_ECM_VAR"] + num["EXPENSES_ECM_FIX"]
    bad_total = active & _differs(num["EXPENSES_TOTAL"], total_expected)
    findings += _row_findings(bad_total, "gastos_total_inconsistente", BLOQUEANTE, shown["EXPENSES_TOTAL"],
                              lambda p: (f"EXPENSES_TOTAL = {_fmt_number(num['EXPENSES_TOTAL'][p])} no es igual a "
                                         f"EXPENSES_ACQ + EXPENSES_ECM_VAR + EXPENSES_ECM_FIX = {_fmt_number(total_expected[p])}."),
                              "Corrige el gasto total o sus componentes para que el total sea la suma de los tres gastos.",
                              max_rows)
    # El gasto de adquisición solo puede ser distinto de 0 en el mes del booking (MOB = 0).
    acq = num["EXPENSES_ACQ"]
    with np.errstate(invalid="ignore"):
        bad_acq = active & ok["MOB"] & (mob != 0) & (np.abs(acq) > TOL_ABS)
    findings += _row_findings(bad_acq, "gasto_adquisicion_mob", BLOQUEANTE, shown["EXPENSES_ACQ"],
                              lambda p: f"EXPENSES_ACQ = {_fmt_number(acq[p])} con MOB {int(mob[p])}; debe ser 0 cuando el MOB no es 0.",
                              "Pon EXPENSES_ACQ en 0 en las filas con MOB distinto de 0 (el gasto de adquisición va en MOB 0).",
                              max_rows)

    # ===== Avisos =====
    over30, enr = num["OVER30ACCTS"], num["ENRACCTS"]
    with np.errstate(invalid="ignore"):
        over_enr = active & (over30 > enr)
    findings += _row_findings(over_enr, "over30_mayor_enr", AVISO, shown["OVER30ACCTS"],
                              lambda p: (f"OVER30ACCTS = {_fmt_number(over30[p])} es mayor que ENRACCTS = {_fmt_number(enr[p])} "
                                         "(OVER30ACCTS es acumulado y ENRACCTS es el saldo vigente del mes)."),
                              "No impide la carga; revísalo si no lo esperabas.", max_rows)
    findings += _cumulative_drops(work, num, ok, valid, active, shown, max_rows)

    if has_blocking(findings):
        return None, findings, dropped

    clean = pd.DataFrame(index=np.arange(int(active.sum())))
    for col in reals:
        if col in num:
            values = num[col][active]
            clean[col] = values.astype("int64") if col in ("VINTAGE", "MOB") else values
        else:
            clean[col] = work.loc[active, col].to_numpy()
    return clean, findings, dropped


def _cumulative_drops(work: pd.DataFrame, num: Dict[str, np.ndarray], ok: Dict[str, np.ndarray],
                      valid: Dict[str, np.ndarray], active: np.ndarray, shown: Dict[str, str],
                      max_rows: int) -> List[Finding]:
    """Avisos de columnas acumuladas (HISTORY_CUMULATIVE) que bajan al subir el MOB dentro de una cohorte.

    Cohorte = mismas VINTAGE y seis dimensiones. Se ordenan las filas por (cohorte, MOB) y se compara
    cada valor con el del MOB anterior de su misma cohorte: valor[i] < valor[i−1] − tolerancia.
    """
    usable = active & ok["VINTAGE"] & ok["MOB"] & np.logical_and.reduce([valid[k] for k in catalog.PERFIL_CLAVES])
    positions = np.flatnonzero(usable)
    if len(positions) < 2:
        return []
    cohort_cols = ["VINTAGE"] + HISTORY_DIMENSIONS
    cohort_frame = pd.DataFrame({c: (num[c][positions] if c == "VINTAGE" else work[c].to_numpy()[positions]) for c in cohort_cols})
    cohort = cohort_frame.groupby(cohort_cols, sort=False).ngroup().to_numpy()
    order = np.lexsort((num["MOB"][positions], cohort))
    sorted_pos = positions[order]           # posición original de cada fila, ordenada por (cohorte, MOB)
    same_cohort = cohort[order][1:] == cohort[order][:-1]
    mob = num["MOB"]

    findings: List[Finding] = []
    for col in HISTORY_CUMULATIVE:
        values = num[col][sorted_pos]
        prev, curr = values[:-1], values[1:]
        with np.errstate(invalid="ignore"):
            drop = same_cohort & (curr < prev) & _differs(curr, prev)
        mask = np.zeros(len(work), dtype=bool)
        mask[sorted_pos[1:][drop]] = True
        previous_of = dict(zip(sorted_pos[1:][drop].tolist(), sorted_pos[:-1][drop].tolist()))

        def describe(p: int, col: str = col, previous_of: Dict[int, int] = previous_of) -> str:
            q = previous_of[p]
            return (f"{col} baja de {_fmt_number(num[col][q])} en MOB {int(mob[q])} (fila {q + PRIMERA_FILA_DATOS}) "
                    f"a {_fmt_number(num[col][p])} en MOB {int(mob[p])} dentro de la misma cohorte; "
                    "al ser acumulada no debería bajar.")

        findings += _row_findings(mask, "acumulado_baja", AVISO, shown[col], describe,
                                  "No impide la carga; revisa los valores de esa cohorte si no lo esperabas.", max_rows)
    return findings
