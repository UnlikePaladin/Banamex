"""Frases de lectura de SHAP por plantilla (Fase 3, tarea 09), sin modelo de lenguaje.

Qué hace:
    A partir de la tabla de contribuciones de un perfil (una fila por variable original, con
    su valor y su contribución SHAP ya sumada sobre las columnas one-hot), elige los tres
    factores que más suben y los tres que más bajan la tasa estimada y arma las frases:
        "Los factores que más suben la tasa estimada son: …."
        "Los factores que más la bajan son: …."
    seguidas siempre de la nota fija NOTA_CAUSALIDAD.

Por qué por plantilla:
    Las frases solo nombran variables (etiquetas de profiles.VARIABLES_ENTRADA); no llevan
    cifras ni verbos causales, así que se pueden mostrar sin pasar por el modelo de lenguaje.
    En S3 la contribución está en escala logit: se usa solo su signo (dirección) y su tamaño
    relativo (orden), no se traduce a puntos porcentuales.


Ubicación: formatea la evidencia C1/C2 del contrato (frases y tabla de contribuciones con el formato de
data/mock/). El cálculo SHAP y las frases por factor de la Fase 3 viven en src/explain/ (Luis).
"""

from typing import List, Sequence, Tuple

import pandas as pd

from src.data import profiles

# Nota fija que acompaña a toda vista con SHAP (PLAN.md, Fase 3, tarea 09).
# Mismo texto que src/explain/shap_values.NOTE (Fase 3); tests/test_evidence_real.py comprueba que coinciden.
# Se copia para no importar xgboost en modo simulado.
NOTA_CAUSALIDAD = "Estas explicaciones describen cómo usa las variables el modelo; no establecen relaciones causales."

# Número de factores por lado (los que más suben y los que más bajan).
TOP_N = 3

# Columnas mínimas de la tabla de contribuciones. Se acepta también "contribucion_logit"
# (nombre del contrato de la API) como sinónimo de "contribucion".
REQUIRED_COLUMNS = ("variable", "valor", "contribucion")


def variable_label(variable: str) -> str:
    """Etiqueta que ve el usuario para una variable de entrada.

    Usa profiles.VARIABLES_ENTRADA; si la variable no está ahí (por ejemplo, una variable
    auxiliar del modelo), devuelve su nombre con los guiones bajos cambiados por espacios.
    """
    # "familia" (Recalibration o DARIA) es variable del modelo pero no clave del perfil.
    extra = {"familia": "familia de estrategia"}
    return profiles.VARIABLES_ENTRADA.get(variable, extra.get(variable, str(variable).replace("_", " ")))


def join_labels(labels: Sequence[str]) -> str:
    """Une etiquetas en español: 'a', 'a y b', 'a, b y c'."""
    labels = list(labels)
    if len(labels) <= 1:
        return "".join(labels)
    return ", ".join(labels[:-1]) + " y " + labels[-1]


def normalize_contributions(contribuciones: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una copia con las columnas variable, valor y contribucion (float).

    Lanza:
        ValueError si falta alguna columna o si una variable se repite (cada variable
        original debe aparecer una sola vez: las one-hot ya vienen sumadas).
    """
    df = contribuciones.copy()
    if "contribucion" not in df.columns and "contribucion_logit" in df.columns:
        df = df.rename(columns={"contribucion_logit": "contribucion"})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"A la tabla de contribuciones le faltan columnas: {', '.join(missing)}.")
    if df["variable"].duplicated().any():
        repetidas = sorted(df.loc[df["variable"].duplicated(), "variable"].astype(str).unique())
        raise ValueError(f"Variables repetidas en las contribuciones (suma antes las one-hot): {', '.join(repetidas)}.")
    df["contribucion"] = df["contribucion"].astype(float)
    df["valor"] = df["valor"].astype(str)
    return df[list(REQUIRED_COLUMNS)].reset_index(drop=True)


def split_contributions(contribuciones: pd.DataFrame, n: int = TOP_N) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Separa los n factores que más suben y los n que más bajan la tasa estimada.

    Regla:
        sube = contribución > 0, ordenadas de mayor a menor; baja = contribución < 0,
        ordenadas de la más negativa a la menos negativa. Las contribuciones iguales a cero
        no suben ni bajan y se omiten. Con empates se conserva el orden de entrada (orden
        estable), así el resultado es determinista.

    Devuelve:
        (sube, baja): dos DataFrames con columnas variable, valor, contribucion.
    """
    df = normalize_contributions(contribuciones)
    sube = df[df["contribucion"] > 0].sort_values("contribucion", ascending=False, kind="mergesort").head(n)
    baja = df[df["contribucion"] < 0].sort_values("contribucion", ascending=True, kind="mergesort").head(n)
    return sube.reset_index(drop=True), baja.reset_index(drop=True)


def contribution_rows(contribuciones: pd.DataFrame, n: int = TOP_N, decimals: int = 3) -> List[list]:
    """Filas [variable, valor, direccion, contribucion_logit] de los factores principales.

    Primero los que suben (de mayor a menor) y después los que bajan (del más negativo al
    menos negativo), con la contribución redondeada a `decimals` decimales. Es la tabla
    "contribuciones_principales" del paquete C1.
    """
    sube, baja = split_contributions(contribuciones, n)
    rows = [[r.variable, r.valor, "sube", round(float(r.contribucion), decimals)] for r in sube.itertuples()]
    rows += [[r.variable, r.valor, "baja", round(float(r.contribucion), decimals)] for r in baja.itertuples()]
    return rows


def reading_phrases(contribuciones: pd.DataFrame, n: int = TOP_N) -> List[str]:
    """Frases de lectura de las contribuciones de un perfil, terminando con la nota fija.

    Parámetros:
        contribuciones: DataFrame con una fila por variable original y columnas variable
            (clave de profiles.VARIABLES_ENTRADA), valor y contribucion (SHAP del perfil).
        n: factores por lado (3 por defecto).

    Devuelve:
        Lista de frases: la de los factores que suben, la de los que bajan y NOTA_CAUSALIDAD.
        Si ningún factor sube (o baja), la frase correspondiente lo dice sin nombrar variables.
    """
    sube, baja = split_contributions(contribuciones, n)
    up_labels = [variable_label(v) for v in sube["variable"]]
    down_labels = [variable_label(v) for v in baja["variable"]]
    phrases = []
    if len(up_labels) > 1:
        phrases.append(f"Los factores que más suben la tasa estimada son: {join_labels(up_labels)}.")
    elif up_labels:
        phrases.append(f"El único factor que sube la tasa estimada es: {up_labels[0]}.")
    else:
        phrases.append("Ningún factor sube la tasa estimada de este perfil.")
    if len(down_labels) > 1:
        phrases.append(f"Los factores que más la bajan son: {join_labels(down_labels)}.")
    elif down_labels:
        phrases.append(f"El único factor que la baja es: {down_labels[0]}.")
    else:
        phrases.append("Ningún factor baja la tasa estimada de este perfil.")
    phrases.append(NOTA_CAUSALIDAD)
    return phrases
