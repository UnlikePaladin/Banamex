"""Pruebas de las frases de lectura de SHAP por plantilla (src/explain/phrases.py)."""

import pandas as pd
import pytest

from src.assistant.guard import find_causal_language
from src.evidence.shap_phrases import (
    NOTA_CAUSALIDAD,
    contribution_rows,
    join_labels,
    reading_phrases,
    split_contributions,
    variable_label,
)

# Contribuciones de un perfil escritas a mano (una fila por variable original).
CONTRIBUCIONES = pd.DataFrame({
    "variable": ["producto", "rango_score", "estrategia", "canal", "mes_booking", "rango_edad", "segmento_estrategia"],
    "valor": ["Costco", "141-150", "r.Reca champ", "Costco", "6", "02| Young 25-30", "Costco"],
    "contribucion": [-0.11, 0.42, 0.01, 0.07, -0.05, 0.18, -0.03],
})


def test_nota_fija_exacta():
    assert NOTA_CAUSALIDAD == ("Estas explicaciones describen cómo usa las variables el modelo; "
                               "no establecen relaciones causales.")


def test_tres_que_suben_y_tres_que_bajan_en_orden():
    sube, baja = split_contributions(CONTRIBUCIONES)
    assert list(sube["variable"]) == ["rango_score", "rango_edad", "canal"]       # 0.42 > 0.18 > 0.07 (0.01 queda fuera)
    assert list(baja["variable"]) == ["producto", "mes_booking", "segmento_estrategia"]  # −0.11 < −0.05 < −0.03


def test_frases_con_etiquetas_del_catalogo():
    assert reading_phrases(CONTRIBUCIONES) == [
        "Los factores que más suben la tasa estimada son: rango de score, rango de edad y canal.",
        "Los factores que más la bajan son: producto, mes de booking y segmento de estrategia.",
        NOTA_CAUSALIDAD,
    ]


def test_frases_sin_lenguaje_causal_ni_cifras():
    for frase in reading_phrases(CONTRIBUCIONES):
        assert find_causal_language(frase) == []
        assert not any(ch.isdigit() for ch in frase)


def test_filas_de_la_tabla_contribuciones_principales():
    assert contribution_rows(CONTRIBUCIONES) == [
        ["rango_score", "141-150", "sube", 0.42],
        ["rango_edad", "02| Young 25-30", "sube", 0.18],
        ["canal", "Costco", "sube", 0.07],
        ["producto", "Costco", "baja", -0.11],
        ["mes_booking", "6", "baja", -0.05],
        ["segmento_estrategia", "Costco", "baja", -0.03],
    ]


def test_sin_factores_de_un_lado_y_ceros():
    solo_suben = pd.DataFrame({"variable": ["canal", "producto"], "valor": ["TMK", "Oro"],
                               "contribucion_logit": [0.2, 0.0]})
    frases = reading_phrases(solo_suben)
    assert frases[0] == "El único factor que sube la tasa estimada es: canal."
    assert frases[1] == "Ningún factor baja la tasa estimada de este perfil."
    assert frases[-1] == NOTA_CAUSALIDAD


def test_variables_repetidas_o_columnas_faltantes():
    with pytest.raises(ValueError, match="repetidas"):
        reading_phrases(pd.DataFrame({"variable": ["canal", "canal"], "valor": ["a", "b"], "contribucion": [1, 2]}))
    with pytest.raises(ValueError, match="faltan"):
        reading_phrases(pd.DataFrame({"variable": ["canal"], "contribucion": [1]}))


def test_etiquetas_y_union():
    assert variable_label("rango_score") == "rango de score"
    assert variable_label("familia_score") == "familia score"
    assert join_labels(["a"]) == "a"
    assert join_labels(["a", "b"]) == "a y b"
    assert join_labels(["a", "b", "c"]) == "a, b y c"
