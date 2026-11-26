"""Pruebas de src/data/catalog.py: coinciden con el diccionario y las reglas funcionan."""

import re

import pandas as pd
import pytest

from src.data import catalog
from src.utils import get_path, load_config


def _quoted_values(text: str) -> list:
    """Extrae los valores entre comillas de un tramo del diccionario, sin espacios al final."""
    return [v.strip() for v in re.findall(r'"([^"]+)"', text)]


@pytest.fixture(scope="module")
def dictionary() -> dict:
    df = pd.read_csv(get_path(load_config(), "dictionary"), encoding="utf-8")
    return dict(zip(df["Variable"], df["Descripción"]))


def _lists(text: str) -> list:
    """Listas de valores entre paréntesis del diccionario: ("a", "b", ...) -> [a, b, ...]."""
    return [_quoted_values(group) for group in re.findall(r'\(("[^)]*)\)', text)]


def test_catalogos_coinciden_con_diccionario(dictionary):
    assert _lists(dictionary["PRODUCT"]) == [catalog.PRODUCTOS]
    assert _lists(dictionary["CHANNEL"]) == [catalog.CANALES]
    assert _lists(dictionary["AGE_TAG"]) == [catalog.RANGOS_EDAD]
    assert _lists(dictionary["STRATEGY_SEGMENT"]) == [catalog.SEGMENTOS["Recalibration"], catalog.SEGMENTOS["DARIA"]]
    assert _lists(dictionary["SCORE_TAG"]) == [catalog.SCORES["Recalibration"], catalog.SCORES["DARIA"]]


def test_vintages_y_madurez():
    vs = catalog.vintages()
    assert vs[0] == 202401 and vs[-1] == 202609 and len(vs) == 33
    assert catalog.max_mob(202401) == 32 and catalog.max_mob(202608) == 1 and catalog.max_mob(202609) == 0
    maduras = [v for v in vs if catalog.is_mature(v)]
    assert len(maduras) == 27 and maduras[-1] == catalog.VINTAGE_MADURA_MAX


def test_estrategia_por_vintage():
    assert catalog.strategies_for_vintage(202405) == ["14.Recalibration 1.0"]
    assert catalog.strategies_for_vintage(202511) == ["r.Reca champ", "DARIA 1.6"]
    assert catalog.strategies_for_vintage(202609) == ["r.Reca champ", "DARIA 2.0"]
    assert catalog.strategies_for_vintage(202312) == []


def test_posicion_score_y_edad():
    assert catalog.score_position("<130", "Recalibration") == 0.0
    assert catalog.score_position("190+", "Recalibration") == 1.0
    assert catalog.score_position("e.170-174", "DARIA") == 0.5
    assert [catalog.age_ordinal(a) for a in catalog.RANGOS_EDAD] == [1, 2, 3]


PERFIL_OK = {
    "estrategia": "r.Reca champ", "segmento_estrategia": "Costco", "producto": "Costco",
    "canal": "Costco", "rango_edad": "02| Young 25-30", "rango_score": "141-150",
}


def test_perfil_valido():
    assert catalog.validate_profile(PERFIL_OK) == []
    assert catalog.validate_profile({**PERFIL_OK, "vintage": 202512, "cuentas_planeadas": 100}) == []


@pytest.mark.parametrize("cambio, texto", [
    ({"producto": "Inexistente"}, "no está en el catálogo"),
    ({"segmento_estrategia": "Affluent"}, "no corresponde a la familia"),
    ({"rango_score": "a.<=154"}, "no corresponde a la familia"),
    ({"vintage": 202401}, "no corresponde a la vintage"),
    ({"vintage": 209901}, "no es válida"),
    ({"cuentas_planeadas": -1}, "mayor o igual a 0"),
    ({"canal": None}, "Falta 'canal'"),
])
def test_perfil_invalido(cambio, texto):
    errores = catalog.validate_profile({**PERFIL_OK, **cambio})
    assert any(texto in e for e in errores), errores


def test_espacios_al_final_se_normalizan():
    perfil = {**PERFIL_OK, "estrategia": "DARIA 1.6", "segmento_estrategia": "AAC Off Us Non-Payroll ",
              "rango_score": "a.<=154"}
    assert catalog.validate_profile(perfil) == []
