"""Pruebas de src/data/profiles.py: coinciden con el diccionario y las reglas funcionan."""

import re

import pandas as pd
import pytest

from src.data import profiles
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
    assert _lists(dictionary["PRODUCT"]) == [profiles.PRODUCTOS]
    assert _lists(dictionary["CHANNEL"]) == [profiles.CANALES]
    assert _lists(dictionary["AGE_TAG"]) == [profiles.RANGOS_EDAD]
    assert _lists(dictionary["STRATEGY_SEGMENT"]) == [profiles.SEGMENTOS["Recalibration"], profiles.SEGMENTOS["DARIA"]]
    assert _lists(dictionary["SCORE_TAG"]) == [profiles.SCORES["Recalibration"], profiles.SCORES["DARIA"]]


def test_vintages_y_madurez():
    vs = profiles.vintages()
    assert vs[0] == 202401 and vs[-1] == 202609 and len(vs) == 33
    assert profiles.max_mob(202401) == 32 and profiles.max_mob(202608) == 1 and profiles.max_mob(202609) == 0
    maduras = [v for v in vs if profiles.is_mature(v)]
    assert len(maduras) == 27 and maduras[-1] == 202603


def test_estrategia_por_vintage():
    assert profiles.strategies_for_vintage(202405) == ["14.Recalibration 1.0"]
    assert profiles.strategies_for_vintage(202511) == ["r.Reca champ", "DARIA 1.6"]
    assert profiles.strategies_for_vintage(202609) == ["r.Reca champ", "DARIA 2.0"]
    assert profiles.strategies_for_vintage(202312) == []


PERFIL_OK = {
    "estrategia": "r.Reca champ", "segmento_estrategia": "Costco", "producto": "Costco",
    "canal": "Costco", "rango_edad": "02| Young 25-30", "rango_score": "141-150",
}


def test_perfil_valido():
    assert profiles.validate_profile(PERFIL_OK) == []
    assert profiles.validate_profile({**PERFIL_OK, "vintage": 202512, "cuentas_planeadas": 100}) == []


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
    errores = profiles.validate_profile({**PERFIL_OK, **cambio})
    assert any(texto in e for e in errores), errores


def test_espacios_al_final_se_normalizan():
    perfil = {**PERFIL_OK, "estrategia": "DARIA 1.6", "segmento_estrategia": "AAC Off Us Non-Payroll ",
              "rango_score": "a.<=154"}
    assert profiles.validate_profile(perfil) == []
