"""Pruebas de la regla de decisión de S4 (src/strategy/decision.py).

Convención: diferencia = tasa DARIA 1.6 − tasa r.Reca champ.
"""

import math

import pytest

from src.strategy.decision import SIN_DIFERENCIA, decide


def test_daria_con_mas_impago_sugiere_reca_champ():
    # Intervalo (0.004, 0.024) excluye el cero y ambos métodos son positivos.
    d = decide(0.014, 0.004, 0.024, 0.013)
    assert d["estado"] == "ok"
    assert d["estrategia_sugerida"] == "r.Reca champ"
    assert d["concluyente"] and d["intervalo_excluye_cero"] and d["metodos_coinciden"]
    assert d["motivo"] is None


def test_daria_con_menos_impago_sugiere_daria():
    d = decide(-0.02, -0.03, -0.01, -0.018)
    assert d["estrategia_sugerida"] == "DARIA 1.6"
    assert d["concluyente"]


def test_intervalo_con_cero_no_es_concluyente():
    d = decide(0.01, -0.002, 0.03, 0.012)
    assert d["estrategia_sugerida"] == SIN_DIFERENCIA == "Sin diferencia concluyente"
    assert not d["intervalo_excluye_cero"] and d["metodos_coinciden"] and not d["concluyente"]
    assert "incluye el cero" in d["motivo"]


def test_intervalo_que_toca_el_cero_no_lo_excluye():
    assert decide(0.01, 0.0, 0.02, 0.01)["estrategia_sugerida"] == SIN_DIFERENCIA


def test_metodos_que_no_coinciden_no_es_concluyente():
    d = decide(0.014, 0.004, 0.024, -0.01)
    assert d["estrategia_sugerida"] == SIN_DIFERENCIA
    assert d["intervalo_excluye_cero"] and not d["metodos_coinciden"]
    assert "no coinciden" in d["motivo"]


def test_prediccion_cero_no_coincide_en_signo():
    assert decide(0.014, 0.004, 0.024, 0.0)["metodos_coinciden"] is False


def test_observada_con_signo_contrario_al_intervalo():
    # Caso raro (el punto queda fuera de su intervalo): no se sugiere nada.
    d = decide(-0.001, 0.004, 0.024, -0.002)
    assert d["estrategia_sugerida"] == SIN_DIFERENCIA
    assert d["metodos_coinciden"] and not d["concluyente"]


def test_daria_20_no_evaluable_aunque_falten_numeros():
    d = decide(None, None, None, None, estrategia_retadora="DARIA 2.0")
    assert d["estado"] == "no_evaluable"
    assert d["estrategia_sugerida"] is None
    assert "DARIA 2.0" in d["motivo"]


@pytest.mark.parametrize("args", [
    (None, 0.0, 0.1, 0.1), (0.1, math.nan, 0.1, 0.1), (0.1, 0.0, math.inf, 0.1), (0.1, 0.2, 0.1, 0.1),
])
def test_numeros_invalidos(args):
    with pytest.raises(ValueError):
        decide(*args)


def test_estrategia_retadora_fuera_de_la_ventana():
    with pytest.raises(ValueError, match="DARIA 1.6"):
        decide(0.01, 0.0, 0.02, 0.01, estrategia_retadora="15.Recalibration 2.0")
