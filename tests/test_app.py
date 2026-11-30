"""Pruebas de la app de Streamlit contra la API simulada en el mismo proceso (tarea 4.7)."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.utils import PROJECT_ROOT  # noqa: E402

APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")


@pytest.fixture(autouse=True)
def inprocess_api(monkeypatch):
    monkeypatch.setenv("BANAMEX_API_INPROCESS", "1")
    monkeypatch.setenv("BANAMEX_SIN_MODELO", "1")


def _app(page=None):
    at = AppTest.from_file(APP, default_timeout=60).run()
    if page:
        at.switch_page(page).run()
    assert not at.exception, at.exception
    return at


def _button(at, label):
    return next(b for b in at.button if b.label == label)


@pytest.mark.parametrize("page", [None, "views/perfil.py", "views/lote.py", "views/estrategias.py",
                                  "views/asistente.py", "views/ayuda.py", "views/historico.py"])
def test_cada_pagina_carga(page):
    _app(page)


def test_evaluar_un_perfil():
    at = _app("views/perfil.py")
    _button(at, "Calcular").click().run()
    assert not at.exception
    assert at.session_state["perfil_resultado"]["estado"] == "ok"
    assert at.session_state["perfil"]["estrategia"] == "r.Reca champ"


def test_lote_y_asistente_con_grafica():
    at = _app("views/lote.py")
    _button(at, "Probar con un ejemplo").click().run()
    assert not at.exception and at.session_state["lote_id"]
    at.switch_page("views/asistente.py").run()
    _button(at, "Grafica la evolución de Over30 en la vintage 202506").click().run()
    assert not at.exception
    _, answer = at.session_state["chat"][-1]
    assert answer["consulta_id"] == "C5" and answer["grafica"]["tipo"] == "linea"


def test_comparar_estrategias():
    at = _app("views/estrategias.py")
    _button(at, "Comparar").click().run()
    assert not at.exception and at.session_state["comparacion"]["estado"] == "ok"
