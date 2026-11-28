"""Prueba de la app de Streamlit contra la API simulada en el mismo proceso (tarea 4.7)."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.utils import PROJECT_ROOT  # noqa: E402

APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")


@pytest.fixture(autouse=True)
def inprocess_api(monkeypatch):
    monkeypatch.setenv("BANAMEX_API_INPROCESS", "1")
    monkeypatch.setenv("BANAMEX_SIN_MODELO", "1")


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def test_app_flujo_completo():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["1. Cargar perfiles", "2. Resultados", "3. Comparar estrategias", "4. Preguntar al asistente"]
    assert any("SIMULADOS" in w.value for w in at.warning)

    # Cargar el perfil de ejemplo -> resultados en sesión.
    _button(at, "Probar con el perfil de ejemplo").click().run()
    assert not at.exception
    assert at.session_state["lote_id"] and len(at.session_state["resultados"]) == 1
    assert at.session_state["perfil"]["producto"] == "Costco"  # perfil seleccionado para el asistente

    # Pregunta de ejemplo como botón -> respuesta del asistente.
    _button(at, "Resume los resultados del lote").click().run()
    assert not at.exception
    question, answer = at.session_state["chat"][-1]
    assert answer["consulta_id"] == "C6" and answer["estado"] == "respondida"


def test_vista_avanzada_agrega_historico():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.toggle(key="vista_avanzada").set_value(True).run()
    assert not at.exception
    assert "Histórico" in [t.label for t in at.tabs]
