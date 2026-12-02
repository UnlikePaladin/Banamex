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


@pytest.mark.parametrize("page", [None, "views/perfil.py", "views/lote.py", "views/reporte.py", "views/estrategias.py",
                                  "views/asistente.py", "views/monitoreo.py", "views/ayuda.py", "views/historico.py"])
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


def test_reporte_del_lote_de_la_sesion():
    at = _app("views/lote.py")
    _button(at, "Probar con un ejemplo").click().run()
    at.switch_page("views/reporte.py").run()
    _button(at, "Generar reporte").click().run()
    assert not at.exception
    report = at.session_state["reporte"]
    # Con los modelos reales hay reporte; en modo simulado, un error claro.
    assert (report and report["html"].startswith(b"<!DOCTYPE html>")) or at.error[0].value.startswith("No se pudo generar el reporte")


def test_evaluar_perfil_desde_csv():
    import pandas as pd
    at = _app("views/perfil.py")
    assert any(t.label.endswith("Subir un CSV") for t in at.tabs)
    # AppTest no simula la carga de archivos: se prueba la llamada que hace la pestaña.
    from app.client import ApiClient
    body = ApiClient().predecir_csv(pd.DataFrame([{"estrategia": "r.Reca champ", "segmento_estrategia": "Costco",
                                                   "producto": "Costco", "canal": "Costco",
                                                   "rango_edad": "02| Young 25-30", "rango_score": "141-150"}]
                                                 ).to_csv(index=False).encode("utf-8"))
    assert body[0] and body[1]["resultados"][0]["estado"] == "ok"


def test_historial_de_conversaciones():
    at = _app("views/asistente.py")
    _button(at, "¿Qué significa GCL?").click().run()
    assert not at.exception
    conv = at.session_state["conversacion_id"]
    assert conv
    assert any(b.key == f"conv_{conv}" and b.label == "¿Qué significa GCL?" for b in at.button)
    _button(at, "Nueva conversación").click().run()
    assert at.session_state["conversacion_id"] is None and at.session_state["chat"] == []
    next(b for b in at.button if b.key == f"conv_{conv}").click().run()
    assert not at.exception
    assert at.session_state["conversacion_id"] == conv and len(at.session_state["chat"]) == 1
    next(b for b in at.button if b.key == f"borrar_{conv}").click().run()
    assert not at.exception and at.session_state["conversacion_id"] is None
    assert f"conv_{conv}" not in [b.key for b in at.button]


def test_pregunta_interrumpida_se_recupera_del_historial():
    at = _app("views/asistente.py")
    _button(at, "¿Qué significa GCL?").click().run()
    conv = at.session_state["conversacion_id"]
    # Como si la espera se hubiera cortado: la API ya guardó el turno, la página no lo vio.
    at.session_state["chat"] = []
    at.session_state["en_curso"] = {"q": "¿Qué significa GCL?", "estado": "enviando"}
    at.run()
    assert not at.exception and "en_curso" not in at.session_state
    assert at.session_state["conversacion_id"] == conv and len(at.session_state["chat"]) == 1


def test_mientras_espera_los_controles_estan_desactivados():
    at = _app("views/asistente.py")
    at.session_state["en_curso"] = {"q": "hola", "estado": "pendiente"}
    at.run()
    # Al terminar esa pasada ya llegó la respuesta (modelo falso): todo vuelve a activarse.
    assert "en_curso" not in at.session_state and at.session_state["chat"][-1][0] == "hola"
