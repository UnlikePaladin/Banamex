"""Pruebas del historial de conversaciones (src/history/store.py y servicios de la API)."""

import json

import pytest
from fastapi.testclient import TestClient

from api.backend import MockPredictor
from api.main import create_app
from src.history.store import HistoryStore, database_url
from src.utils import PROJECT_ROOT, load_config


@pytest.fixture()
def store(tmp_path):
    return HistoryStore(f"sqlite:///{tmp_path / 'h.db'}")


def _answer(estado="respondida", consulta_id="C7"):
    return {"respuesta": "texto", "estado": estado, "consulta_id": consulta_id, "grafica": {"tipo": "linea"}}


def test_crear_guardar_listar_y_borrar(store):
    a = store.create()
    assert a["titulo"] == "Nueva conversación" and a["mensajes"] == 0
    store.add_turn(a["id"], "¿Qué significa GCL?", _answer(), perfil={"producto": "Costco"}, lote_id="lote_1")
    store.add_turn(a["id"], "¿Y el MOB?", _answer())
    b = store.create()
    store.add_turn(b["id"], "Resume el lote " + "x" * 200, _answer("abstenida", "C6"))
    listed = store.list()
    assert [c["id"] for c in listed] == [b["id"], a["id"]]  # la más reciente primero
    assert listed[0]["actualizada"].endswith("+00:00")  # con zona, aunque SQLite no la guarde
    assert listed[1]["titulo"] == "¿Qué significa GCL?" and listed[1]["mensajes"] == 2
    assert len(listed[0]["titulo"]) <= 70 and listed[0]["titulo"].endswith("…")
    detail = store.get(a["id"])
    assert [m["orden"] for m in detail["mensajes_lista"]] == [1, 2]
    first = detail["mensajes_lista"][0]
    assert first["respuesta"]["grafica"] == {"tipo": "linea"} and first["perfil"] == {"producto": "Costco"}
    assert first["lote_id"] == "lote_1"
    assert store.rename(a["id"], "Definiciones") and store.get(a["id"])["titulo"] == "Definiciones"
    assert store.delete(a["id"]) and store.get(a["id"]) is None and not store.delete(a["id"])
    with pytest.raises(KeyError):
        store.add_turn("no-existe", "hola", _answer())


def test_ruta_sqlite_relativa_se_resuelve_desde_la_raiz(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    url = database_url({"historial": {"database_url": "sqlite:///data/historial/x.db"}})
    assert url == f"sqlite:///{PROJECT_ROOT / 'data' / 'historial' / 'x.db'}"
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u@db/h")
    assert database_url({}) == "postgresql+psycopg://u@db/h"


def fake_llm(messages, schema=None):
    from src.assistant.intent import NO_SOPORTADA, classify_with_rules
    user = messages[-1]["content"]
    if schema is not None:
        q = user.split("<<<\n", 1)[1].rsplit("\n>>>", 1)[0]
        return json.dumps({"consulta_id": classify_with_rules(q) or NO_SOPORTADA})
    ev = json.loads(user.split("<<<EVIDENCIA\n", 1)[1].split("\nEVIDENCIA>>>", 1)[0])
    return " ".join(ev.get("frases_base", [])) or ev["fragmentos"][0]["texto"]


def test_api_historial(store):
    config = load_config()
    c = TestClient(create_app(config=config, predictor=MockPredictor(config), llm=fake_llm, history=store))
    r = c.post("/chat", json={"pregunta": "¿Qué significa GCL?"}).json()
    conv = r["conversacion_id"]
    assert conv and r["estado"] == "respondida"
    r2 = c.post("/chat", json={"pregunta": "Grafica la evolución de Over30 en la vintage 202506",
                               "conversacion_id": conv}).json()
    assert r2["conversacion_id"] == conv
    listed = c.get("/conversaciones").json()
    assert listed[0]["id"] == conv and listed[0]["mensajes"] == 2 and listed[0]["titulo"] == "¿Qué significa GCL?"
    detail = c.get(f"/conversaciones/{conv}").json()
    assert detail["mensajes_lista"][1]["respuesta"]["grafica"]["tipo"] == "linea"
    assert c.patch(f"/conversaciones/{conv}", json={"titulo": "GCL y vintages"}).json()["titulo"] == "GCL y vintages"
    sin = c.post("/chat", json={"pregunta": "¿Qué es el MOB?", "guardar": False}).json()
    assert sin["conversacion_id"] is None and len(c.get("/conversaciones").json()) == 1
    assert c.post("/chat", json={"pregunta": "hola", "conversacion_id": "no-existe"}).status_code == 404
    assert c.delete(f"/conversaciones/{conv}").status_code == 200
    assert c.get(f"/conversaciones/{conv}").status_code == 404
    nueva = c.post("/conversaciones").json()
    assert nueva["mensajes"] == 0


def test_historial_no_guarda_filas_del_lote(store):
    config = load_config()
    c = TestClient(create_app(config=config, predictor=MockPredictor(config), llm=fake_llm, history=store))
    lote = c.post("/predecir", json={"perfiles": [{"estrategia": "r.Reca champ", "segmento_estrategia": "Costco",
                                                   "producto": "Costco", "canal": "Costco", "rango_edad": "02| Young 25-30",
                                                   "rango_score": "141-150", "id_perfil": "PERFIL_SECRETO"}]}).json()
    r = c.post("/chat", json={"pregunta": "Resume los resultados del lote", "lote_id": lote["lote_id"]}).json()
    raw = json.dumps(c.get(f"/conversaciones/{r['conversacion_id']}").json(), ensure_ascii=False)
    assert lote["lote_id"] in raw and "PERFIL_SECRETO" not in raw


def test_last_turn_y_seguimiento_por_la_api(tmp_path):
    from fastapi.testclient import TestClient
    from api.main import create_app
    from src.history.store import HistoryStore
    store = HistoryStore(f"sqlite:///{tmp_path / 'h.db'}")
    conv = store.create()["id"]
    assert store.last_turn(conv) is None
    store.add_turn(conv, "Explícame Over30", _answer(consulta_id="C7") | {"parametros": {"termino": "Over30"}})
    store.add_turn(conv, "hola", _answer(estado="no_soportada", consulta_id=None))
    assert store.last_turn(conv) == {"pregunta": "Explícame Over30", "consulta_id": "C7",
                                     "parametros": {"termino": "Over30"}}


def test_historial_privado_y_borrado_seguro(tmp_path, monkeypatch):
    import os, stat
    from src.history.store import database_url
    monkeypatch.delenv("DATABASE_URL")  # la de las pruebas ganaría sobre la configuración
    url = database_url({"historial": {"database_url": f"sqlite:///{tmp_path / 'privado' / 'h.db'}"}})
    store = HistoryStore(url)
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(tmp_path / "privado").st_mode) == 0o700
    with store.engine.connect() as c:
        assert c.exec_driver_sql("PRAGMA secure_delete").scalar() == 1
    conv = store.create()["id"]
    store.add_turn(conv, "PALABRA_SECRETA_123", {"respuesta": "x", "estado": "respondida", "consulta_id": "C7"})
    store.delete(conv)
    store.engine.dispose()
    assert b"PALABRA_SECRETA_123" not in (tmp_path / "privado" / "h.db").read_bytes()


def test_carpeta_del_historial_es_solo_del_dueno(tmp_path):
    import os, stat
    from src.history.store import private_dir
    private_dir(tmp_path / "hist")
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(tmp_path / "hist").st_mode) == 0o700
