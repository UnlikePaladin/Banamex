"""Pruebas de contrato de la API (tarea 4.7): cada servicio responde con el formato de api/schemas.py."""

import io
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import schemas
from api.backend import MockPredictor, RealPredictor
from api.main import create_app
from src.evidence.batches import RESULT_COLUMNS, clear_batches
from src.utils import load_config

PERFIL = {"estrategia": "r.Reca champ", "segmento_estrategia": "Costco", "producto": "Costco", "canal": "Costco",
          "rango_edad": "02| Young 25-30", "rango_score": "141-150"}
PERFIL_D2 = {"estrategia": "DARIA 2.0", "segmento_estrategia": "Affluent", "producto": "Platinum",
             "canal": "Internet", "rango_edad": "03| Mature >30", "rango_score": "g.190-199"}


def fake_llm(messages, schema=None):
    """Modelo falso: clasifica por reglas y redacta copiando frases_base."""
    from src.assistant.intent import NO_SOPORTADA, classify_with_rules
    user = messages[-1]["content"]
    if schema is not None:
        question = user.split("<<<\n", 1)[1].rsplit("\n>>>", 1)[0]
        return json.dumps({"consulta_id": classify_with_rules(question) or NO_SOPORTADA})
    evidence = json.loads(user.split("<<<EVIDENCIA\n", 1)[1].split("\nEVIDENCIA>>>", 1)[0])
    return " ".join(evidence.get("frases_base", [])) or evidence["fragmentos"][0]["texto"]


class CountingPredictor(MockPredictor):
    """Predictor simulado que cuenta cuántas veces se le llama (para probar que lo inválido no llega)."""
    calls = 0

    def predict(self, perfiles):
        CountingPredictor.calls += 1
        return super().predict(perfiles)


@pytest.fixture()
def client():
    clear_batches()
    CountingPredictor.calls = 0
    config = load_config()
    return TestClient(create_app(config=config, predictor=CountingPredictor(config), llm=fake_llm))


def _csv(rows) -> bytes:
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def test_estado(client):
    r = client.get("/estado")
    assert r.status_code == 200
    schemas.EstadoSistema.model_validate(r.json())


def test_plantilla_es_un_csv_valido(client):
    r = client.get("/plantilla/perfiles.csv")
    assert r.status_code == 200 and "text/csv" in r.headers["content-type"]
    v = client.post("/validar?tipo=perfiles", content=r.content)
    assert v.json()["valido"] is True


def test_validar_y_predecir_csv(client):
    body = _csv([{**PERFIL, "cuentas_planeadas": 100, "columna_extra": "x"}, PERFIL_D2])
    v = client.post("/validar?tipo=perfiles", content=body).json()
    schemas.ValidacionRespuesta.model_validate(v)
    assert v["valido"] and v["columnas_descartadas"] == ["columna_extra"]
    r = client.post("/predecir/csv", content=body)
    assert r.status_code == 200
    data = schemas.PrediccionRespuesta.model_validate(r.json())
    assert [x.estado for x in data.resultados] == ["ok", "no_evaluable"]
    assert data.resultados[0].monto_total == 100 * data.resultados[0].linea_promedio  # S2 = cuentas × S1
    assert data.simulado and data.resumen.perfiles_totales == 2
    assert set(r.json()["resultados"][0]) == set(RESULT_COLUMNS)


def test_csv_invalido_no_llega_al_predictor(client):
    body = _csv([{**PERFIL, "producto": "Inexistente"}])
    r = client.post("/predecir/csv", content=body)
    assert r.status_code == 422 and r.json()["valido"] is False
    assert any(h["regla"] == "fuera_de_catalogo" and h["fila"] == 2 for h in r.json()["hallazgos"])
    assert CountingPredictor.calls == 0
    assert client.post("/predecir/csv", content="producto\nOro\n".encode("latin-1")).status_code == 422
    assert client.post("/predecir/csv", content=b"\xff\xfe\x00rota").status_code == 422
    assert CountingPredictor.calls == 0


def test_limite_de_tamano():
    config = {**load_config(), "api": {"max_upload_mb": 0}}
    c = TestClient(create_app(config=config, predictor=MockPredictor(config), llm=fake_llm))
    assert c.post("/validar?tipo=perfiles", content=b"x" * 10).status_code == 413


def test_predecir_json(client):
    r = client.post("/predecir", json={"perfiles": [PERFIL, {**PERFIL, "cuentas_planeadas": 10, "vintage": 202512}]})
    assert r.status_code == 200
    schemas.PrediccionRespuesta.model_validate(r.json())
    assert client.post("/predecir", json={"perfiles": [{**PERFIL, "canal": "X"}]}).status_code == 422
    assert client.post("/predecir", json={"perfiles": [{**PERFIL, "otra": 1}]}).status_code == 422
    assert client.post("/predecir", json={"perfiles": []}).status_code == 422


def test_predicciones_deterministas(client):
    a = client.post("/predecir", json={"perfiles": [PERFIL]}).json()["resultados"]
    b = client.post("/predecir", json={"perfiles": [PERFIL]}).json()["resultados"]
    assert a == b


def test_explicar_y_comparar(client):
    e = client.post("/explicar", json=PERFIL).json()
    schemas.ExplicacionRespuesta.model_validate(e)
    assert e["estado"] == "ok" and e["contribuciones"] and "no establecen relaciones causales" in e["nota"]
    assert client.post("/explicar", json=PERFIL_D2).json()["estado"] == "no_evaluable"
    c = client.post("/comparar", json=PERFIL).json()
    schemas.ComparacionRespuesta.model_validate(c)
    assert c["estado"] == "ok" and len(c["tasas"]) == 4


def test_historico(client):
    row = {"VINTAGE": 202501, "STRATEGY": "15.Recalibration 2.0", "STRATEGY_SEGMENT": "Costco", "PRODUCT": "Costco",
           "CHANNEL": "Costco", "AGE_TAG": "02| Young 25-30", "SCORE_TAG": "141-150", "MOB": 6, "ACCOUNTS": 100,
           "CREDITLINESAMTS": 2000000, "ENRACCTS": 80, "ENRAMTS": 500000, "OVER30ACCTS": 4, "OVER30AMTS": 1000,
           "GCLAMTS": 300, "NCLAMTS": 200, "RECOVERYAMTS": 100, "REVENUE": 50, "EXPENSES_ACQ": 0,
           "EXPENSES_ECM_VAR": 10, "EXPENSES_ECM_FIX": 5, "EXPENSES_TOTAL": 15}
    r = client.post("/historico/comparar", content=_csv([row]))
    assert r.status_code == 200
    data = schemas.HistoricoRespuesta.model_validate(r.json())
    assert data.validacion.valido and data.filas[0].tasa_observada == 0.05  # 4 / 80


def test_chat_contrato_y_lote(client):
    lote = client.post("/predecir", json={"perfiles": [PERFIL, PERFIL_D2]}).json()["lote_id"]
    for pregunta in ["¿Qué significa GCL?", "¿Cuál es la capital de Francia?"]:
        r = client.post("/chat", json={"pregunta": pregunta})
        assert r.status_code == 200
        schemas.ChatRespuesta.model_validate(r.json())
    r = client.post("/chat", json={"pregunta": "Resume los resultados del lote", "lote_id": lote}).json()
    assert r["consulta_id"] == "C6" and r["estado"] == "respondida"
    assert client.post("/chat", json={"pregunta": ""}).status_code == 422


def test_modo_real_sin_modelos_responde_503(tmp_path):
    config = {**load_config(), "prediction_mode": "real"}
    config["paths"] = {**config["paths"], "models_dir": str(tmp_path)}
    c = TestClient(create_app(config=config, predictor=RealPredictor(config), llm=fake_llm))
    r = c.post("/predecir", json={"perfiles": [PERFIL]})
    assert r.status_code == 503 and "Fase 2" in r.json()["detalle"]


def test_perfiles_del_comparador(client):
    r = client.get("/comparar/perfiles")
    assert r.status_code == 200
    data = schemas.PerfilesEstrategiaRespuesta.model_validate(r.json())
    assert len(data.perfiles) == 12 * 12 * 3 and data.disponibles + data.bloqueados == len(data.perfiles)


def test_dominio(client):
    r = client.get("/dominio")
    assert r.status_code == 200
    schemas.DominioRespuesta.model_validate(r.json())


def test_lote_de_ejemplo_sintetico(client):
    r = client.get("/ejemplo/lote.csv")
    assert r.status_code == 200 and "text/csv" in r.headers["content-type"]
    v = client.post("/validar?tipo=perfiles", content=r.content).json()
    assert v["valido"] and v["filas"] >= 5
    df = pd.read_csv(io.BytesIO(r.content))
    assert set(df["estrategia"]) == {"14.Recalibration 1.0", "15.Recalibration 2.0", "r.Reca champ", "DARIA 1.6", "DARIA 2.0"}
    assert not {"tasa_impago", "linea_promedio", "nivel_riesgo"} & set(df.columns)  # solo entradas, sin resultados
