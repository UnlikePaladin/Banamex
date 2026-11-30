"""Integración del modo real: src/serving/engine.py, la API con RealPredictor y la evidencia C1, C2 y C4.

Los artefactos de las Fases 2 y 3 se construyen aquí, mínimos y en una carpeta temporal, con el mismo
formato que escriben los scripts de Luis: modelos XGBoost diminutos entrenados sobre unas pocas
cohortes escritas a mano (no son datos del proyecto), metadata.json con calibración, umbrales y
vintages, s1/s3_modelado.csv, shap_s3.csv (src/explain/shap_values.to_table) y las tablas de S4.
"""

import copy
import json

import numpy as np
import pandas as pd
import pytest

xgb = pytest.importorskip("xgboost")

from fastapi.testclient import TestClient  # noqa: E402

from api.backend import RealPredictor  # noqa: E402
from api.main import create_app  # noqa: E402
from src.data import catalog as cat  # noqa: E402
from src.evidence import validate_evidence  # noqa: E402
from src.evidence.service import _get_evidence  # noqa: E402
from src.explain.shap_values import global_importance, shap_by_variable, to_table  # noqa: E402
from src.features.engineering import build_features, feature_columns  # noqa: E402
from src.models.registry import publish, save_metadata  # noqa: E402
from src.serving.engine import RealEngine, list_missing_inputs  # noqa: E402
from src.utils import get_path, load_config  # noqa: E402

PERFIL = {"estrategia": "r.Reca champ", "segmento_estrategia": "Costco", "producto": "Costco", "canal": "Costco",
          "rango_edad": "02| Young 25-30", "rango_score": "141-150"}
PERFIL_D2 = {"estrategia": "DARIA 2.0", "segmento_estrategia": "Affluent", "producto": "Platinum",
             "canal": "Internet", "rango_edad": "03| Mature >30", "rango_score": "g.190-199"}
PERFIL_FUERA = {**PERFIL, "producto": "Joy", "canal": "TMK"}  # combinación que no aparece al entrenar


def _cohorts() -> pd.DataFrame:
    """Cohortes mínimas: dos familias, varios scores y vintages; ENRACCTS y OVER30ACCTS a mano."""
    rows = []
    combos = [("r.Reca champ", "Costco", "Costco", "Costco"), ("r.Reca champ", "Costco", "Clasica", "Branch"),
              ("DARIA 1.6", "Affluent", "Platinum", "Internet"), ("DARIA 1.6", "Affluent", "Costco", "Costco"),
              ("15.Recalibration 2.0", "Costco", "Costco", "Costco")]
    for k, (strategy, segment, product, channel) in enumerate(combos):
        scores = cat.SCORES_BY_FAMILY[cat.STRATEGY_FAMILY[strategy]][:4]
        vintages = [202512, 202601, 202602] if strategy != "15.Recalibration 2.0" else [202501, 202502]
        for i, score in enumerate(scores):
            for j, vintage in enumerate(vintages):
                for age in cat.AGE_TAGS[1:]:
                    enr = 400 + 50 * i + 30 * j + 10 * k
                    rows.append({"VINTAGE": vintage, "STRATEGY": strategy, "STRATEGY_SEGMENT": segment,
                                 "PRODUCT": product, "CHANNEL": channel, "AGE_TAG": age, "SCORE_TAG": score,
                                 "ACCOUNTS": enr + 20, "CREDITLINESAMTS": (enr + 20) * (20000 + 1000 * i),
                                 "ENRACCTS": enr, "OVER30ACCTS": int(enr * (0.12 - 0.02 * i + 0.01 * k))})
    return pd.DataFrame(rows)


def _train(features: pd.DataFrame, label: np.ndarray, weight: np.ndarray, objective: str) -> "xgb.Booster":
    d = xgb.DMatrix(features[feature_columns()], label=label, weight=weight, feature_names=feature_columns())
    return xgb.train({"objective": objective, "max_depth": 2, "eta": 0.3, "seed": 42}, d, num_boost_round=20)


@pytest.fixture(scope="module")
def real_config(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("real")
    config = copy.deepcopy(load_config())
    config.update(evidence_mode="real", prediction_mode="real")
    for key in ("raw_data", "processed_dir", "models_dir", "reports_dir"):
        config["paths"][key] = str(tmp / key)
    models, processed = get_path(config, "models_dir"), get_path(config, "processed_dir")
    reports = get_path(config, "reports_dir") / "03_estrategia_y_explicabilidad"
    processed.mkdir(parents=True)
    reports.mkdir(parents=True)

    df = _cohorts()
    feats = build_features(df)
    vintages = sorted(df["VINTAGE"].unique().tolist())
    line = df["CREDITLINESAMTS"] / df["ACCOUNTS"]
    rate = df["OVER30ACCTS"] / df["ENRACCTS"]
    s3 = _train(feats, rate, df["ENRACCTS"], "reg:logistic")
    # S1 como lo publicó Luis: línea base simple (producto × score, con respaldo a producto y global).
    from src.models.baselines import RatioBaseline
    from src.models.registry import write_json
    baseline = RatioBaseline([["PRODUCT", "SCORE_TAG"], ["PRODUCT"], []], "CREDITLINESAMTS", "ACCOUNTS").fit(df)
    save_metadata(models, "s1", "s1-prueba", {"tipo_modelo": "base_simple", "vintages": {"modelo_final": vintages},
                                              "datos_sha256": "hash_de_prueba"})
    write_json(models / "s1" / "s1-prueba" / "modelo.json", baseline.to_dict())
    publish(models, "s1", "s1-prueba")
    for name, booster, extra in [
        ("s3", s3, {"tipo_modelo": "xgboost", "calibracion": {"metodo": "platt", "a": 1.0, "b": 0.0},
                    "umbrales_riesgo": {"p50": 0.06, "p80": 0.09, "p95": 0.11}}),
    ]:
        version = f"{name}-prueba"
        save_metadata(models, name, version, {**extra, "vintages": {"modelo_final": vintages},
                                              "datos_sha256": "hash_de_prueba"})
        booster.save_model(str(models / name / version / "modelo.json"))
        publish(models, name, version)

    base = df.assign(CONJUNTO="entrenamiento")
    pd.concat([base, feats], axis=1).to_csv(processed / "s1_modelado.csv", index=False)
    pd.concat([base, feats], axis=1).to_csv(processed / "s3_modelado.csv", index=False)
    grouped = shap_by_variable(s3, feats)
    to_table(base[cat.COHORT_COLUMNS + ["CONJUNTO", "ENRACCTS"]], grouped).to_csv(processed / "shap_s3.csv", index=False)
    global_importance(grouped, df["ENRACCTS"].to_numpy()).to_csv(reports / "shap_s3_importancia_global.csv", index=False)
    pd.concat([df.assign(MOB=6)]).to_csv(processed / "base_estandar.csv", index=False)

    perfil = "Costco | Costco | 02| Young 25-30"
    pd.DataFrame([{"PERFIL": perfil, "cohortes_champ": 12, "cohortes_daria": 12, "tasa_champ": 0.061,
                   "tasa_daria": 0.075, "diferencia_m1": 0.014, "ic_inferior": 0.004, "ic_superior": 0.024,
                   "estimable": True, "concluyente": True, "diferencia_m2": 0.013, "mismo_signo": True,
                   "sugerencia": "r.Reca champ", "motivo": "intervalo excluye cero y los dos métodos coinciden en el signo"},
                  {"PERFIL": "Joy | TMK | 02| Young 25-30", "sugerencia": "Sin evidencia",
                   "motivo": "el perfil no tiene cuentas expuestas en las dos estrategias (fuera del soporte común)"}]
                 ).to_csv(reports / "s4_sugerencia.csv", index=False)
    pd.DataFrame([{"PERFIL": perfil, "tasa_champ": 0.063, "tasa_daria": 0.076}]).to_csv(
        reports / "s4_metodo2_prediccion.csv", index=False)
    pd.DataFrame([{"PERFIL": perfil, "cuentas_expuestas_champ": 2000, "cuentas_expuestas_daria": 1150}]).to_csv(
        reports / "s4_perfiles.csv", index=False)
    return config


def test_sin_artefactos_lista_lo_que_falta(tmp_path):
    config = copy.deepcopy(load_config())
    for key in ("processed_dir", "models_dir", "reports_dir"):
        config["paths"][key] = str(tmp_path / key)
    assert len(list_missing_inputs(config)) == 9


def test_motor_predice_con_reglas_de_consistencia(real_config):
    assert list_missing_inputs(real_config) == []
    engine = RealEngine(real_config)
    perfiles = pd.DataFrame([{**PERFIL, "vintage": 202512, "cuentas_planeadas": 100}, PERFIL_D2, PERFIL_FUERA])
    out = engine.predict(perfiles)
    ok, d2, fuera = out.to_dict("records")
    assert ok["estado"] == "ok" and 0 < ok["tasa_impago"] < 1 and ok["nivel_riesgo"] in ("Bajo", "Medio", "Alto", "Crítico")
    assert ok["monto_total"] == 100 * ok["linea_promedio"]  # S2 = cuentas × S1, exacto
    assert ok["estrategia_sugerida"] == "r.Reca champ" and ok["modelo_s3"] == "s3-prueba"
    assert d2["estado"] == "no_evaluable" and pd.isna(d2["tasa_impago"])
    assert fuera["estado"] == "no_evaluable" and "dominio" in fuera["motivo"]
    # Sin vintage: promedio de los 12 meses de booking.
    assert engine.predict(pd.DataFrame([PERFIL]))["sin_vintage"].iloc[0]


def test_motor_explica_con_shap_aditivo(real_config):
    result = RealEngine(real_config).explain({**PERFIL, "vintage": 202512})
    table = result["contribuciones"]
    assert set(table["clave"]) >= {"producto", "canal", "rango_score", "mes_booking"}
    assert "no establecen relaciones causales" in result["frases"]["nota"]


def test_api_modo_real(real_config):
    client = TestClient(create_app(config=real_config, predictor=RealPredictor(real_config),
                                   llm=lambda m, s=None: (_ for _ in ()).throw(RuntimeError())))
    r = client.post("/predecir", json={"perfiles": [{**PERFIL, "cuentas_planeadas": 10}, PERFIL_D2]})
    assert r.status_code == 200 and r.json()["simulado"] is False
    assert [x["estado"] for x in r.json()["resultados"]] == ["ok", "no_evaluable"]
    e = client.post("/explicar", json=PERFIL).json()
    assert e["estado"] == "ok" and e["contribuciones"] and e["simulado"] is False
    c = client.post("/comparar", json=PERFIL).json()
    assert c["estado"] == "ok" and c["estrategia_sugerida"] == "r.Reca champ" and len(c["tasas"]) == 4
    assert client.post("/comparar", json=PERFIL_FUERA).json()["estado"] == "sin_evidencia"


def test_evidencia_real_c1_c2_c4(real_config):
    c1 = _get_evidence("C1", {"perfil": PERFIL}, real_config)
    assert validate_evidence(c1) == [] and c1["estado"] == "ok" and c1["simulado"] is False
    assert c1["versiones"]["modelo_s3"] == "s3-prueba"
    assert _get_evidence("C1", {"perfil": PERFIL_D2}, real_config)["estado"] == "no_evaluable"
    c2 = _get_evidence("C2", {"variable": "canal"}, real_config)
    assert validate_evidence(c2) == [] and c2["estado"] == "ok" and c2["cifras"]["variables_totales"] == 8
    c4 = _get_evidence("C4", {"perfil": {k: PERFIL[k] for k in ("producto", "canal", "rango_edad")}}, real_config)
    assert validate_evidence(c4) == [] and c4["cifras"]["estrategia_sugerida"] == "r.Reca champ"
    assert c4["frases_base"][0] == "Estrategia sugerida para este perfil: r.Reca champ."
    sin = _get_evidence("C4", {"perfil": {"producto": "Joy", "canal": "TMK", "rango_edad": "02| Young 25-30"}}, real_config)
    assert sin["estado"] == "sin_evidencia"


def test_barrera_aprueba_frases_de_la_evidencia_real(real_config):
    from src.assistant import guard
    for cid, params in [("C1", {"perfil": PERFIL}), ("C2", {"variable": "canal"}),
                        ("C4", {"perfil": {k: PERFIL[k] for k in ("producto", "canal", "rango_edad")}})]:
        paquete = _get_evidence(cid, params, real_config)
        result = guard.check(" ".join(paquete["frases_base"]), paquete)
        assert result.aprobada, (cid, result)


def test_perfiles_del_comparador_bloquea_sin_evidencia(real_config):
    rows = {(p["producto"], p["canal"], p["rango_edad"]): p for p in RealPredictor(real_config).strategy_profiles()}
    assert rows[("Costco", "Costco", "02| Young 25-30")]["disponible"] is True
    assert rows[("Costco", "Costco", "02| Young 25-30")]["resultado"] == "r.Reca champ"
    bloqueado = rows[("Joy", "TMK", "02| Young 25-30")]
    assert bloqueado["disponible"] is False and "soporte común" in bloqueado["motivo"]
    assert rows[("Oro", "F2F", "01| Young < 25")]["disponible"] is False  # no aparece en la ventana


def test_lote_mixto_con_y_sin_cuentas_planeadas(real_config):
    client = TestClient(create_app(config=real_config, predictor=RealPredictor(real_config),
                                   llm=lambda m, s=None: (_ for _ in ()).throw(RuntimeError())))
    r = client.post("/predecir", json={"perfiles": [{**PERFIL, "cuentas_planeadas": 10}, PERFIL]})
    assert r.status_code == 200
    a, b = r.json()["resultados"]
    assert a["monto_total"] == 10 * a["linea_promedio"] and b["monto_total"] is None


def test_dominio_solo_combinaciones_de_entrenamiento(real_config):
    combos = RealPredictor(real_config).domain()
    keys = {(c["familia"], c["segmento_estrategia"], c["producto"], c["canal"]) for c in combos}
    assert ("Recalibration", "Costco", "Costco", "Costco") in keys
    assert ("Recalibration", "Costco", "Joy", "TMK") not in keys  # no aparece al entrenar
    assert all(c["linea"] or c["riesgo"] for c in combos)


# ===== Fases 4B y 4C por la API =====
def _real_client(real_config):
    return TestClient(create_app(config=real_config, predictor=RealPredictor(real_config),
                                 llm=lambda m, s=None: (_ for _ in ()).throw(RuntimeError())))


def test_api_4b_ficha_lote_exportaciones_y_planeador(real_config):
    c = _real_client(real_config)
    ficha = c.post("/ficha", json={**PERFIL, "vintage": 202512, "cuentas_planeadas": 50}).json()
    assert ficha["disponible"] and len(ficha["figuras"]) == 5 and ficha["frase"]
    lote = c.post("/predecir", json={"perfiles": [{**PERFIL, "cuentas_planeadas": 10},
                                                 {**PERFIL, "rango_score": "<130", "cuentas_planeadas": 10}, PERFIL_D2]}).json()
    lote_id = lote["lote_id"]
    g = c.get(f"/lote/{lote_id}/graficas").json()
    assert g["disponible"] and len(g["figuras"]) == 6
    for tipo in ("resultados", "supervision", "explicaciones"):
        r = c.get(f"/lote/{lote_id}/exportar/{tipo}")
        assert r.status_code == 200 and "text/csv" in r.headers["content-type"] and len(r.content) > 50
    assert c.get(f"/lote/{lote_id}/exportar/otro").status_code == 404
    plan = c.get(f"/lote/{lote_id}/planeador").json()
    assert plan["disponible"] and len(plan["figuras"]) == 2 and len(plan["frases"]) == 2
    assert c.get("/lote/no_existe/graficas").status_code == 404


def test_api_4c_monitoreo_sin_salud_dice_que_falta(real_config):
    c = _real_client(real_config)
    m = c.get("/monitoreo").json()
    assert m["disponible"] and "modelo_evaluacion.json" in m["salud_motivo"]
    assert m["salud_modelo"]["reentrenar"] is False
    assert c.get("/contexto").json()["disponible"]


def test_regla_de_certeza_por_monitoreo(real_config):
    from src.serving.engine import _ENGINES
    folder = get_path(real_config, "reports_dir") / "04c_monitoreo_y_planeacion"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "salud_modelo.csv"
    rows = [{"VINTAGE": 202601, "estado": "Estable", "motivo": "todo en rango"},
            {"VINTAGE": 202602, "estado": "Reentrenar o activar reserva", "motivo": "calibración fuera de rango"},
            {"VINTAGE": 202603, "estado": "Sin evidencia suficiente", "motivo": "pocas cuentas"}]
    # El monitoreo del modelo de evaluación (demostración) no activa la regla.
    pd.DataFrame([{**r, "modelo_monitoreado": "s3-prueba (modelo de evaluación)"} for r in rows]).to_csv(path, index=False)
    _ENGINES.clear()
    assert _get_evidence("C1", {"perfil": PERFIL}, real_config)["estado"] == "ok"
    pd.DataFrame([{**r, "modelo_monitoreado": "s3-prueba (modelo publicado)"} for r in rows]).to_csv(path, index=False)
    _ENGINES.clear()
    try:
        c1 = _get_evidence("C1", {"perfil": PERFIL}, real_config)
        assert c1["estado"] == "no_evaluable" and "reentrenar" in c1["motivo"] and validate_evidence(c1) == []
        c3 = _get_evidence("C3", {"dimension": "producto", "valor_a": "Costco", "valor_b": "Platinum"}, real_config)
        assert c3["estado"] != "no_evaluable" or "reentrenar" not in (c3["motivo"] or "")  # C3 no usa S3
        assert _real_client(real_config).get("/estado").json()["salud_modelo"]["reentrenar"] is True
    finally:
        path.unlink()
        _ENGINES.clear()
