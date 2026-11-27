"""Pruebas de la evidencia real (Fase 5A) con DataFrames mínimos escritos a mano.

Las cifras esperadas se reproducen a mano a partir de las tablas de abajo (los cálculos van
en los comentarios). No son datos del proyecto: solo existen en estas pruebas.
"""

import copy
import json

import pandas as pd
import pytest

from src.assistant import guard
from src.evidence import (
    compare_groups,
    explain_profile,
    observed_rates_by,
    suggest_strategy,
    summarize_batch,
    validate_evidence,
    variable_effect,
    vintage_evolution,
)
from src.evidence import batches, inputs
from src.evidence.packaging import amount_text, count_text, level_text, pct_text, pp_text, round_rate
from src.evidence.service import _get_evidence, load_mocks
from src.evidence.sync import check_package, missing_inputs, structure_differences
from src.explain.phrases import NOTA_CAUSALIDAD
from src.utils import get_path, load_config

MOCKS = load_mocks(get_path(load_config(), "mock_dir"))
VERSIONES = {"modelo_s1": "s1/v1", "modelo_s3": "s3/v1", "datos_sha256": "abc123", "horizonte_mob": 6}


def assert_valid(paquete, estado):
    """El paquete cumple el contrato, tiene el estado esperado, es real y pasa la barrera."""
    assert validate_evidence(paquete) == []
    assert json.loads(json.dumps(paquete)) == paquete  # serializable a JSON (lo envía la API)
    assert paquete["estado"] == estado
    assert paquete["simulado"] is False or paquete["consulta_id"] == "C6"
    if estado == "ok":
        result = guard.check(" ".join(paquete["frases_base"]), paquete)
        assert result.aprobada, (result.cifras_sin_respaldo, result.lenguaje_causal)
    else:
        assert paquete["cifras"] == {} and paquete["tablas"] == [] and paquete["frases_base"] == []
        assert paquete["motivo"]


def history_row(vintage, product, channel, mob, enr, over30, strategy="15.Recalibration 2.0"):
    return {"VINTAGE": vintage, "STRATEGY": strategy, "STRATEGY_SEGMENT": "Costco", "PRODUCT": product,
            "CHANNEL": channel, "AGE_TAG": "03| Mature >30", "SCORE_TAG": "151-160", "MOB": mob,
            "ENRACCTS": enr, "OVER30ACCTS": over30, "ACCOUNTS": enr}


# Histórico para C2 y C3.
#   Costco/Costco     202506 MOB 6: 1000 expuestas, 64 en Over30
#   Costco/Branch     202506 MOB 6:  500 expuestas, 32 en Over30
#   Home Depot/Branch 202506 MOB 6:  800 expuestas, 64 en Over30
#   Costco/Costco     202506 MOB 3: fuera (no es MOB 6)
#   Costco/Costco     202605 MOB 6: fuera (202605 no es madura: MOB máximo 4)
HISTORY = pd.DataFrame([
    history_row(202506, "Costco", "Costco", 6, 1000, 64),
    history_row(202506, "Costco", "Branch", 6, 500, 32),
    history_row(202506, "Home Depot", "Branch", 6, 800, 64),
    history_row(202506, "Costco", "Costco", 3, 1100, 30),
    history_row(202605, "Costco", "Costco", 6, 1000, 500, strategy="r.Reca champ"),
])


# ===== Formato de cifras =====
def test_formato_de_cifras():
    assert round_rate(0.06397) == 0.064 and str(round_rate(-0.0001)) == "0.0"
    assert pct_text(0.087) == "8.7%" and pct_text(0.08) == "8.0%"
    assert pp_text(-0.015) == "-1.5"
    assert count_text(41250) == "41,250" and amount_text(41250000.0) == "41,250,000"
    assert amount_text(1234.5) == "1,234.50"
    assert level_text(0.95) == "95" and level_text(0.975) == "97.5"


# ===== C3 =====
def test_c3_costco_contra_home_depot():
    p = compare_groups(HISTORY, "producto", "Costco", "Home Depot", datos_sha256="abc123")
    assert_valid(p, "ok")
    # Costco: (64 + 32) / (1000 + 500) = 96 / 1500 = 0.064; Home Depot: 64 / 800 = 0.08.
    # diferencia = 0.064 − 0.08 = −0.016; cohortes = 2 de Costco + 1 de Home Depot.
    assert p["cifras"] == {"tasa_a": 0.064, "tasa_b": 0.08, "diferencia": -0.016, "cuentas_expuestas_a": 1500,
                           "cuentas_expuestas_b": 800, "cohortes_maduras": 3, "horizonte_meses": 6}
    assert p["tablas"] == [{"nombre": "comparacion_over30_mob6",
                            "columnas": ["producto", "cuentas_expuestas", "cuentas_over30", "tasa_over30"],
                            "filas": [["Costco", 1500, 96, 0.064], ["Home Depot", 800, 64, 0.08]]}]
    assert p["frases_base"] == [
        "En cohortes maduras, la tasa de Over30 a 6 meses es 6.4% en Costco y 8.0% en Home Depot.",
        "La diferencia observada es de -1.6 puntos porcentuales (Costco menos Home Depot).",
        "Es una comparación descriptiva; no indica que el producto cause la diferencia.",
    ]
    assert p["versiones"] == {"datos_sha256": "abc123", "horizonte_mob": 6}
    assert p["parametros"] == {"dimension": "producto", "valor_a": "Costco", "valor_b": "Home Depot"}


def test_c3_por_canal():
    # Branch: (32 + 64) / (500 + 800) = 96 / 1300 = 0.07385 -> 0.074; Costco: 64 / 1000 = 0.064.
    p = compare_groups(HISTORY, "canal", "Branch", "Costco")
    assert_valid(p, "ok")
    assert (p["cifras"]["tasa_a"], p["cifras"]["tasa_b"], p["cifras"]["diferencia"]) == (0.074, 0.064, 0.01)
    assert p["versiones"]["datos_sha256"] == "no_indicado"


def test_c3_misma_estructura_que_el_ejemplo_simulado():
    p = compare_groups(HISTORY, "producto", "Costco", "Home Depot")
    mock = MOCKS["evidencia_c3"]
    assert list(p["cifras"]) == list(mock["cifras"])
    assert [(t["nombre"], t["columnas"]) for t in p["tablas"]] == [(t["nombre"], t["columnas"]) for t in mock["tablas"]]
    assert set(p["versiones"]) == set(mock["versiones"])


@pytest.mark.parametrize("args, texto", [
    (("producto", "Teleton", "Beyond"), "No hay cohortes maduras"),
    (("producto", "Costco", "Teleton"), "Teleton"),
    (("color", "a", "b"), "dimensión"),
    (("producto", "Costco", "Walmart"), "catálogo"),
    (("producto", "Costco", "Costco"), "distintos"),
])
def test_c3_sin_evidencia(args, texto):
    p = compare_groups(HISTORY, *args)
    assert_valid(p, "sin_evidencia")
    assert texto in p["motivo"]


# ===== C5 =====
# Vintage 202506, dos cohortes:
#   cohorte 1, MOB 0..8: expuestas 1000, 990, 980, 970, 960, 950, 940, 930, 920;
#                        Over30 0, 2, 10, 20, 29, 40, 47, 50, 52
#   cohorte 2, solo MOB 0 (500 expuestas, 0) y MOB 6 (460 expuestas, 23)
# Vintage 202605 (MOB máximo 4), MOB 0..4.
EVOLUTION = pd.DataFrame(
    [history_row(202506, "Costco", "Costco", m, e, o) for m, (e, o) in enumerate(
        [(1000, 0), (990, 2), (980, 10), (970, 20), (960, 29), (950, 40), (940, 47), (930, 50), (920, 52)])]
    + [history_row(202506, "Costco", "Branch", 0, 500, 0), history_row(202506, "Costco", "Branch", 6, 460, 23)]
    + [history_row(202605, "Costco", "Costco", m, 100, m, strategy="r.Reca champ") for m in range(5)]
)


def test_c5_evolucion_por_mob():
    p = vintage_evolution(EVOLUTION, 202506, datos_sha256="abc123")
    assert_valid(p, "ok")
    # MOB 6: (47 + 23) / (940 + 460) = 70 / 1400 = 0.05; MOB 0: 1000 + 500 = 1500 expuestas.
    assert p["cifras"] == {"vintage": 202506, "horizonte_meses": 6, "tasa_over30_mob6": 0.05,
                           "mob_maximo_observado": 8, "cuentas_mob0": 1500}
    # Tasas: 0/1500 = 0; 2/990 = 0.00202; 10/980 = 0.0102; 20/970 = 0.0206; 29/960 = 0.0302; 40/950 = 0.0421.
    assert p["tablas"][0]["filas"] == [
        [0, 1500, 0, 0.0], [1, 990, 2, 0.002], [2, 980, 10, 0.01], [3, 970, 20, 0.021],
        [4, 960, 29, 0.03], [5, 950, 40, 0.042], [6, 1400, 70, 0.05],
    ]
    assert p["frases_base"] == [
        "En la vintage 202506, la tasa acumulada de Over30 llega a 5.0% en el MOB 6.",
        "Esta vintage se ha observado hasta el MOB 8.",
    ]
    mock = MOCKS["evidencia_c5"]
    assert list(p["cifras"]) == list(mock["cifras"])
    assert p["tablas"][0]["columnas"] == mock["tablas"][0]["columnas"]


@pytest.mark.parametrize("vintage, texto", [
    (202312, "fuera del rango"), (202701, "fuera del rango"), ("202506", "fuera del rango"),
    (202507, "no tiene filas"), (202605, "hasta el MOB 4"),
])
def test_c5_sin_evidencia(vintage, texto):
    p = vintage_evolution(EVOLUTION, vintage)
    assert_valid(p, "sin_evidencia")
    assert texto in p["motivo"]


# ===== C6 =====
def result_row(**values):
    row = {c: None for c in batches.RESULT_COLUMNS}
    row.update({"modelo_s1": "s1/v1", "modelo_s3": "s3/v1", "datos_sha256": "abc123", "horizonte_mob": 6,
                "simulado": False})
    row.update(values)
    return row


def make_batch(simulado=False, sin_cuentas_p2=False):
    """Lote de 4 perfiles: 3 evaluados (Bajo, Alto, Crítico) y uno no evaluable (DARIA 2.0)."""
    rows = [
        result_row(id_perfil="p1", estado="ok", tasa_impago=0.05, cuentas_planeadas=100, monto_total=1000000.0,
                   nivel_riesgo="Bajo"),
        result_row(id_perfil="p2", estado="ok", tasa_impago=0.10,
                   cuentas_planeadas=None if sin_cuentas_p2 else 300,
                   monto_total=None if sin_cuentas_p2 else 2500000.0, nivel_riesgo="Alto"),
        result_row(id_perfil="p3", estado="ok", tasa_impago=0.20, cuentas_planeadas=100, monto_total=500000.0,
                   nivel_riesgo="Crítico"),
        result_row(id_perfil="p4", estrategia="DARIA 2.0", estado="no_evaluable", cuentas_planeadas=50,
                   monto_total=400000.0, motivo="DARIA 2.0 no es evaluable en riesgo."),
    ]
    df = pd.DataFrame(rows)
    df["simulado"] = simulado
    return df


@pytest.fixture
def clean_batches():
    batches.clear_batches()
    yield
    batches.clear_batches()


def test_c6_resumen_ponderado(clean_batches):
    lote_id = batches.register_batch(make_batch(), "lote_prueba")
    p = summarize_batch(lote_id)
    assert_valid(p, "ok")
    # tasa = (0.05·100 + 0.10·300 + 0.20·100) / (100 + 300 + 100) = 55 / 500 = 0.11
    # monto = 1,000,000 + 2,500,000 + 500,000 + 400,000 = 4,400,000
    assert p["cifras"] == {"perfiles_totales": 4, "perfiles_evaluados": 3, "perfiles_no_evaluables": 1,
                           "monto_total_esperado": 4400000.0, "tasa_media_ponderada": 0.11,
                           "perfiles_riesgo_critico": 1}
    assert p["tablas"][0]["filas"] == [["Bajo", 1], ["Medio", 0], ["Alto", 1], ["Crítico", 1]]
    assert p["frases_base"] == [
        "El lote tiene 4 perfiles; 3 se evaluaron y 1 no es evaluable.",
        "La tasa media ponderada de impago esperada es 11.0% y el monto total esperado es 4,400,000 pesos.",
        "1 perfil tiene riesgo Crítico y requiere revisión.",
    ]
    assert p["versiones"] == VERSIONES
    assert p["simulado"] is False
    mock = MOCKS["evidencia_c6"]
    assert list(p["cifras"]) == list(mock["cifras"])
    assert [(t["nombre"], t["columnas"]) for t in p["tablas"]] == [(t["nombre"], t["columnas"]) for t in mock["tablas"]]


def test_c6_promedio_simple_si_falta_alguna_cuenta(clean_batches):
    lote_id = batches.register_batch(make_batch(sin_cuentas_p2=True))
    p = summarize_batch(lote_id)
    assert_valid(p, "ok")
    # tasa = (0.05 + 0.10 + 0.20) / 3 = 0.1167 -> 0.117; monto = 1,000,000 + 500,000 + 400,000.
    assert p["cifras"]["tasa_media_ponderada"] == 0.117
    assert p["cifras"]["monto_total_esperado"] == 1900000.0
    assert "promedio simple" in p["frases_base"][1]


def test_c6_lote_simulado_se_marca(clean_batches):
    p = summarize_batch(batches.register_batch(make_batch(simulado=True)))
    assert validate_evidence(p) == [] and p["simulado"] is True


def test_c6_lote_inexistente(clean_batches):
    p = summarize_batch("lote_no_existe")
    assert_valid(p, "sin_evidencia")
    assert "lote_no_existe" in p["motivo"]


# ===== C1 =====
PERFIL_C1 = {"estrategia": "r.Reca champ", "segmento_estrategia": "Costco", "producto": "Costco",
             "canal": "Costco", "rango_edad": "02| Young 25-30", "rango_score": "141-150"}
PREDICCION = {"estado": "ok", "motivo": None, "tasa_s3": 0.0874, "nivel_riesgo": "Alto", "confianza": "Media",
              "cuentas_maduras_similares": 640, "linea_promedio_s1": 28500.0}
CONTRIBUCIONES = pd.DataFrame({
    "variable": ["rango_score", "rango_edad", "canal", "estrategia", "producto", "mes_booking", "segmento_estrategia"],
    "valor": ["141-150", "02| Young 25-30", "Costco", "r.Reca champ", "Costco", "6", "Costco"],
    "contribucion": [0.42, 0.18, 0.07, 0.01, -0.11, -0.05, -0.03],
})


def test_c1_ok_igual_en_estructura_y_frases_al_ejemplo():
    p = explain_profile(PERFIL_C1, PREDICCION, CONTRIBUCIONES, VERSIONES)
    assert_valid(p, "ok")
    mock = MOCKS["evidencia_c1"]
    # 0.0874 -> 0.087; con estas contribuciones las frases y la tabla coinciden con el ejemplo.
    assert p["cifras"] == {**mock["cifras"], "tasa_s3": 0.087}
    assert p["tablas"] == mock["tablas"]
    assert p["frases_base"] == mock["frases_base"]
    assert p["frases_base"][-1] == NOTA_CAUSALIDAD
    assert set(p["versiones"]) == set(mock["versiones"])


def test_c1_daria_20_no_evaluable():
    perfil = MOCKS["evidencia_no_evaluable"]["parametros"]["perfil"]
    p = explain_profile(perfil, PREDICCION, CONTRIBUCIONES, VERSIONES)
    assert_valid(p, "no_evaluable")
    assert "DARIA 2.0" in p["motivo"]


def test_c1_fuera_de_dominio_no_evaluable():
    p = explain_profile(PERFIL_C1, {"estado": "no_evaluable", "motivo": None}, None, VERSIONES)
    assert_valid(p, "no_evaluable")
    assert "fuera del dominio" in p["motivo"]


@pytest.mark.parametrize("perfil, prediccion, contribuciones", [
    ({**PERFIL_C1, "canal": "Walmart"}, PREDICCION, CONTRIBUCIONES),
    (PERFIL_C1, None, CONTRIBUCIONES),
    (PERFIL_C1, PREDICCION, CONTRIBUCIONES.iloc[0:0]),
])
def test_c1_sin_evidencia(perfil, prediccion, contribuciones):
    assert_valid(explain_profile(perfil, prediccion, contribuciones, VERSIONES), "sin_evidencia")


# ===== C2 =====
IMPORTANCIA = pd.DataFrame({
    "variable": ["rango_score", "rango_edad", "canal", "producto", "estrategia", "segmento_estrategia", "mes_booking"],
    "importancia": [0.5, 0.3, 0.2, 0.1, 0.05, 0.04, 0.01],
})


def test_tasas_observadas_por_variable():
    rates = observed_rates_by(HISTORY, "canal")
    # Orden del catálogo de canales: Branch antes que Costco.
    assert list(rates["valor"]) == ["Branch", "Costco"]
    assert list(rates["cuentas_expuestas"]) == [1300, 1000]
    assert list(rates["cuentas_over30"]) == [96, 64]
    by_month = observed_rates_by(HISTORY, "mes_booking")
    assert list(by_month["valor"]) == ["6"] and by_month["tasa_observada"].iloc[0] == 160 / 2300


def test_c2_ok():
    rates = observed_rates_by(HISTORY, "canal").assign(shap_medio=[0.04, -0.02])
    p = variable_effect("canal", IMPORTANCIA, rates, VERSIONES)
    assert_valid(p, "ok")
    assert p["cifras"] == {"posicion_importancia": 3, "variables_totales": 7}
    assert p["tablas"][0]["filas"] == [["Branch", 1300, 0.074, 0.04], ["Costco", 1000, 0.064, -0.02]]
    assert p["frases_base"] == [
        "El canal es la variable 3 de 7 por importancia en el modelo de tasa de impago.",
        "Entre los valores de canal mostrados, Branch tiene la tasa observada más alta (7.4%) y Costco la más baja (6.4%).",
        NOTA_CAUSALIDAD,
    ]
    mock = MOCKS["evidencia_c2"]
    assert list(p["cifras"]) == list(mock["cifras"])
    assert [(t["nombre"], t["columnas"]) for t in p["tablas"]] == [(t["nombre"], t["columnas"]) for t in mock["tablas"]]


@pytest.mark.parametrize("variable, importancia, tasas", [
    ("color", IMPORTANCIA, None),
    ("canal", IMPORTANCIA[IMPORTANCIA["variable"] != "canal"], None),
    ("canal", IMPORTANCIA, None),
])
def test_c2_sin_evidencia(variable, importancia, tasas):
    assert_valid(variable_effect(variable, importancia, tasas, VERSIONES), "sin_evidencia")


# ===== C4 =====
PERFIL_C4 = {"producto": "Clasica", "canal": "Branch", "rango_edad": "03| Mature >30"}
S4 = {"diferencia_observada": 0.014, "intervalo_inferior": 0.004, "intervalo_superior": 0.024,
      "nivel_intervalo": 0.95, "diferencia_predicha": 0.013, "tasa_observada_champ": 0.061,
      "tasa_observada_daria": 0.075, "tasa_predicha_champ": 0.063, "tasa_predicha_daria": 0.076,
      "cuentas_ventana": 3150}


def test_c4_sugiere_reca_champ_igual_que_el_ejemplo():
    p = suggest_strategy(PERFIL_C4, S4, VERSIONES)
    assert_valid(p, "ok")
    mock = MOCKS["evidencia_c4"]
    assert p["cifras"] == mock["cifras"]
    assert p["tablas"] == mock["tablas"]
    assert p["frases_base"] == mock["frases_base"]


def test_c4_sugiere_daria_16():
    s4 = {**S4, "diferencia_observada": -0.02, "intervalo_inferior": -0.03, "intervalo_superior": -0.01,
          "diferencia_predicha": -0.018}
    p = suggest_strategy(PERFIL_C4, s4, VERSIONES)
    assert_valid(p, "ok")
    assert p["cifras"]["estrategia_sugerida"] == "DARIA 1.6"
    assert p["frases_base"][1] == ("La tasa de Over30 de DARIA 1.6 es 2.0 puntos porcentuales menor "
                                   "(intervalo de 95%: de -3.0 a -1.0).")


@pytest.mark.parametrize("cambios, texto", [
    ({"intervalo_inferior": -0.002}, "incluye el cero"),
    ({"diferencia_predicha": -0.01}, "no coinciden"),
])
def test_c4_sin_diferencia_concluyente(cambios, texto):
    p = suggest_strategy(PERFIL_C4, {**S4, **cambios}, VERSIONES)
    assert_valid(p, "ok")
    assert p["cifras"]["estrategia_sugerida"] == "Sin diferencia concluyente"
    assert p["frases_base"][0] == "Sin diferencia concluyente entre r.Reca champ y DARIA 1.6 para este perfil."
    assert texto in p["frases_base"][2]


@pytest.mark.parametrize("perfil, s4", [
    ({**PERFIL_C4, "estrategia": "DARIA 2.0"}, S4),
    (PERFIL_C4, {**S4, "estrategia_retadora": "DARIA 2.0"}),
    (PERFIL_C4, {"estado": "no_evaluable", "motivo": "Perfil fuera de dominio."}),
])
def test_c4_no_evaluable(perfil, s4):
    assert_valid(suggest_strategy(perfil, s4, VERSIONES), "no_evaluable")


@pytest.mark.parametrize("perfil, s4", [({"producto": "Clasica"}, S4), (PERFIL_C4, None)])
def test_c4_sin_evidencia(perfil, s4):
    assert_valid(suggest_strategy(perfil, s4, VERSIONES), "sin_evidencia")


# ===== Cargadores y get_evidence en modo real =====
def real_config(tmp_path):
    """Configuración en modo real con datos y modelos en una carpeta temporal."""
    config = copy.deepcopy(load_config())
    config["evidence_mode"] = "real"
    for key in ("raw_data", "processed_dir", "models_dir"):
        config["paths"][key] = str(tmp_path / key)
    return config


def write_inputs(config):
    """Escribe a mano los insumos de las Fases 1–3 con el formato que esperan los cargadores."""
    processed = get_path(config, "processed_dir")
    processed.mkdir(parents=True)
    pd.concat([HISTORY, EVOLUTION]).to_csv(processed / inputs.HISTORY_FILE, index=False, encoding="utf-8")
    pd.DataFrame([{**PERFIL_C1, **PREDICCION}]).to_csv(processed / inputs.PROFILE_PREDICTIONS_FILE, index=False,
                                                        encoding="utf-8")
    CONTRIBUCIONES.assign(**PERFIL_C1).to_csv(processed / inputs.PROFILE_SHAP_FILE, index=False, encoding="utf-8")
    IMPORTANCIA.to_csv(processed / inputs.SHAP_IMPORTANCE_FILE, index=False, encoding="utf-8")
    pd.DataFrame({"variable": ["canal", "canal"], "valor": ["Branch", "Costco"], "shap_medio": [0.04, -0.02]}).to_csv(
        processed / inputs.SHAP_BY_VALUE_FILE, index=False, encoding="utf-8")
    pd.DataFrame([{**PERFIL_C4, **S4}]).to_csv(processed / inputs.S4_FILE, index=False, encoding="utf-8")
    for salida in ("s1", "s3"):
        folder = get_path(config, "models_dir") / salida / "v1"
        folder.mkdir(parents=True)
        (folder.parent / "actual.json").write_text(json.dumps({"version": "v1"}), encoding="utf-8")
        (folder / "metadata.json").write_text(json.dumps({"datos_sha256": "abc123"}), encoding="utf-8")


@pytest.mark.parametrize("consulta_id, fase", [
    ("C1", "Fase 2"), ("C2", "Fase 2"), ("C3", "Fase 1"), ("C4", "Fase 2"), ("C5", "Fase 1"),
])
def test_modo_real_sin_insumos_dice_que_falta(tmp_path, consulta_id, fase):
    with pytest.raises(NotImplementedError, match=fase):
        _get_evidence(consulta_id, {}, real_config(tmp_path))


def test_cargadores_dicen_que_fase_genera_cada_insumo(tmp_path):
    config = real_config(tmp_path)
    get_path(config, "models_dir").mkdir()
    with pytest.raises(FileNotFoundError, match="base_estandar.csv.*Fase 1"):
        inputs.load_history(config)
    with pytest.raises(FileNotFoundError, match="shap_s3_perfiles.csv.*08_shap_perfil"):
        inputs.load_profile_shap(config)
    with pytest.raises(FileNotFoundError, match="s4_por_perfil.csv.*04_s4_sugerencia"):
        inputs.load_s4_results(config)
    with pytest.raises(FileNotFoundError, match="models/s1/actual.json|s1.actual.json"):
        inputs.load_model_versions(config)


def test_modo_real_con_insumos(tmp_path, clean_batches):
    config = real_config(tmp_path)
    write_inputs(config)
    # Sin CSV crudo, datos_sha256 del histórico es el hash de base_estandar.csv.
    expected_hash = inputs.file_sha256(get_path(config, "processed_dir") / inputs.HISTORY_FILE)

    c3 = _get_evidence("C3", {"dimension": "producto", "valor_a": "Costco", "valor_b": "Home Depot"}, config)
    assert_valid(c3, "ok")
    # Costco con HISTORY + EVOLUTION en MOB 6: (64 + 32 + 47 + 23) / (1000 + 500 + 940 + 460) = 166 / 2900.
    assert c3["cifras"]["tasa_a"] == 0.057 and c3["versiones"]["datos_sha256"] == expected_hash

    c5 = _get_evidence("C5", {"vintage": 202506}, config)
    assert_valid(c5, "ok")
    assert c5["cifras"]["tasa_over30_mob6"] == round_rate((47 + 23 + 64 + 32 + 64) / (940 + 460 + 1000 + 500 + 800))

    c1 = _get_evidence("C1", {"perfil": PERFIL_C1}, config)
    assert_valid(c1, "ok")
    assert c1["frases_base"] == MOCKS["evidencia_c1"]["frases_base"]
    assert c1["versiones"] == VERSIONES

    assert_valid(_get_evidence("C1", {"perfil": MOCKS["evidencia_no_evaluable"]["parametros"]["perfil"]}, config),
                 "no_evaluable")
    other = {**PERFIL_C1, "canal": "TMK"}
    assert_valid(_get_evidence("C1", {"perfil": other}, config), "sin_evidencia")

    c2 = _get_evidence("C2", {"variable": "canal"}, config)
    assert_valid(c2, "ok")
    # Con HISTORY + EVOLUTION en MOB 6: Branch (32 + 64 + 23) / (500 + 800 + 460) = 119 / 1760 = 0.0676;
    # Costco (64 + 47) / (1000 + 940) = 111 / 1940 = 0.0572.
    assert c2["tablas"][0]["filas"] == [["Branch", 1760, 0.068, 0.04], ["Costco", 1940, 0.057, -0.02]]

    c4 = _get_evidence("C4", {"perfil": PERFIL_C4}, config)
    assert_valid(c4, "ok")
    assert c4["frases_base"] == MOCKS["evidencia_c4"]["frases_base"]
    assert_valid(_get_evidence("C4", {"perfil": {**PERFIL_C4, "canal": "TMK"}}, config), "sin_evidencia")

    lote_id = batches.register_batch(make_batch())
    assert_valid(_get_evidence("C6", {"lote_id": lote_id}, config), "ok")
    assert_valid(_get_evidence("C6", {"lote_id": "otro"}, config), "sin_evidencia")


def test_modo_real_c7_llama_a_define_term(tmp_path, monkeypatch):
    terms = pytest.importorskip("src.evidence.terms")
    llamadas = []

    def fake_define_term(termino, config=None, k=3):
        llamadas.append(termino)
        return {**MOCKS["evidencia_c7"], "simulado": False}

    monkeypatch.setattr(terms, "define_term", fake_define_term)
    paquete = _get_evidence("C7", {"termino": "GCL"}, real_config(tmp_path))
    assert llamadas == ["GCL"] and validate_evidence(paquete) == []


def test_modo_mock_no_cambia():
    config = copy.deepcopy(load_config())
    config["evidence_mode"] = "mock"
    for nombre, mock in MOCKS.items():
        assert _get_evidence(mock["consulta_id"], mock["parametros"], config) == mock


# ===== Sincronización con data/mock/ (scripts 04–07) =====
def test_estructura_igual_sin_diferencias():
    p = suggest_strategy(PERFIL_C4, S4, VERSIONES)
    assert structure_differences(p, MOCKS["evidencia_c4"]) == []
    assert check_package(p) == []


def test_estructura_detecta_diferencias():
    p = compare_groups(HISTORY, "producto", "Costco", "Home Depot")
    roto = copy.deepcopy(p)
    roto["cifras"].pop("cohortes_maduras")
    roto["cifras"]["extra"] = 1
    roto["cifras"]["tasa_a"] = "alta"
    roto["tablas"][0]["columnas"] = ["producto", "cuentas", "over30", "tasa"]
    roto["versiones"].pop("horizonte_mob")
    diferencias = " | ".join(structure_differences(roto, MOCKS["evidencia_c3"]))
    for texto in ("cifras: faltan cohortes_maduras", "cifras: sobran extra", "cifras['tasa_a']: tipo texto",
                  "tablas['comparacion_over30_mob6']: columnas", "versiones: faltan horizonte_mob"):
        assert texto in diferencias
    assert "estado: real 'sin_evidencia'" in " ".join(
        structure_differences(compare_groups(HISTORY, "producto", "Teleton", "Beyond"), MOCKS["evidencia_c3"]))


def test_check_package_detecta_cifra_sin_respaldo():
    p = compare_groups(HISTORY, "producto", "Costco", "Home Depot")
    p["frases_base"].append("Hay 999 cuentas más.")
    assert any("999" in e for e in check_package(p))


def test_missing_inputs_sin_repetir(tmp_path):
    mensajes = missing_inputs(["C3", "C5", "C6"], real_config(tmp_path))
    assert len(mensajes) == 1 and "base_estandar.csv" in mensajes[0]
