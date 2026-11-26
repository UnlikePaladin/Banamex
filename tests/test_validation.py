"""Pruebas de src/data/validation.py: lectura del CSV, perfiles e histórico.

Los datos son filas mínimas escritas a mano dentro de la prueba (no son datos del proyecto):
un caso válido y, a partir de él, un caso roto a propósito por cada regla.
"""

from typing import Callable, Dict, List, Optional

import pandas as pd
import pytest

from src.data import catalog, validation as v

# ===== Utilidades =====


def _csv_bytes(rows: List[Dict[str, object]], columns: Optional[List[str]] = None) -> bytes:
    """Escribe filas (dicts) como CSV UTF-8 en memoria."""
    return pd.DataFrame(rows, columns=columns).to_csv(index=False).encode("utf-8")


def _rules(findings, severidad: Optional[str] = None) -> set:
    return {f["regla"] for f in findings if severidad is None or f["severidad"] == severidad}


def _only(findings, regla: str) -> list:
    return [f for f in findings if f["regla"] == regla]


# ===== read_csv_bytes =====


def test_lee_csv_valido_como_texto_y_acepta_bom():
    data = "\ufeffa,b\n 1 ,x\n2,\n".encode("utf-8")
    df, findings = v.read_csv_bytes(data)
    assert findings == []
    assert list(df.columns) == ["a", "b"]
    assert df["a"].tolist() == [" 1 ", "2"] and df["b"].tolist() == ["x", ""]


def test_rechaza_tamano_excedido():
    df, findings = v.read_csv_bytes(b"a\n" + b"1\n" * (1024 * 1024), max_mb=1)
    assert df is None and _rules(findings) == {"tamano_archivo"}
    assert v.has_blocking(findings)


def test_rechaza_utf8_invalido():
    df, findings = v.read_csv_bytes("estrategia\nr.Reca champ\nCampaña\n".encode("latin-1"))
    assert df is None and _rules(findings) == {"codificacion"}
    assert findings[0]["fila"] == 3


@pytest.mark.parametrize("data, regla", [
    (b"", "archivo_vacio"),
    (b"  \n\n", "archivo_vacio"),
    (b"a,b\n", "archivo_sin_filas"),
    (b"a,b\n1,2\n3,4,5\n", "formato_csv"),
    (b"a,b\n1,2,3\n3,4\n", "formato_csv"),
    (b"a;b\n1;2\n", "formato_csv"),
    (b"a,b,a\n1,2,3\n", "columna_repetida"),
])
def test_rechaza_archivos_no_legibles(data, regla):
    df, findings = v.read_csv_bytes(data)
    assert df is None and _rules(findings) == {regla}


def test_lineas_vacias_al_final_se_ignoran_y_las_de_en_medio_se_conservan():
    df, findings = v.read_csv_bytes(b"a,b\n1,2\n\n3,4\n\n\n")
    assert findings == [] and len(df) == 3  # la fila vacía de en medio conserva la numeración


# ===== Perfiles =====

PERFIL_A = {"estrategia": "r.Reca champ", "segmento_estrategia": "Costco", "producto": "Costco", "canal": "Costco",
            "rango_edad": "02| Young 25-30", "rango_score": "141-150"}
PERFIL_B = {"estrategia": "DARIA 1.6", "segmento_estrategia": "AAC On Us", "producto": "Oro", "canal": "Branch",
            "rango_edad": "03| Mature >30", "rango_score": "e.170-174"}


def _profiles(rows, columns=None):
    df, findings = v.read_csv_bytes(_csv_bytes(rows, columns))
    assert df is not None, findings
    return v.validate_profiles(df)


def test_perfiles_validos_minimos_generan_id_y_tipos():
    clean, findings, dropped = _profiles([PERFIL_A, PERFIL_B])
    assert findings == [] and dropped == []
    assert clean["id_perfil"].tolist() == ["P0001", "P0002"]
    assert list(clean.columns) == ["id_perfil"] + catalog.PERFIL_CLAVES + ["vintage", "cuentas_planeadas"]
    assert str(clean["vintage"].dtype) == "Int64" and str(clean["cuentas_planeadas"].dtype) == "Int64"
    assert clean["vintage"].isna().all()


def test_perfiles_con_opcionales_y_espacios():
    rows = [{**PERFIL_A, "id_perfil": "A-1", "vintage": "202512", "cuentas_planeadas": "1500"},
            {**PERFIL_B, "segmento_estrategia": " AAC On Us ", "id_perfil": "A-2", "vintage": "", "cuentas_planeadas": ""}]
    clean, findings, _ = _profiles(rows)
    assert findings == []
    assert clean["id_perfil"].tolist() == ["A-1", "A-2"]
    assert clean["segmento_estrategia"].tolist() == ["Costco", "AAC On Us"]
    assert clean["vintage"].tolist()[0] == 202512 and pd.isna(clean["vintage"].iloc[1])
    assert clean["cuentas_planeadas"].tolist()[0] == 1500


def test_perfiles_aceptan_nombres_reales_y_descartan_no_declaradas():
    real = {catalog.PERFIL_A_COLUMNA[k]: val for k, val in PERFIL_A.items()}
    clean, findings, dropped = _profiles([{**real, "VINTAGE": "202608", "comentario": "hola"}])
    assert clean is not None and dropped == ["comentario"]
    assert _rules(findings) == {"columna_no_declarada"} and findings[0]["severidad"] == v.AVISO
    assert clean.loc[0, "estrategia"] == "r.Reca champ" and clean.loc[0, "vintage"] == 202608
    assert "comentario" not in clean.columns


@pytest.mark.parametrize("cambio, regla, columna", [
    ({"canal": ""}, "valor_faltante", "canal"),
    ({"producto": "Inexistente"}, "fuera_de_catalogo", "producto"),
    ({"segmento_estrategia": "AAC On Us"}, "familia_estrategia", "segmento_estrategia"),
    ({"rango_score": "a.<=154"}, "familia_estrategia", "rango_score"),
    ({"vintage": "209901"}, "vintage_invalida", "vintage"),
    ({"vintage": "202512.5"}, "vintage_invalida", "vintage"),
    ({"vintage": "202401"}, "estrategia_vintage", "estrategia"),
    ({"cuentas_planeadas": "-1"}, "cuentas_planeadas_invalida", "cuentas_planeadas"),
    ({"cuentas_planeadas": "1.5"}, "cuentas_planeadas_invalida", "cuentas_planeadas"),
    ({"cuentas_planeadas": "mil"}, "cuentas_planeadas_invalida", "cuentas_planeadas"),
])
def test_perfil_roto_por_regla(cambio, regla, columna):
    rows = [{**PERFIL_A, "vintage": "", "cuentas_planeadas": ""}, {**PERFIL_A, "vintage": "", "cuentas_planeadas": "", **cambio}]
    clean, findings, _ = _profiles(rows)
    assert clean is None
    assert _rules(findings, v.BLOQUEANTE) == {regla}
    hallazgo = _only(findings, regla)[0]
    assert hallazgo["fila"] == 3 and hallazgo["columna"] == columna
    assert hallazgo["que_fallo"] and hallazgo["que_hacer"]


def test_perfil_columna_faltante():
    row = {k: val for k, val in PERFIL_A.items() if k != "rango_score"}
    clean, findings, _ = _profiles([row])
    assert clean is None and _rules(findings) == {"columna_faltante"}
    assert findings[0]["columna"] == "rango_score" and findings[0]["fila"] == 1


def test_perfil_columna_repetida_con_nombre_real():
    clean, findings, _ = _profiles([{**PERFIL_A, "PRODUCT": "Oro"}])
    assert clean is None and "columna_repetida" in _rules(findings, v.BLOQUEANTE)


def test_perfil_id_repetido_y_faltante():
    rows = [{**PERFIL_A, "id_perfil": "X"}, {**PERFIL_B, "id_perfil": "X"}, {**PERFIL_A, "id_perfil": ""}]
    clean, findings, _ = _profiles(rows)
    assert clean is None
    repetidos = _only(findings, "id_perfil_repetido")
    assert [h["fila"] for h in repetidos] == [2, 3] and "fila(s) 3" in repetidos[0]["que_fallo"]
    assert [h["fila"] for h in _only(findings, "valor_faltante")] == [4]


def test_perfiles_coinciden_con_catalog_validate_profile():
    """Una fila tiene bloqueantes en validate_profiles si y solo si catalog.validate_profile da errores."""
    casos = [PERFIL_A, PERFIL_B, {**PERFIL_A, "producto": "X"}, {**PERFIL_B, "rango_score": "190+"},
             {**PERFIL_A, "segmento_estrategia": "Affluent"}, {**PERFIL_B, "canal": "Costco"}]
    for caso in casos:
        clean, findings, _ = _profiles([caso])
        assert (clean is None) == bool(catalog.validate_profile(caso)), caso


def test_agrupa_hallazgos_por_regla():
    rows = [{**PERFIL_A, "producto": "X"}] * 25
    df, _ = v.read_csv_bytes(_csv_bytes(rows))
    _, findings, _ = v.validate_profiles(df, max_rows=5)
    catalogo = _only(findings, "fuera_de_catalogo")
    assert len(catalogo) == 6
    assert [h["fila"] for h in catalogo[:5]] == [2, 3, 4, 5, 6]
    assert catalogo[5]["fila"] is None and "25" in catalogo[5]["que_fallo"]


# ===== Histórico =====

MEDIDAS = ["ACCOUNTS", "CREDITLINESAMTS", "ENRACCTS", "ENRAMTS", "OVER30ACCTS", "OVER30AMTS", "GCLAMTS",
           "NCLAMTS", "RECOVERYAMTS", "REVENUE", "EXPENSES_ACQ", "EXPENSES_ECM_VAR", "EXPENSES_ECM_FIX", "EXPENSES_TOTAL"]


def _hist_row(vintage, strategy, segment, product, channel, age, score, mob, over30, revenue) -> Dict[str, object]:
    """Una fila histórica coherente: NCL = GCL − recuperación y total = ACQ + VAR + FIX (ACQ solo en MOB 0)."""
    acq = 50.0 if mob == 0 else 0.0
    return {"VINTAGE": vintage, "STRATEGY": strategy, "STRATEGY_SEGMENT": segment, "PRODUCT": product,
            "CHANNEL": channel, "AGE_TAG": age, "SCORE_TAG": score, "MOB": mob,
            "ACCOUNTS": 100, "CREDITLINESAMTS": 2500000, "ENRACCTS": 80, "ENRAMTS": 400000.5,
            "OVER30ACCTS": over30, "OVER30AMTS": 1000.25 * over30, "GCLAMTS": 500.1, "NCLAMTS": 400.05,
            "RECOVERYAMTS": 100.05, "REVENUE": revenue, "EXPENSES_ACQ": acq, "EXPENSES_ECM_VAR": 10.5,
            "EXPENSES_ECM_FIX": 5.25, "EXPENSES_TOTAL": acq + 10.5 + 5.25}


def _history_rows() -> List[Dict[str, object]]:
    """Dos cohortes: una Recalibration con MOB 0–1 (vintage 202608) y una DARIA con MOB 0–2 (vintage 202512)."""
    a = ("r.Reca champ", "Costco", "Costco", "Costco", "02| Young 25-30", "141-150")
    b = ("DARIA 1.6", "AAC On Us", "Oro", "Branch", "03| Mature >30", "e.170-174")
    return [_hist_row(202608, *a, 0, 0, 10.0), _hist_row(202608, *a, 1, 2, 20.0),
            _hist_row(202512, *b, 0, 0, 5.0), _hist_row(202512, *b, 1, 1, 7.5), _hist_row(202512, *b, 2, 3, 9.0)]


def _history(rows, columns=None):
    df, findings = v.read_csv_bytes(_csv_bytes(rows, columns))
    assert df is not None, findings
    return v.validate_history(df)


def test_historico_valido_minimo():
    clean, findings, dropped = _history(_history_rows())
    assert findings == [] and dropped == []
    reals, _, _ = v._dictionary_spec()
    assert list(clean.columns) == list(reals) and len(clean) == 5
    assert clean["VINTAGE"].dtype == "int64" and clean["MOB"].dtype == "int64"
    assert clean["ENRAMTS"].dtype == "float64" and clean["STRATEGY"].tolist()[0] == "r.Reca champ"


def test_historico_con_alias_dummi_se_renombra_a_reales():
    _, aliases, _ = v._dictionary_spec()
    to_alias = {real: alias for alias, real in aliases}
    rows = [{to_alias.get(k, k): val for k, val in row.items()} for row in _history_rows()]
    assert v.detect_column_naming(rows[0].keys()) == "alias"
    assert v.detect_column_naming(_history_rows()[0].keys()) == "reales"
    clean, findings, _ = _history(rows)
    assert findings == [] and "PRODUCT" in clean.columns and "dummi6" not in clean.columns


def test_historico_encabezado_mixto_avisa():
    rows = [{("dummi6" if k == "PRODUCT" else k): val for k, val in row.items()} for row in _history_rows()]
    clean, findings, _ = _history(rows)
    assert clean is not None and _rules(findings) == {"encabezado_mixto"}


def test_historico_descarta_columnas_no_declaradas_y_filas_vacias():
    rows = [{**row, "COMENTARIO": "x"} for row in _history_rows()]
    data = _csv_bytes(rows) + b"," * 22 + b"\n" + _csv_bytes([rows[0]]).split(b"\n", 1)[1].replace(b"202608", b"202607")
    df, _ = v.read_csv_bytes(data)
    clean, findings, dropped = v.validate_history(df)
    assert dropped == ["COMENTARIO"] and "COMENTARIO" not in clean.columns
    assert _rules(findings) == {"columna_no_declarada", "fila_vacia"}
    assert _only(findings, "fila_vacia")[0]["fila"] == 7 and len(clean) == 6


def test_historico_tolerancia_pequena_se_acepta():
    rows = _history_rows()
    rows[0]["NCLAMTS"] = 400.05 + 0.01
    rows[1]["EXPENSES_TOTAL"] = rows[1]["EXPENSES_TOTAL"] - 0.02
    clean, findings, _ = _history(rows)
    assert clean is not None and findings == []


def _set(i: int, **cambios) -> Callable[[List[Dict]], None]:
    """Mutación que cambia columnas de la fila i (posición 0 = fila 2 del CSV)."""
    def apply(rows):
        rows[i].update(cambios)
    return apply


def _drop_col(col: str) -> Callable[[List[Dict]], None]:
    def apply(rows):
        for row in rows:
            row.pop(col)
    return apply


def _duplicate(i: int) -> Callable[[List[Dict]], None]:
    def apply(rows):
        rows.append(dict(rows[i]))
    return apply


def _acq_en_mob_1(rows):
    rows[1]["EXPENSES_ACQ"] = 50.0
    rows[1]["EXPENSES_TOTAL"] = 50.0 + 10.5 + 5.25


# (mutación, regla, severidad, fila esperada del primer hallazgo, columna esperada)
CASOS_HISTORICO = [
    (_duplicate(0), "llave_repetida", v.BLOQUEANTE, 2, None),
    (_drop_col("REVENUE"), "columna_faltante", v.BLOQUEANTE, 1, "REVENUE"),
    (_set(1, CHANNEL=""), "valor_faltante", v.BLOQUEANTE, 3, "CHANNEL"),
    (_set(1, ACCOUNTS=""), "valor_faltante", v.BLOQUEANTE, 3, "ACCOUNTS"),
    (_set(1, PRODUCT="Inexistente"), "fuera_de_catalogo", v.BLOQUEANTE, 3, "PRODUCT"),
    (_set(1, AGE_TAG="Joven"), "fuera_de_catalogo", v.BLOQUEANTE, 3, "AGE_TAG"),
    (_set(2, STRATEGY="r.Reca champ"), "familia_estrategia", v.BLOQUEANTE, 4, "STRATEGY_SEGMENT"),
    (_set(0, SCORE_TAG="a.<=154"), "familia_estrategia", v.BLOQUEANTE, 2, "SCORE_TAG"),
    (_set(0, STRATEGY="15.Recalibration 2.0"), "estrategia_vintage", v.BLOQUEANTE, 2, "STRATEGY"),
    (_set(1, MOB=5), "mob_mayor_al_posible", v.BLOQUEANTE, 3, "MOB"),
    (_set(1, MOB=40), "fuera_de_rango", v.BLOQUEANTE, 3, "MOB"),
    (_set(1, ACCOUNTS=-1), "fuera_de_rango", v.BLOQUEANTE, 3, "ACCOUNTS"),
    (_set(1, ENRAMTS=1e15), "fuera_de_rango", v.BLOQUEANTE, 3, "ENRAMTS"),
    (_set(1, VINTAGE=202301), "fuera_de_rango", v.BLOQUEANTE, 3, "VINTAGE"),
    (_set(1, ENRAMTS="abc"), "valor_no_numerico", v.BLOQUEANTE, 3, "ENRAMTS"),
    (_set(1, MOB="0.5"), "valor_no_entero", v.BLOQUEANTE, 3, "MOB"),
    (_set(1, VINTAGE=202513), "vintage_invalida", v.BLOQUEANTE, 3, "VINTAGE"),
    (_set(1, NCLAMTS=401.05), "ncl_inconsistente", v.BLOQUEANTE, 3, "NCLAMTS"),
    (_set(1, EXPENSES_TOTAL=100.0), "gastos_total_inconsistente", v.BLOQUEANTE, 3, "EXPENSES_TOTAL"),
    (_acq_en_mob_1, "gasto_adquisicion_mob", v.BLOQUEANTE, 3, "EXPENSES_ACQ"),
    (_set(4, OVER30ACCTS=90), "over30_mayor_enr", v.AVISO, 6, "OVER30ACCTS"),
    (_set(4, OVER30ACCTS=0), "acumulado_baja", v.AVISO, 6, "OVER30ACCTS"),
    (_set(1, REVENUE=1.0), "acumulado_baja", v.AVISO, 3, "REVENUE"),
]


@pytest.mark.parametrize("mutate, regla, severidad, fila, columna", CASOS_HISTORICO,
                         ids=[f"{c[1]}-{c[4]}" for c in CASOS_HISTORICO])
def test_historico_roto_por_regla(mutate, regla, severidad, fila, columna):
    rows = _history_rows()
    mutate(rows)
    clean, findings, _ = _history(rows)
    assert _rules(findings) == {regla}, findings
    hallazgo = _only(findings, regla)[0]
    assert hallazgo["severidad"] == severidad
    assert hallazgo["fila"] == fila and hallazgo["columna"] == columna
    assert hallazgo["que_fallo"] and hallazgo["que_hacer"]
    # Los bloqueantes impiden la carga; los avisos devuelven la tabla limpia.
    assert (clean is None) == (severidad == v.BLOQUEANTE)


def test_historico_llave_repetida_marca_ambas_filas():
    rows = _history_rows()
    rows.append(dict(rows[3]))
    _, findings, _ = _history(rows)
    repetidas = _only(findings, "llave_repetida")
    assert [h["fila"] for h in repetidas] == [5, 7] and "fila(s) 7" in repetidas[0]["que_fallo"]


def test_historico_acumulado_baja_compara_con_mob_anterior():
    rows = _history_rows()
    rows[4]["OVER30ACCTS"] = 0  # cohorte DARIA: 0, 1, 0
    _, findings, _ = _history(rows)
    texto = _only(findings, "acumulado_baja")[0]["que_fallo"]
    assert "MOB 1 (fila 5)" in texto and "MOB 2" in texto


def test_historico_normaliza_espacios_del_diccionario():
    rows = _history_rows()
    for row in rows[2:]:
        row["STRATEGY_SEGMENT"] = "AAC Off Us Non-Payroll "
    clean, findings, _ = _history(rows)
    assert findings == [] and clean["STRATEGY_SEGMENT"].iloc[2] == "AAC Off Us Non-Payroll"


# ===== Utilidades del reporte =====


def test_has_blocking_y_findings_to_frame():
    avisos = [v._finding("x", v.AVISO, "a", "b", fila=3, columna="c")]
    assert not v.has_blocking(avisos) and not v.has_blocking([])
    hallazgos = avisos + [v._finding("y", v.BLOQUEANTE, "a", "b")]
    assert v.has_blocking(hallazgos)
    frame = v.findings_to_frame(hallazgos)
    assert list(frame.columns) == v.FINDING_COLUMNS and str(frame["fila"].dtype) == "Int64"
    assert frame["fila"].tolist()[0] == 3 and pd.isna(frame["fila"].iloc[1])
    assert list(v.findings_to_frame([]).columns) == v.FINDING_COLUMNS
