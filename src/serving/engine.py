"""Inferencia real por perfil con los artefactos de las Fases 1–3 (la usan la API y la evidencia).

Qué hace:
    Une, sin recalcular nada que ya exista, las piezas de Luis:
    - S1 y S3 publicados (src/models/predict.py: load_s1, load_s3);
    - las reglas de consistencia (src/consistency/rules.py: dominio, confianza, niveles, S2);
    - SHAP de S3 por variable original y sus frases (src/explain/);
    - la sugerencia de S4 por perfil (reports/03_estrategia_y_explicabilidad/s4_sugerencia.csv).
    Traduce entre las claves en español de los contratos (src/data/profiles.py) y los nombres
    reales de columna.

Insumos (todos los generan las Fases 1–3; si falta uno, FileNotFoundError con qué script lo genera):
    models/s1, models/s3 (actual.json + modelo.json + metadata.json),
    data/processed/s1_modelado.csv y s3_modelado.csv (dominio y perfiles similares),
    data/processed/shap_s3.csv y reports/03_estrategia_y_explicabilidad/shap_s3_importancia_global.csv (C2),
    reports/03_estrategia_y_explicabilidad/s4_sugerencia.csv, s4_metodo2_prediccion.csv y s4_perfiles.csv (S4).

Decisión pendiente de confirmar con Luis — perfiles sin vintage:
    Los modelos usan el mes de booking (derivado de la vintage). La vintage es opcional en la
    entrada de perfiles (PLAN.md 4.1); si no viene, se predice el perfil en los 12 meses y se
    promedia (línea, tasa y contribuciones SHAP, que son aditivas, así que el promedio sigue
    sumando al promedio de la salida). La frase lo indica.
"""

import functools
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data import catalog as cat
from src.data import profiles
from src.utils import get_path

PRODUCED_BY = {
    "s1_modelado.csv": "scripts/02_modelos_prediccion/00_variables_y_particion.py (Fase 2)",
    "s3_modelado.csv": "scripts/02_modelos_prediccion/00_variables_y_particion.py (Fase 2)",
    "shap_s3.csv": "scripts/03_estrategia_y_explicabilidad/06_shap_global.py (Fase 3)",
    "shap_s3_importancia_global.csv": "scripts/03_estrategia_y_explicabilidad/06_shap_global.py (Fase 3)",
    "s4_sugerencia.csv": "scripts/03_estrategia_y_explicabilidad/04_s4_sugerencia_y_validacion.py (Fase 3)",
    "s4_metodo2_prediccion.csv": "scripts/03_estrategia_y_explicabilidad/03_s4_prediccion_escenarios.py (Fase 3)",
    "s4_perfiles.csv": "scripts/03_estrategia_y_explicabilidad/01_ventana_aleatoria.py (Fase 3)",
}

# Variable original de Luis (src/explain/shap_values.VARIABLES) -> clave del perfil o variable del contrato.
VARIABLE_TO_KEY = {
    "STRATEGY": "estrategia", "STRATEGY_SEGMENT": "segmento_estrategia", "PRODUCT": "producto",
    "CHANNEL": "canal", "AGE_TAG": "rango_edad", "SCORE_TAG": "rango_score",
    "FAMILY": "familia", "BOOKING_MONTH": "mes_booking",
}
KEY_TO_VARIABLE = {v: k for k, v in VARIABLE_TO_KEY.items()}
MONTHS = list(range(1, 13))
STATUS_TO_CONTRACT = {"evaluable": "ok"}  # el resto de estados de rules.py -> "no_evaluable"


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Falta {path.name}: lo genera {PRODUCED_BY.get(path.name, 'una fase previa')}.")
    return path


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(_require(path), encoding="utf-8")


def to_real(perfiles: pd.DataFrame) -> pd.DataFrame:
    """Perfiles con claves en español -> columnas reales (STRATEGY, …, SCORE_TAG y VINTAGE si viene)."""
    out = pd.DataFrame({col: perfiles[key].astype(str).str.strip() for key, col in profiles.PERFIL_A_COLUMNA.items()})
    vintage = perfiles["vintage"] if "vintage" in perfiles else pd.Series([None] * len(perfiles))
    out["VINTAGE"] = pd.to_numeric(vintage, errors="coerce").to_numpy()
    return out.reset_index(drop=True)


def representative_vintages(real: pd.DataFrame) -> pd.Series:
    """VINTAGE de cada perfil; si no viene, la más reciente en que existía su estrategia.

    Solo se usa para guardar el perfil en el formato de apply_rules (las gráficas de la 4B piden
    VINTAGE); la predicción de un perfil sin vintage promedia los 12 meses (ver expand_months).
    """
    def latest(strategy: str) -> int:
        allowed = [v for v in profiles.vintages() if strategy in profiles.strategies_for_vintage(v)]
        return max(allowed) if allowed else profiles.VINTAGE_MAX
    return pd.Series([int(v) if pd.notna(v) else latest(s) for v, s in zip(real["VINTAGE"], real["STRATEGY"])],
                     index=real.index)


def expand_months(real: pd.DataFrame) -> pd.DataFrame:
    """Una fila por perfil si trae vintage; 12 filas (una por mes de booking) si no.

    La columna ORIGEN guarda la posición del perfil original, para promediar después.
    VINTAGE de las filas expandidas = 202500 + mes: los modelos solo usan el mes (booking_month).
    """
    rows = []
    for pos, row in real.iterrows():
        months = [None] if pd.notna(row["VINTAGE"]) else MONTHS
        for m in months:
            r = row.to_dict()
            r["VINTAGE"] = int(row["VINTAGE"]) if m is None else 202500 + m
            r["ORIGEN"] = pos
            rows.append(r)
    return pd.DataFrame(rows)


class RealEngine:
    """Inferencia real con los modelos publicados y las salidas de las Fases 2 y 3."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.models_dir = get_path(config, "models_dir")
        self.processed = get_path(config, "processed_dir")
        self.reports = get_path(config, "reports_dir") / "03_estrategia_y_explicabilidad"
        self.horizon = int(config.get("horizon_mob", profiles.HORIZONTE_MOB))

    # ===== Artefactos (carga diferida y en caché) =====
    @functools.cached_property
    def s1(self):
        from src.models.predict import load_s1
        return load_s1(self.models_dir)

    @functools.cached_property
    def s3(self):
        from src.models.predict import load_s3
        return load_s3(self.models_dir)

    @functools.cached_property
    def context(self) -> Dict[str, Any]:
        """Dominio de cada modelo, perfiles similares, umbrales y versiones (como 05_reglas_consistencia.py)."""
        from src.consistency.rules import domain_keys, similar_accounts_table
        s1_frame = _read_csv(self.processed / "s1_modelado.csv")
        s3_frame = _read_csv(self.processed / "s3_modelado.csv")

        def in_final(frame: pd.DataFrame, meta: dict) -> pd.DataFrame:
            return frame[frame["VINTAGE"].isin(meta["vintages"]["modelo_final"])]

        return {
            "domain_s1": domain_keys(in_final(s1_frame, self.s1.metadata)),
            "domain_s3": domain_keys(in_final(s3_frame, self.s3.metadata)),
            "similar": similar_accounts_table(s3_frame),
            "thresholds": {k: float(self.s3.metadata["umbrales_riesgo"][k]) for k in ("p50", "p80", "p95")},
            "s3_frame": s3_frame,
        }

    def versions(self) -> Dict[str, Any]:
        return {"modelo_s1": self.s1.metadata["version"], "modelo_s3": self.s3.metadata["version"],
                "datos_sha256": self.s3.metadata.get("datos_sha256", "no_registrado"), "horizonte_mob": self.horizon}

    @functools.cached_property
    def s4_table(self) -> pd.DataFrame:
        """Por perfil (PRODUCT | CHANNEL | AGE_TAG): sugerencia, intervalo, tasas observadas y predichas, cuentas."""
        decision = _read_csv(self.reports / "s4_sugerencia.csv")
        m2 = _read_csv(self.reports / "s4_metodo2_prediccion.csv")[["PERFIL", "tasa_champ", "tasa_daria"]]
        counts = _read_csv(self.reports / "s4_perfiles.csv")
        counts["cuentas_ventana"] = counts["cuentas_expuestas_champ"] + counts["cuentas_expuestas_daria"]
        out = decision.merge(m2.rename(columns={"tasa_champ": "tasa_pred_champ", "tasa_daria": "tasa_pred_daria"}),
                             on="PERFIL", how="left")
        return out.merge(counts[["PERFIL", "cuentas_ventana"]], on="PERFIL", how="left").set_index("PERFIL")

    # ===== Predicción =====
    def _averaged(self, values: np.ndarray, origin: pd.Series, n: int) -> np.ndarray:
        return pd.Series(values).groupby(origin.to_numpy()).mean().reindex(range(n)).to_numpy()

    def predict(self, perfiles: pd.DataFrame) -> pd.DataFrame:
        """Salida por perfil con las columnas de src.evidence.batches.RESULT_COLUMNS (sin frase_lectura)."""
        from src.consistency.rules import apply_rules
        real = to_real(perfiles)
        expanded = expand_months(real)
        dims = expanded[cat.COHORT_COLUMNS]
        line = self._averaged(self.s1.predict_line(dims), expanded["ORIGEN"], len(real))
        rate = self._averaged(self.s3.predict_rate(dims), expanded["ORIGEN"], len(real))
        ctx = self.context
        planned = pd.to_numeric(perfiles.get("cuentas_planeadas", pd.Series([None] * len(real))), errors="coerce")
        ruled = apply_rules(real.assign(VINTAGE=representative_vintages(real)), line, rate, ctx["thresholds"],
                            ctx["domain_s1"], ctx["domain_s3"], ctx["similar"], self.versions())
        # Línea a centavos antes de S2, para que S2 = cuentas × línea mostrada sea exacto.
        ruled["linea_promedio"] = ruled["linea_promedio"].round(2)
        # S2 solo donde hay cuentas planeadas y línea (src/models/s2.py no acepta vacíos).
        from src.models.s2 import expected_total_amount
        total = np.full(len(real), np.nan)
        has = planned.notna().to_numpy() & ruled["linea_promedio"].notna().to_numpy()
        if has.any():
            total[has] = expected_total_amount(planned.to_numpy()[has].astype(int),
                                               ruled.loc[has, "linea_promedio"].to_numpy())
        ruled["monto_total"] = total
        ruled["cuentas_planeadas"] = planned.to_numpy(dtype=float)
        ruled["sin_vintage"] = real["VINTAGE"].isna().to_numpy()
        # Lote en el formato de apply_rules (nombres reales): lo usan las gráficas y exportaciones de la 4B/4C.
        self.last_ruled = ruled
        out = perfiles.reset_index(drop=True).copy()
        out["linea_promedio"] = ruled["linea_promedio"]
        out["monto_total"] = pd.Series(ruled["monto_total"]).round(2)
        out["tasa_impago"] = ruled["tasa_impago"].round(4)
        out["nivel_riesgo"] = ruled["nivel_riesgo"]
        out["confianza"] = ruled["confianza"]
        out["alerta_revision"] = ruled["alerta"].astype(str) != ""
        out["estado"] = ruled["estado"].map(lambda s: STATUS_TO_CONTRACT.get(s, "no_evaluable"))
        out["motivo"] = [None if e == "ok" else f"{s.capitalize()}: {m}." for e, s, m in
                         zip(out["estado"], ruled["estado"], ruled["motivo"])]
        for key, value in self.versions().items():
            out[key] = value
        s4 = self._s4_rows(real)
        out["estrategia_sugerida"] = s4["sugerencia"].to_numpy()
        out["intervalo_inferior"] = s4["ic_inferior"].round(4).to_numpy()
        out["intervalo_superior"] = s4["ic_superior"].round(4).to_numpy()
        out["sin_vintage"] = real["VINTAGE"].isna().to_numpy()
        out["simulado"] = False
        return out

    def _s4_rows(self, real: pd.DataFrame) -> pd.DataFrame:
        from src.strategy.s4 import NO_EVIDENCE, profile_id
        ids = profile_id(real)
        table = self.s4_table
        found = table.reindex(ids.to_numpy())
        found["sugerencia"] = found["sugerencia"].fillna(NO_EVIDENCE)
        return found.reset_index(drop=True)

    # ===== Explicación (SHAP de S3) =====
    def explain(self, perfil: Dict[str, Any]) -> Dict[str, Any]:
        """Contribuciones SHAP de S3 por variable original, frases de lectura y salida del perfil.

        Devuelve dict con: prediccion (fila de predict), contribuciones (DataFrame variable,
        clave, valor, contribucion) y frases (dict suben/bajan/nota de src.explain.phrases).
        """
        from src.explain.phrases import reading_phrases
        from src.explain.shap_values import VARIABLES, shap_by_variable, variable_values
        from src.features.engineering import build_features
        frame = pd.DataFrame([perfil])
        prediction = self.predict(frame).iloc[0].to_dict()
        if prediction["estado"] != "ok":
            return {"prediccion": prediction, "contribuciones": None, "frases": None}
        expanded = expand_months(to_real(frame))
        grouped = shap_by_variable(self.s3.booster, build_features(expanded[cat.COHORT_COLUMNS]))
        contrib = grouped[VARIABLES].mean(axis=0)
        values = variable_values(expanded[cat.COHORT_COLUMNS]).iloc[0].copy()
        if prediction["sin_vintage"]:
            values["BOOKING_MONTH"] = "promedio de los 12 meses"
        table = pd.DataFrame({"variable": VARIABLES, "clave": [VARIABLE_TO_KEY[v] for v in VARIABLES],
                              "valor": [str(values[v]) for v in VARIABLES],
                              "contribucion": [round(float(contrib[v]), 3) for v in VARIABLES]})
        return {"prediccion": prediction, "contribuciones": table,
                "frases": reading_phrases(contrib.round(3), values)}

    # ===== Efecto de una variable (C2) =====
    def variable_importance(self) -> pd.DataFrame:
        """Importancia global SHAP de S3 con la variable como clave del contrato (canal, producto, …)."""
        imp = _read_csv(self.reports / "shap_s3_importancia_global.csv")
        return imp.assign(variable=imp["variable"].map(VARIABLE_TO_KEY))[["variable", "importancia"]]

    def shap_mean_by_value(self, key: str) -> pd.DataFrame:
        """SHAP medio de S3 por valor de una variable, ponderado por ENRACCTS (de data/processed/shap_s3.csv)."""
        variable = KEY_TO_VARIABLE[key]
        table = _read_csv(self.processed / "shap_s3.csv")
        if variable == "BOOKING_MONTH":
            value = table["VINTAGE"].astype(int).map(cat.booking_month).astype(str)
        elif variable == "FAMILY":
            value = table["STRATEGY"].map(cat.STRATEGY_FAMILY)
        else:
            value = table[variable].astype(str)
        w = table["ENRACCTS"].astype(float)
        num = (table["SHAP_" + variable] * w).groupby(value).sum()
        den = w.groupby(value).sum()
        return pd.DataFrame({"valor": num.index.astype(str), "shap_medio": (num / den).round(3).to_numpy()})

    # ===== Salud del modelo (Fase 4C) =====
    def model_health(self, recent: int = 3) -> Dict[str, Any]:
        """Estado del monitoreo de S3 (reports/04c_monitoreo_y_planeacion/salud_modelo.csv).

        Regla de certeza (CLAUDE.md §4.13): si alguna de las `recent` vintages más recientes con
        evidencia sale "Reentrenar o activar reserva", el modelo de riesgo queda marcado y el asistente
        se abstiene en las consultas que dependen de S3. Sin el archivo no se marca nada: no hay
        evidencia de que el modelo esté mal, y la app avisa que el monitoreo no está disponible.
        """
        from src.monitoring.health import NO_EVIDENCE, RETRAIN
        path = get_path(self.config, "reports_dir") / "04c_monitoreo_y_planeacion" / "salud_modelo.csv"
        if not path.exists():
            return {"disponible": False, "reentrenar": False,
                    "motivo": "El monitoreo del modelo no está disponible en esta máquina (falta salud_modelo.csv)."}
        table = pd.read_csv(path, encoding="utf-8").sort_values("VINTAGE")
        # Solo cuenta el monitoreo del modelo publicado. El del modelo de evaluación (versión de
        # 01_monitoreo_modelo.py con la base sintética) es una demostración: ese modelo no vio DARIA
        # 1.6 y marca "Reentrenar" por perfiles raros, aunque el modelo en uso sí los vio.
        monitored = str(table["modelo_monitoreado"].iloc[0]) if "modelo_monitoreado" in table and len(table) else ""
        if "publicado" not in monitored:
            return {"disponible": True, "reentrenar": False, "modelo_monitoreado": monitored,
                    "motivo": "El monitoreo disponible es del modelo de evaluación (demostración); no se usa para "
                              "decidir si el asistente se abstiene."}
        with_evidence = table[table["estado"] != NO_EVIDENCE].tail(recent)
        flagged = with_evidence[with_evidence["estado"] == RETRAIN]
        if len(flagged):
            row = flagged.iloc[-1]
            return {"disponible": True, "reentrenar": True, "vintage": int(row["VINTAGE"]),
                    "motivo": f"El monitoreo marca el modelo de riesgo para reentrenar (vintage {int(row['VINTAGE'])}: "
                              f"{row['motivo']}). Mientras se revisa, no doy estimaciones de riesgo."}
        latest = table.iloc[-1]
        return {"disponible": True, "reentrenar": False, "modelo_monitoreado": monitored,
                "ultima_vintage": int(latest["VINTAGE"]), "ultimo_estado": str(latest["estado"]), "motivo": None}

    # ===== Estrategia (S4) =====
    def strategy(self, perfil: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Fila de S4 para el perfil (producto, canal, rango de edad) o None si no está en la tabla."""
        from src.strategy.s4 import profile_id
        real = pd.DataFrame([{profiles.PERFIL_A_COLUMNA[k]: perfil[k] for k in profiles.PERFIL_CLAVES_COMPARTIDAS}])
        pid = profile_id(real).iloc[0]
        if pid not in self.s4_table.index:
            return None
        row = self.s4_table.loc[pid].to_dict()
        row["PERFIL"] = pid
        return row


_ENGINES: Dict[str, RealEngine] = {}


def get_engine(config: Dict[str, Any]) -> RealEngine:
    """Motor compartido por proceso: modelos y tablas se cargan una sola vez por configuración."""
    import json
    key = json.dumps(config, sort_keys=True, default=str)
    if key not in _ENGINES:
        _ENGINES[key] = RealEngine(config)
    return _ENGINES[key]


def list_missing_inputs(config: Dict[str, Any]) -> List[str]:
    """Insumos de las Fases 1–3 que faltan para el modo real (vacía si están todos)."""
    models, processed = get_path(config, "models_dir"), get_path(config, "processed_dir")
    reports = get_path(config, "reports_dir") / "03_estrategia_y_explicabilidad"
    from src.models.registry import current
    missing = []
    for name in ("s1", "s3"):
        found = current(models, name)
        if found is None or not (found[0] / "modelo.json").exists():
            missing.append(f"models/{name}/<versión publicada>/modelo.json (Fase 2; el binario no va a git: cópialo de la máquina de Luis; no vuelvas a entrenar, porque saldría otra versión)")
    for path in [processed / "s1_modelado.csv", processed / "s3_modelado.csv", processed / "shap_s3.csv",
                 reports / "shap_s3_importancia_global.csv", reports / "s4_sugerencia.csv",
                 reports / "s4_metodo2_prediccion.csv", reports / "s4_perfiles.csv"]:
        if not path.exists():
            missing.append(f"{path.name}: {PRODUCED_BY[path.name]}; cópialo de Luis o, si ya tienes sus modelos, corre ese script")
    return missing
