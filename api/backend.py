"""Lógica de los servicios de la API: predicción, explicación y comparación de estrategias.

Dos modos (prediction_mode en configs/config.json):
    - "mock" (tarea 4.2): resultados de ejemplo con el formato final, para que la app y el
      agente no esperen a los modelos. Las cifras son INVENTADAS a propósito, deterministas
      (se derivan de un hash del perfil, así el mismo perfil da siempre lo mismo) y todo
      resultado lleva simulado = true. No describen ningún dato real.
    - "real" (tarea 4.3): usa los modelos publicados en models/<salida>/actual.json. Mientras
      las Fases 2 y 3 no publiquen modelos, responde con un error claro (HTTP 503).

Las frases de lectura se generan por plantilla (sin modelo de lenguaje).
"""

import hashlib
import math
import json
from typing import Any, Dict, List, Optional

import pandas as pd

from src.data import profiles
from src.evidence import get_evidence
from src.evidence.batches import RESULT_COLUMNS
from src.utils import get_path

NOTA_SHAP = "Estas explicaciones describen cómo usa las variables el modelo; no establecen relaciones causales."
SIN_DIFERENCIA = "Sin diferencia concluyente"
VERSIONES_SIMULADAS = {"modelo_s1": "s1/simulado", "modelo_s3": "s3/simulado", "datos_sha256": "simulado",
                       "horizonte_mob": profiles.HORIZONTE_MOB}
# Umbrales de riesgo SIMULADOS (los reales son P50, P80 y P95 de la tasa histórica ponderada,
# y los calcula la Fase 3 en el metadata.json de S3).
UMBRALES_SIMULADOS = {"p50": 0.06, "p80": 0.085, "p95": 0.10}


class ModelsNotPublished(RuntimeError):
    """No hay modelos publicados (models/<salida>/actual.json) para el modo real."""


# ===== Utilidades comunes =====
def risk_level(rate: float, thresholds: Dict[str, float]) -> str:
    """Nivel de riesgo: Bajo hasta P50; Medio P50–P80; Alto P80–P95; Crítico sobre P95."""
    if rate <= thresholds["p50"]:
        return "Bajo"
    if rate <= thresholds["p80"]:
        return "Medio"
    if rate <= thresholds["p95"]:
        return "Alto"
    return "Crítico"


def fmt_money(value: float) -> str:
    return f"{value:,.0f}"


def fmt_pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def reading_phrase(row: Dict[str, Any]) -> str:
    """Frase de lectura en español por plantilla, sin lenguaje causal."""
    parts = []
    row = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}
    if row.get("linea_promedio") is not None:
        parts.append(f"Línea promedio esperada: {fmt_money(row['linea_promedio'])} pesos por cuenta")
    if row.get("monto_total") is not None:
        parts.append(f"monto total para {row['cuentas_planeadas']:,} cuentas: {fmt_money(row['monto_total'])} pesos")
    if row["estado"] == "ok":
        parts.append(f"tasa de impago esperada a {row['horizonte_mob']} meses: {fmt_pct(row['tasa_impago'])} "
                     f"(riesgo {row['nivel_riesgo']}, confianza {row['confianza']})")
    text = "; ".join(parts) + "."
    if row["estado"] != "ok":
        text += f" Riesgo no evaluable: {row['motivo']}"
    if row.get("alerta_revision"):
        text += " Riesgo Crítico: se recomienda revisión del perfil (no es una decisión de aprobación)."
    return text[0].upper() + text[1:]


def published_models(config: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """Versión publicada de cada modelo (models/<salida>/actual.json) o None si no hay."""
    out = {}
    for name in ("s1", "s3"):
        path = get_path(config, "models_dir") / name / "actual.json"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                out[name] = json.load(f).get("version")
        else:
            out[name] = None
    return out


def _all_shared_profiles() -> List[tuple]:
    """Todas las combinaciones producto × canal × rango de edad del catálogo, en su orden."""
    return [(p, c, e) for p in profiles.PRODUCTOS for c in profiles.CANALES for e in profiles.RANGOS_EDAD]


# ===== Modo simulado =====
def _hash_numbers(perfil: Dict[str, Any], n: int = 4) -> List[float]:
    """n números en [0, 1) derivados del SHA-256 del perfil (deterministas, sin semilla global)."""
    key = json.dumps({k: perfil.get(k) for k in profiles.PERFIL_CLAVES}, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return [int.from_bytes(digest[4 * i:4 * i + 4], "big") / 2 ** 32 for i in range(n)]


class MockPredictor:
    """Resultados simulados con el formato final (tarea 4.2). Cifras inventadas a propósito."""

    simulado = True

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def predict_one(self, perfil: Dict[str, Any]) -> Dict[str, Any]:
        u_rate, u_line, u_conf, u_strat = _hash_numbers(perfil)
        row: Dict[str, Any] = {k: perfil.get(k) for k in RESULT_COLUMNS}
        row.update(VERSIONES_SIMULADAS, simulado=True, motivo=None, alerta_revision=False)
        # Línea simulada entre 15,000 y 35,000 pesos, redondeada a cientos.
        row["linea_promedio"] = float(round(15000 + 20000 * u_line, -2))
        cuentas = perfil.get("cuentas_planeadas")
        row["monto_total"] = float(cuentas * row["linea_promedio"]) if cuentas is not None else None
        if perfil["estrategia"] in profiles.ESTRATEGIAS_NO_EVALUABLES_RIESGO:
            row.update(estado="no_evaluable", tasa_impago=None, nivel_riesgo=None, confianza=None,
                       estrategia_sugerida=None, intervalo_inferior=None, intervalo_superior=None,
                       motivo=f"{perfil['estrategia']} solo tiene MOB 0 y 1: todavía no hay desempeño de riesgo a 6 meses.")
        else:
            rate = round(0.03 + 0.09 * u_rate, 3)
            level = risk_level(rate, UMBRALES_SIMULADOS)
            row.update(estado="ok", tasa_impago=rate, nivel_riesgo=level, alerta_revision=level == "Crítico",
                       confianza=["Alta", "Media", "Baja"][int(u_conf * 3)])
            row.update(self._strategy(u_strat))
        row["frase_lectura"] = reading_phrase(row)
        return row

    @staticmethod
    def _strategy(u: float) -> Dict[str, Any]:
        if u < 0.4:
            return {"estrategia_sugerida": "r.Reca champ", "intervalo_inferior": 0.004, "intervalo_superior": 0.024}
        if u < 0.6:
            return {"estrategia_sugerida": "DARIA 1.6", "intervalo_inferior": -0.021, "intervalo_superior": -0.003}
        return {"estrategia_sugerida": SIN_DIFERENCIA, "intervalo_inferior": -0.006, "intervalo_superior": 0.011}

    def predict(self, perfiles: pd.DataFrame) -> pd.DataFrame:
        rows = [self.predict_one(p) for p in perfiles.to_dict("records")]
        return pd.DataFrame(rows, columns=RESULT_COLUMNS)

    def explain(self, perfil: Dict[str, Any]) -> Dict[str, Any]:
        """Explicación SHAP simulada: contribuciones del ejemplo C1 de data/mock/."""
        if perfil["estrategia"] in profiles.ESTRATEGIAS_NO_EVALUABLES_RIESGO:
            return {"perfil": perfil, "estado": "no_evaluable", "simulado": True, "versiones": VERSIONES_SIMULADAS,
                    "motivo": f"{perfil['estrategia']} no tiene desempeño de riesgo a 6 meses."}
        pred = self.predict_one(perfil)
        mock = get_evidence("C1", perfil={k: perfil[k] for k in profiles.PERFIL_CLAVES})
        table = mock["tablas"][0]
        contributions = [dict(zip(table["columnas"], fila)) for fila in table["filas"]]
        # Los valores de cada variable se toman del perfil pedido; las contribuciones son del ejemplo.
        for c in contributions:
            if c["variable"] in perfil:
                c["valor"] = str(perfil[c["variable"]])
        ups = [profiles.VARIABLES_ENTRADA[c["variable"]] for c in contributions if c["direccion"] == "sube"][:3]
        downs = [profiles.VARIABLES_ENTRADA[c["variable"]] for c in contributions if c["direccion"] == "baja"][:3]
        frases = [f"Tasa de impago estimada a 6 meses: {fmt_pct(pred['tasa_impago'])}, riesgo {pred['nivel_riesgo']}.",
                  "Los factores que más suben la tasa estimada son: " + ", ".join(ups) + ".",
                  "Los factores que más la bajan son: " + ", ".join(downs) + "."]
        return {"perfil": perfil, "estado": "ok", "tasa_impago": pred["tasa_impago"],
                "nivel_riesgo": pred["nivel_riesgo"], "contribuciones": contributions, "frases": frases,
                "nota": NOTA_SHAP, "versiones": VERSIONES_SIMULADAS, "simulado": True}

    def risk_thresholds(self) -> Dict[str, float]:
        return dict(UMBRALES_SIMULADOS)

    def domain(self) -> List[Dict[str, Any]]:
        """En modo simulado todas las combinaciones del catálogo son válidas."""
        return [{"familia": f, "segmento_estrategia": s, "producto": p, "canal": c, "linea": True, "riesgo": True}
                for f, segs in profiles.SEGMENTOS.items() for s in segs for p in profiles.PRODUCTOS for c in profiles.CANALES]

    def strategy_profiles(self) -> List[Dict[str, Any]]:
        """Todos los perfiles del comparador; en modo simulado todos están disponibles."""
        return [{"producto": p, "canal": c, "rango_edad": e, "disponible": True, "resultado": "Simulado", "motivo": None}
                for p, c, e in _all_shared_profiles()]

    def compare(self, perfil: Dict[str, Any]) -> Dict[str, Any]:
        """Comparación de estrategias simulada, coherente con predict_one para el mismo perfil."""
        shared = {k: perfil[k] for k in profiles.PERFIL_CLAVES_COMPARTIDAS}
        if perfil.get("estrategia") in profiles.ESTRATEGIAS_NO_EVALUABLES_RIESGO:
            return {"perfil": shared, "estado": "no_evaluable", "simulado": True, "versiones": VERSIONES_SIMULADAS,
                    "motivo": "DARIA 2.0 no es evaluable en riesgo; la comparación usa r.Reca champ y DARIA 1.6."}
        pred = self.predict_one(perfil)
        lo, hi = pred["intervalo_inferior"], pred["intervalo_superior"]
        diff = round((lo + hi) / 2, 3)
        base = pred["tasa_impago"]
        tasas = [{"estrategia": "r.Reca champ", "metodo": m, "tasa_over30": round(base, 3)} for m in ("observado", "prediccion")]
        tasas += [{"estrategia": "DARIA 1.6", "metodo": m, "tasa_over30": round(base + diff, 3)} for m in ("observado", "prediccion")]
        sugerida = pred["estrategia_sugerida"]
        frases = [f"Estrategia sugerida: {sugerida}." if sugerida != SIN_DIFERENCIA else
                  "Sin diferencia concluyente entre r.Reca champ y DARIA 1.6 para este perfil.",
                  f"Diferencia de tasa (DARIA 1.6 menos r.Reca champ): {diff * 100:.1f} puntos porcentuales, "
                  f"intervalo de 95% de {lo * 100:.1f} a {hi * 100:.1f}.",
                  "Es una sugerencia basada en la ventana de asignación aleatoria, no una decisión."]
        return {"perfil": shared, "estado": "ok", "estrategia_sugerida": sugerida, "diferencia_tasa": diff,
                "intervalo_inferior": lo, "intervalo_superior": hi, "nivel_intervalo": 0.95,
                "metodos_coinciden": sugerida != SIN_DIFERENCIA, "tasas": tasas, "frases": frases,
                "versiones": VERSIONES_SIMULADAS, "simulado": True}


# ===== Modo real =====
class RealPredictor:
    """Inferencia real (tarea 4.3) con src/serving/engine.py: S1, S3, reglas de consistencia, SHAP y S4.

    Si falta un artefacto de las Fases 1–3 (por ejemplo el binario modelo.json, que no va a git),
    responde ModelsNotPublished (HTTP 503) con la lista de lo que falta y qué script lo genera.
    """

    simulado = False

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def _engine(self):
        from src.serving.engine import get_engine, list_missing_inputs
        missing = list_missing_inputs(self.config)
        if missing:
            raise ModelsNotPublished("Faltan artefactos de las Fases 1–3 para el modo real: " + "; ".join(missing)
                                     + ". Corre esas fases en esta máquina o usa prediction_mode = \"mock\".")
        return get_engine(self.config)

    def predict(self, perfiles: pd.DataFrame) -> pd.DataFrame:
        out = self._engine().predict(perfiles)
        phrases = []
        for row in out.to_dict("records"):
            text = reading_phrase(row)
            if row.get("sin_vintage"):
                text += " Sin vintage: se promedió sobre los 12 meses de booking."
            phrases.append(text)
        out["frase_lectura"] = phrases
        return out[RESULT_COLUMNS]

    def explain(self, perfil: Dict[str, Any]) -> Dict[str, Any]:
        result = self._engine().explain(perfil)
        pred = result["prediccion"]
        versiones = {k: pred[k] for k in ("modelo_s1", "modelo_s3", "datos_sha256", "horizonte_mob")}
        if pred["estado"] != "ok":
            return {"perfil": perfil, "estado": "no_evaluable", "motivo": pred["motivo"], "versiones": versiones,
                    "simulado": False}
        table = result["contribuciones"]
        contributions = [{"variable": r.clave, "valor": r.valor, "direccion": "sube" if r.contribucion > 0 else "baja",
                          "contribucion_logit": r.contribucion}
                         for r in table.reindex(table["contribucion"].abs().sort_values(ascending=False).index).itertuples()]
        frases = [f"Tasa de impago estimada a {pred['horizonte_mob']} meses: {fmt_pct(pred['tasa_impago'])}, "
                  f"riesgo {pred['nivel_riesgo']}."] + result["frases"]["suben"] + result["frases"]["bajan"]
        return {"perfil": perfil, "estado": "ok", "tasa_impago": pred["tasa_impago"], "nivel_riesgo": pred["nivel_riesgo"],
                "contribuciones": contributions, "frases": frases, "nota": result["frases"]["nota"],
                "versiones": versiones, "simulado": False}

    def risk_thresholds(self) -> Dict[str, float]:
        """Umbrales del metadata.json de S3 publicado (Fase 2)."""
        return dict(self._engine().context["thresholds"])

    def domain(self) -> List[Dict[str, Any]]:
        """Combinaciones (familia, segmento, producto, canal) vistas al entrenar S1 o S3.

        Es la definición de dominio de src/consistency/rules.py (Fase 3): fuera de ella el modelo no
        estima. Edad y score pueden variar libremente.
        """
        ctx = self._engine().context
        keys = sorted(set(ctx["domain_s1"]) | set(ctx["domain_s3"]))
        return [{"familia": f, "segmento_estrategia": s, "producto": p, "canal": c,
                 "linea": (f, s, p, c) in ctx["domain_s1"], "riesgo": (f, s, p, c) in ctx["domain_s3"]}
                for f, s, p, c in keys]

    def strategy_profiles(self) -> List[Dict[str, Any]]:
        """Todos los perfiles producto × canal × edad, con su resultado en S4 o el motivo del bloqueo.

        Disponible = el perfil está en el soporte común de la ventana aleatoria (s4_sugerencia.csv
        con sugerencia distinta de "Sin evidencia"). Los demás se muestran bloqueados.
        """
        table = self._engine().s4_table
        out = []
        for p, c, e in _all_shared_profiles():
            pid = f"{p} | {c} | {e}"
            if pid in table.index and table.loc[pid, "sugerencia"] != "Sin evidencia":
                out.append({"producto": p, "canal": c, "rango_edad": e, "disponible": True,
                            "resultado": str(table.loc[pid, "sugerencia"]), "motivo": None})
            else:
                motivo = ("Sin cuentas en las dos estrategias de la ventana aleatoria (fuera del soporte común)."
                          if pid in table.index else "Sin cuentas en la ventana aleatoria 202511–202607.")
                out.append({"producto": p, "canal": c, "rango_edad": e, "disponible": False,
                            "resultado": "Sin evidencia", "motivo": motivo})
        return out

    def compare(self, perfil: Dict[str, Any]) -> Dict[str, Any]:
        engine = self._engine()
        shared = {k: perfil[k] for k in profiles.PERFIL_CLAVES_COMPARTIDAS}
        versiones = engine.versions()
        if perfil.get("estrategia") in profiles.ESTRATEGIAS_NO_EVALUABLES_RIESGO:
            return {"perfil": shared, "estado": "no_evaluable", "simulado": False, "versiones": versiones,
                    "motivo": "DARIA 2.0 no es evaluable en riesgo; la comparación usa r.Reca champ y DARIA 1.6."}
        row = engine.strategy(perfil)
        if row is None or row["sugerencia"] == "Sin evidencia":
            return {"perfil": shared, "estado": "sin_evidencia", "simulado": False, "versiones": versiones,
                    "motivo": "El perfil no tiene cuentas expuestas en las dos estrategias de la ventana aleatoria "
                              "(fuera del soporte común)."}
        lo, hi, diff = row["ic_inferior"], row["ic_superior"], row["diferencia_m1"]
        tasas = [{"estrategia": "r.Reca champ", "metodo": "observado", "tasa_over30": round(row["tasa_champ"], 4)},
                 {"estrategia": "DARIA 1.6", "metodo": "observado", "tasa_over30": round(row["tasa_daria"], 4)}]
        if pd.notna(row.get("tasa_pred_champ")):
            tasas += [{"estrategia": "r.Reca champ", "metodo": "prediccion", "tasa_over30": round(row["tasa_pred_champ"], 4)},
                      {"estrategia": "DARIA 1.6", "metodo": "prediccion", "tasa_over30": round(row["tasa_pred_daria"], 4)}]
        sugerida = row["sugerencia"]
        frases = [f"Estrategia sugerida: {sugerida}." if sugerida != SIN_DIFERENCIA else
                  "Sin diferencia concluyente entre r.Reca champ y DARIA 1.6 para este perfil.",
                  f"Diferencia de tasa (DARIA 1.6 menos r.Reca champ): {diff * 100:.1f} puntos porcentuales"
                  + (f", intervalo de 95% de {lo * 100:.1f} a {hi * 100:.1f}." if pd.notna(lo) else "; intervalo no estimable."),
                  f"Motivo de la regla: {row['motivo']}.",
                  "Es una sugerencia basada en la ventana de asignación aleatoria, no una decisión."]
        return {"perfil": shared, "estado": "ok", "estrategia_sugerida": sugerida, "diferencia_tasa": round(diff, 4),
                "intervalo_inferior": None if pd.isna(lo) else round(lo, 4),
                "intervalo_superior": None if pd.isna(hi) else round(hi, 4), "nivel_intervalo": 0.95,
                "metodos_coinciden": bool(row.get("mismo_signo")) if pd.notna(row.get("mismo_signo")) else None,
                "tasas": tasas, "frases": frases, "versiones": versiones, "simulado": False}


def make_predictor(config: Dict[str, Any]):
    """Crea el predictor según prediction_mode."""
    mode = config.get("prediction_mode", "mock")
    if mode == "mock":
        return MockPredictor(config)
    if mode == "real":
        return RealPredictor(config)
    raise ValueError(f"prediction_mode '{mode}' no es válido; usa \"mock\" o \"real\".")


# ===== Histórico: observado contra predicho =====
def observed_vs_predicted(history: pd.DataFrame, predictor, max_rows: int = 200) -> Dict[str, Any]:
    """Agrega cohortes maduras en MOB = 6 por perfil y compara la tasa observada con la predicha.

    Fórmulas (por perfil p, sumando sobre sus vintages maduras):
        tasa_observada_p = Σ OVER30ACCTS / Σ ENRACCTS en MOB = 6
        razón observado/predicho = Σ_p tasa_obs_p·w_p / Σ_p tasa_pred_p·w_p, con w_p = Σ ENRACCTS.
    """
    dims = [profiles.PERFIL_A_COLUMNA[k] for k in profiles.PERFIL_CLAVES]
    mature = history[(history["MOB"] == profiles.HORIZONTE_MOB) & history["VINTAGE"].map(profiles.is_mature)]
    if mature.empty:
        return {"filas": [], "razon_observado_predicho": None,
                "aviso": "El archivo no tiene cohortes maduras observadas en MOB 6."}
    agg = mature.groupby(dims, as_index=False)[["OVER30ACCTS", "ENRACCTS"]].sum()
    agg = agg[agg["ENRACCTS"] > 0].sort_values("ENRACCTS", ascending=False).head(max_rows)
    agg.columns = list(profiles.PERFIL_CLAVES) + ["over30", "cuentas_expuestas"]
    agg["tasa_observada"] = (agg["over30"] / agg["cuentas_expuestas"]).round(4)
    pred = predictor.predict(agg[profiles.PERFIL_CLAVES].assign(id_perfil=None, vintage=None, cuentas_planeadas=None))
    agg["tasa_predicha"] = pred["tasa_impago"].values
    valid = agg.dropna(subset=["tasa_predicha"])
    ratio = None
    if len(valid) and (valid["tasa_predicha"] * valid["cuentas_expuestas"]).sum() > 0:
        ratio = round(float((valid["tasa_observada"] * valid["cuentas_expuestas"]).sum()
                            / (valid["tasa_predicha"] * valid["cuentas_expuestas"]).sum()), 4)
    cols = list(profiles.PERFIL_CLAVES) + ["cuentas_expuestas", "tasa_observada", "tasa_predicha"]
    rows = agg[cols].astype(object).where(agg[cols].notna(), None).to_dict("records")
    return {"filas": rows, "razon_observado_predicho": ratio, "aviso": None}
