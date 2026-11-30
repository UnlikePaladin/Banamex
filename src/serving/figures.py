"""Gráficas y exportaciones de las Fases 4B y 4C, armadas con las funciones de Luis para la API.

Qué hace:
    Toma lotes evaluados por src/serving/engine.py (formato de apply_rules, nombres reales) y las
    salidas de las Fases 1–4C en reports/, y devuelve las figuras de src/viz/ y las tablas de
    src/export/ tal como las arman los scripts de la 4B y la 4C. No calcula cifras nuevas: solo
    compone lo que ya calculan esas funciones.

    - profile_figures: la ficha de un perfil (misma composición que profile_figures de
      scripts/04b_interpretabilidad/02_graficas_perfil.py).
    - batch_figures / batch_exports: vista y exportaciones de un lote (03_graficas_lote.py y
      05_exportar_csv.py).
    - context_figures: curva de Over30 y panorama de S4 (04_graficas_contexto.py).
    - planner: escenarios de colocación sobre un lote (02_planeador_colocacion.py).
    - monitoring: salud del modelo, lectura temprana y rangos (scripts 01, 03 y 04 de la 4C),
      leídos de reports/04c_monitoreo_y_planeacion/ si existen.

Las figuras se devuelven como dict (fig.to_plotly_json) para mandarlas por la API.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data import catalog as cat
from src.utils import get_path

MONITORING_DIR = "04c_monitoreo_y_planeacion"
FULL, NO_LOW = "Mezcla completa", "Sin el score más bajo"  # escenarios de 02_planeador_colocacion.py


def to_json(fig) -> Dict[str, Any]:
    """Figura de Plotly como dict serializable a JSON."""
    return json.loads(fig.to_json())


def _csv(path: Path) -> Optional[pd.DataFrame]:
    return pd.read_csv(path, encoding="utf-8") if path.exists() else None


class Figures:
    def __init__(self, engine):
        self.engine = engine
        self.config = engine.config
        self.reports = get_path(self.config, "reports_dir")

    @property
    def decision(self) -> pd.DataFrame:
        return pd.read_csv(self.reports / "03_estrategia_y_explicabilidad" / "s4_sugerencia.csv", encoding="utf-8")

    # ===== Ficha de un perfil (4B) =====
    def profile(self, ruled: pd.DataFrame) -> Dict[str, Any]:
        """Ficha de la primera fila de un lote evaluado: figuras y frase de resultado."""
        from src.explain.profile import FACTOR_COLUMNS, OUTPUT_S1, OUTPUT_S3, explain_profiles, line_references, result_phrase
        from src.explain.s1_factors import S1_SCALE_NOTE
        from src.explain.shap_values import SCALE_NOTE
        from src.viz.profile import factor_chart, line_comparison, result_table, risk_traffic_light
        e = self.engine
        row = ruled.iloc[0]
        dims = ruled.iloc[[0]][cat.COHORT_COLUMNS]
        refs = line_references(e.s1.model, dims).iloc[0]
        factors = explain_profiles(dims, e.s1.model, e.s3.booster, ruled.iloc[[0]]["linea_promedio"].notna().to_numpy(),
                                   ruled.iloc[[0]]["tasa_impago"].notna().to_numpy())
        thresholds = e.context["thresholds"]
        reason = row["motivo"]
        f1 = factors.loc[factors["salida"] == OUTPUT_S1, FACTOR_COLUMNS]
        f3 = factors.loc[factors["salida"] == OUTPUT_S3, FACTOR_COLUMNS]
        figs = [
            risk_traffic_light(row["tasa_impago"], row["nivel_riesgo"], thresholds, reason, e.horizon),
            line_comparison(row["linea_promedio"], refs["linea_producto"], refs["linea_global"], row["PRODUCT"], reason),
            factor_chart(f3, OUTPUT_S3, SCALE_NOTE, reason if pd.isna(row["tasa_impago"]) else ""),
            factor_chart(f1, OUTPUT_S1, S1_SCALE_NOTE, reason if pd.isna(row["linea_promedio"]) else ""),
            result_table(row),
        ]
        return {"figuras": [to_json(f) for f in figs], "frase": result_phrase(row),
                "nota_mes": "Sin mes de apertura: los factores usan el mes más reciente de su estrategia."
                if bool(row.get("sin_vintage")) else None}

    # ===== Lote (4B) =====
    def batch(self, ruled: pd.DataFrame) -> List[Dict[str, Any]]:
        from src.export.tables import INDICATORS, supervision_summary
        from src.viz.batch import alerts_table, counts_chart, rate_heatmap
        summary = supervision_summary(ruled)
        figs = [counts_chart(summary, ind) for ind in INDICATORS] + [alerts_table(ruled), rate_heatmap(ruled)]
        return [to_json(f) for f in figs]

    def batch_export(self, ruled: pd.DataFrame, kind: str) -> pd.DataFrame:
        """Tablas para personas: resultados, supervision o explicaciones."""
        from src.explain.profile import explain_profiles
        from src.explain.shap_values import NOTE
        from src.export.tables import explanations_table, results_table, supervision_summary
        if kind == "resultados":
            return results_table(ruled, self.decision)
        if kind == "supervision":
            return supervision_summary(ruled)
        if kind == "explicaciones":
            e = self.engine
            factors = explain_profiles(ruled[cat.COHORT_COLUMNS], e.s1.model, e.s3.booster,
                                       ruled["linea_promedio"].notna().to_numpy(), ruled["tasa_impago"].notna().to_numpy())
            return explanations_table(factors, NOTE)
        raise ValueError(f"Exportación '{kind}' no existe; usa resultados, supervision o explicaciones.")

    # ===== Contexto (4B) =====
    def context(self) -> List[Dict[str, Any]]:
        from src.viz.context import over30_curve, s4_overview
        curves = _csv(self.reports / "01_datos" / "curvas_over30_estrategia.csv")
        figs = [over30_curve(curves, self.engine.horizon)] if curves is not None else []
        return [to_json(f) for f in figs + [s4_overview(self.decision)]]

    # ===== Planeador de colocación (4C) =====
    def planner(self, ruled: pd.DataFrame, limit: Optional[float] = None) -> Dict[str, Any]:
        """Compara la mezcla completa del lote contra la misma sin el score más bajo de cada familia."""
        from src.strategy.portfolio import compare_mixes, level_table, mix_phrase
        from src.viz.portfolio import comparison_chart, levels_chart
        limit = float(self.engine.context["thresholds"]["p80"]) if limit is None else limit
        family = ruled["STRATEGY"].map(cat.STRATEGY_FAMILY)
        lowest = np.array([s == cat.SCORES_BY_FAMILY[f][0] for s, f in zip(ruled["SCORE_TAG"], family)])
        scenarios = {FULL: ruled.reset_index(drop=True), NO_LOW: ruled[~lowest].reset_index(drop=True)}
        figs = [comparison_chart(compare_mixes(scenarios, limit)), levels_chart(level_table(scenarios))]
        return {"figuras": [to_json(f) for f in figs],
                "frases": [mix_phrase(n, df, limit) for n, df in scenarios.items()], "limite": limit}

    # ===== Monitoreo (4C) =====
    def monitoring(self) -> Dict[str, Any]:
        """Lo que haya en reports/04c_monitoreo_y_planeacion/, con el motivo de lo que falte."""
        from src.viz.monitoring import calibration_chart, early_chart, health_table_chart
        from src.viz.ranges import range_examples, width_by_confidence
        folder = self.reports / MONITORING_DIR
        out: Dict[str, Any] = {}
        health, calib = _csv(folder / "salud_modelo.csv"), _csv(folder / "calibracion_por_vintage.csv")
        if health is not None and calib is not None:
            # Mismo formato que escribe 01_monitoreo_modelo.py: el total va con STRATEGY = "Total".
            total = calib[calib["STRATEGY"] == "Total"].drop(columns="STRATEGY")
            by_strategy = calib[calib["STRATEGY"] != "Total"]
            out["salud"] = [to_json(health_table_chart(health)),
                            to_json(calibration_chart(by_strategy, total, self.config.get("monitoreo", {})))]
        else:
            out["salud_motivo"] = ("Falta reports/04c_monitoreo_y_planeacion/salud_modelo.csv. Lo genera "
                                   "scripts/04c_monitoreo_y_planeacion/01_monitoreo_modelo.py, que necesita el "
                                   "modelo_evaluacion.json de S3 (pídelo a Luis; no se reentrena).")
        early = _csv(folder / "lectura_temprana.csv")
        out["lectura_temprana"] = [to_json(early_chart(early))] if early is not None else []
        ranges = _csv(folder / "rangos_lote.csv")
        if ranges is not None:
            sample = ranges.dropna(subset=["tasa_impago"]).head(12) if "tasa_impago" in ranges else ranges.head(12)
            out["rangos"] = [to_json(range_examples(sample)), to_json(width_by_confidence(ranges))]
        out["reporte"] = (folder / "reporte_ejecutivo.html").exists()
        return out
