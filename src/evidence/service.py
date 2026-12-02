"""Punto único de acceso a la evidencia: get_evidence().

Con evidence_mode = "mock" (configs/config.json) devuelve los ejemplos simulados de
data/mock/; con "real" llama a la función determinista de cada consulta (Fase 5A):
    C1 explain_profile, C2 variable_effect, C4 suggest_strategy -> cargadores de
       src/evidence/inputs.py (modelos de la Fase 2, SHAP y S4 de la Fase 3) + empaquetado;
    C3 compare_groups, C5 vintage_evolution -> load_history (Fase 1) + función;
    C6 summarize_batch -> lote en memoria (src/evidence/batches.py);
    C7 define_term -> base documental en Chroma (src/evidence/terms.py).
Si falta el insumo de una fase previa, lanza NotImplementedError con el mensaje del cargador
(qué archivo falta y qué fase y script lo generan).
"""

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.data import profiles
from src.evidence import inputs
from src.evidence.batch_summary import summarize_batch
from src.evidence.contract import CONSULTAS
from src.evidence.history import compare_groups, observed_rates_by, vintage_evolution
from src.evidence.shap_evidence import explain_profile, variable_effect
from src.evidence.strategy_evidence import suggest_strategy
from src.utils import get_path, load_config


def load_mocks(mock_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Lee todos los ejemplos evidencia_*.json de la carpeta.

    Devuelve:
        Diccionario nombre de archivo (sin .json) -> paquete.
    """
    mocks = {}
    for path in sorted(Path(mock_dir).glob("evidencia_*.json")):
        with open(path, "r", encoding="utf-8") as f:
            mocks[path.stem] = json.load(f)
    return mocks


def pick_mock(consulta_id: str, params: Dict[str, Any], mocks: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Elige el ejemplo simulado para una consulta.

    Regla: si algún ejemplo de esa consulta tiene exactamente los mismos parámetros,
    se devuelve ese (así se piden los casos no_evaluable y sin_evidencia); si no,
    se devuelve el ejemplo base evidencia_cN.json, con sus propios parámetros, porque
    sus cifras corresponden a esos parámetros y no a los pedidos.
    """
    same_query = [m for m in mocks.values() if m["consulta_id"] == consulta_id]
    for mock in same_query:
        if params and mock["parametros"] == params:
            return copy.deepcopy(mock)
    default_name = f"evidencia_{consulta_id.lower()}"
    if default_name not in mocks:
        raise FileNotFoundError(f"No existe el ejemplo simulado {default_name}.json en data/mock/.")
    return copy.deepcopy(mocks[default_name])


def get_evidence(consulta_id: str, **params: Any) -> Dict[str, Any]:
    """Devuelve el paquete de evidencia de una consulta del catálogo (C1 a C7).

    Parámetros:
        consulta_id: identificador de la consulta, por ejemplo "C3".
        **params: parámetros de la consulta (por ejemplo dimension, valor_a, valor_b).

    Devuelve:
        Paquete de evidencia con el formato de docs/contratos/evidencia.md.

    Lanza:
        ValueError si consulta_id no está en el catálogo o evidence_mode no es válido.
        NotImplementedError con evidence_mode = "real" si falta el insumo de una fase previa
        (el mensaje dice qué archivo falta y qué fase lo genera).
    """
    return _get_evidence(consulta_id, params, load_config())


def _get_evidence(consulta_id: str, params: Dict[str, Any], config: Dict[str, Any],
                  mock_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Igual que get_evidence(), con la configuración explícita (útil en pruebas)."""
    if consulta_id not in CONSULTAS:
        raise ValueError(f"consulta_id '{consulta_id}' no está en el catálogo; usa uno de {', '.join(CONSULTAS)}.")
    mode = config.get("evidence_mode")
    if mode == "mock":
        mocks = load_mocks(mock_dir if mock_dir is not None else get_path(config, "mock_dir"))
        return pick_mock(consulta_id, params, mocks)
    if mode == "real":
        try:
            return real_evidence(consulta_id, params, config)
        except FileNotFoundError as exc:
            raise NotImplementedError(
                f"La evidencia real de {consulta_id} ({CONSULTAS[consulta_id]}, Fase 5A) no se puede generar "
                f"todavía: {exc} Mientras tanto usa evidence_mode = \"mock\" en configs/config.json."
            ) from exc
    raise ValueError(f"evidence_mode '{mode}' no es válido; usa \"mock\" o \"real\" en configs/config.json.")


def _profile_param(params: Dict[str, Any]) -> Dict[str, Any]:
    """Perfil de los parámetros (diccionario vacío si no viene o no es un objeto)."""
    perfil = params.get("perfil")
    return perfil if isinstance(perfil, dict) else {}


def _similar_accounts(engine, perfil: Dict[str, Any]) -> int:
    """Cuentas maduras en perfiles similares (src/consistency/rules.py) para un perfil."""
    import pandas as pd
    from src.consistency.rules import similar_accounts
    from src.serving.engine import to_real
    real = to_real(pd.DataFrame([perfil]))
    return int(similar_accounts(real, engine.context["similar"])[0])


def real_evidence(consulta_id: str, params: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """Calcula el paquete real de una consulta con los insumos de las fases previas.

    Lanza:
        FileNotFoundError (desde los cargadores de src/evidence/inputs.py) si falta un insumo.
    """
    horizon = int(config.get("horizon_mob", profiles.HORIZONTE_MOB))
    if consulta_id == "C7":
        try:
            from src.evidence.terms import define_term  # importa chromadb y ollama solo si se piden
        except ImportError as exc:
            raise FileNotFoundError(f"No se puede consultar la base documental ({exc}); instala "
                                    "requirements/assistant.txt.") from exc
        return define_term(params.get("termino"), config=config, listar=bool(params.get("listar")))
    if consulta_id == "C6":
        return summarize_batch(params.get("lote_id"))

    if consulta_id == "C3":
        history = inputs.load_history(config)
        return compare_groups(history, params.get("dimension"), params.get("valor_a"), params.get("valor_b"),
                              horizon=horizon, datos_sha256=inputs.data_sha256(config))
    if consulta_id == "C5":
        history = inputs.load_history(config)
        return vintage_evolution(history, params.get("vintage"), horizon=horizon,
                                 datos_sha256=inputs.data_sha256(config))

    # C1, C2 y C4: inferencia real con los modelos y tablas de las Fases 2 y 3 (src/serving/engine.py).
    from src.serving.engine import get_engine, list_missing_inputs
    missing = list_missing_inputs(config)
    if missing:
        raise FileNotFoundError("Faltan artefactos de las Fases 1–3: " + "; ".join(missing))
    engine = get_engine(config)
    versiones = engine.versions()
    # Regla de certeza (CLAUDE.md §4.13): si el monitoreo de la 4C marca el modelo de riesgo para
    # reentrenar, las consultas que dependen de S3 se abstienen con ese motivo.
    health = engine.model_health()
    if health["reentrenar"] and consulta_id in ("C1", "C2", "C4"):
        from src.evidence.packaging import build_package
        return build_package(consulta_id, "no_evaluable", dict(params), versiones=versiones, motivo=health["motivo"])
    if consulta_id == "C1":
        perfil = _profile_param(params)
        if profiles.validate_profile(perfil):
            return explain_profile(perfil, None, None, versiones)
        result = engine.explain(perfil)
        pred = result["prediccion"]
        prediccion = {"estado": pred["estado"], "motivo": pred["motivo"], "tasa_s3": pred["tasa_impago"],
                      "nivel_riesgo": pred["nivel_riesgo"], "confianza": pred["confianza"],
                      "cuentas_maduras_similares": _similar_accounts(engine, perfil),
                      "linea_promedio_s1": pred["linea_promedio"]}
        contribuciones = None
        if result["contribuciones"] is not None:
            contribuciones = result["contribuciones"].rename(columns={"variable": "variable_original"}) \
                .rename(columns={"clave": "variable"})[["variable", "valor", "contribucion"]]
        return explain_profile(perfil, prediccion, contribuciones, versiones)
    if consulta_id == "C2":
        variable = params.get("variable")
        importance = engine.variable_importance()
        rates = None
        if variable in profiles.VARIABLES_ENTRADA:
            history = inputs.load_history(config)
            rates = observed_rates_by(history, variable, horizon).merge(engine.shap_mean_by_value(variable),
                                                                        on="valor", how="left")
        return variable_effect(variable, importance, rates, versiones)
    if consulta_id == "C4":
        perfil = _profile_param(params)
        row = engine.strategy(perfil) if not profiles.validate_profile(
            perfil, required=profiles.PERFIL_CLAVES_COMPARTIDAS) else None
        s4 = None if row is None else {
            "sugerencia": row["sugerencia"], "motivo": row["motivo"], "diferencia_observada": row.get("diferencia_m1"),
            "intervalo_inferior": row.get("ic_inferior"), "intervalo_superior": row.get("ic_superior"),
            "nivel_intervalo": 0.95, "mismo_signo": row.get("mismo_signo"),
            "tasa_observada_champ": row.get("tasa_champ"), "tasa_observada_daria": row.get("tasa_daria"),
            "tasa_predicha_champ": row.get("tasa_pred_champ"), "tasa_predicha_daria": row.get("tasa_pred_daria"),
            "cuentas_ventana": row.get("cuentas_ventana")}
        return suggest_strategy(perfil, s4, versiones)
    raise ValueError(f"consulta_id '{consulta_id}' no está en el catálogo.")


def list_mock_names(mock_dir: Optional[Path] = None) -> List[str]:
    """Lista los nombres de los ejemplos simulados disponibles."""
    return list(load_mocks(mock_dir if mock_dir is not None else get_path(load_config(), "mock_dir")))
