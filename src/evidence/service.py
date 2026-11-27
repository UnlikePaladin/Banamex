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

from src.data import catalog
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


def real_evidence(consulta_id: str, params: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """Calcula el paquete real de una consulta con los insumos de las fases previas.

    Lanza:
        FileNotFoundError (desde los cargadores de src/evidence/inputs.py) si falta un insumo.
    """
    horizon = int(config.get("horizon_mob", catalog.HORIZONTE_MOB))
    if consulta_id == "C7":
        try:
            from src.evidence.terms import define_term  # importa chromadb y ollama solo si se piden
        except ImportError as exc:
            raise FileNotFoundError(f"No se puede consultar la base documental ({exc}); instala "
                                    "requirements/assistant.txt.") from exc
        return define_term(params.get("termino"), config=config)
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

    # C1, C2 y C4: primero los insumos pequeños (modelos, SHAP, S4) para avisar pronto qué falta.
    versiones = inputs.load_model_versions(config)
    if consulta_id == "C1":
        predictions = inputs.load_profile_predictions(config)
        shap_rows = inputs.load_profile_shap(config)
        perfil = _profile_param(params)
        prediccion = inputs.first_row(inputs.find_profile_rows(predictions, perfil, catalog.PERFIL_CLAVES)) \
            if perfil else None
        contribuciones = inputs.find_profile_rows(shap_rows, perfil, catalog.PERFIL_CLAVES) if perfil else None
        return explain_profile(params.get("perfil"), prediccion, contribuciones, versiones)
    if consulta_id == "C2":
        importance = inputs.load_shap_importance(config)
        by_value = inputs.load_shap_by_value(config)
        history = inputs.load_history(config)
        variable = params.get("variable")
        rates = None
        if variable in catalog.VARIABLES_ENTRADA:
            shap_means = by_value.loc[by_value["variable"] == variable, ["valor", "shap_medio"]]
            rates = observed_rates_by(history, variable, horizon).merge(shap_means, on="valor", how="left")
        return variable_effect(variable, importance, rates, versiones)
    if consulta_id == "C4":
        s4_rows = inputs.load_s4_results(config)
        perfil = _profile_param(params)
        s4 = inputs.first_row(inputs.find_profile_rows(s4_rows, perfil, catalog.PERFIL_CLAVES_COMPARTIDAS)) \
            if perfil else None
        return suggest_strategy(params.get("perfil"), s4, versiones)
    raise ValueError(f"consulta_id '{consulta_id}' no está en el catálogo.")


def list_mock_names(mock_dir: Optional[Path] = None) -> List[str]:
    """Lista los nombres de los ejemplos simulados disponibles."""
    return list(load_mocks(mock_dir if mock_dir is not None else get_path(load_config(), "mock_dir")))
