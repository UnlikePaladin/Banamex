"""Apoyo de los scripts 04–07 de la Fase 5A: ejemplos reales, revisión y sincronización con data/mock/.

Qué contiene:
    - INPUTS_BY_QUERY y missing_inputs(): qué insumos necesita cada consulta y cuáles faltan.
    - example_cases(): los parámetros de los ejemplos de data/mock/, para generar los mismos
      casos con evidencia real.
    - check_package(): contrato + barrera numérica sobre las frases_base.
    - structure_differences(): diferencias de formato entre un paquete real y su ejemplo
      simulado (claves de cifras, nombres y columnas de tablas, campos de versiones).
"""

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Tuple

from src.evidence import inputs
from src.evidence.contract import validate_evidence
from src.evidence.service import load_mocks
from src.utils import get_path

def _require_phase_artifacts(config: Dict[str, Any]) -> None:
    """Lanza FileNotFoundError si faltan modelos o tablas de las Fases 2 y 3 (src/serving/engine.py)."""
    from src.serving.engine import list_missing_inputs
    missing = list_missing_inputs(config)
    if missing:
        raise FileNotFoundError("Faltan artefactos de las Fases 1–3: " + "; ".join(missing))


# Insumos que necesita cada consulta (C6 usa el lote en memoria y C7 el índice de Chroma).
INPUTS_BY_QUERY: Dict[str, List[Callable[[Dict[str, Any]], Any]]] = {
    "C1": [_require_phase_artifacts],
    "C2": [_require_phase_artifacts, inputs.load_history],
    "C3": [inputs.load_history],
    "C4": [_require_phase_artifacts],
    "C5": [inputs.load_history],
    "C6": [],
    "C7": [],
}


def missing_inputs(consulta_ids: Iterable[str], config: Dict[str, Any]) -> List[str]:
    """Mensajes (sin repetir) de los insumos que faltan para las consultas dadas.

    Cada mensaje dice qué archivo falta y qué fase y script lo generan (FileNotFoundError de
    los cargadores de src/evidence/inputs.py).
    """
    messages: List[str] = []
    for cid in consulta_ids:
        for loader in INPUTS_BY_QUERY[cid]:
            try:
                loader(config)
            except FileNotFoundError as exc:
                if str(exc) not in messages:
                    messages.append(str(exc))
    return messages


def example_cases(consulta_ids: Iterable[str], config: Dict[str, Any]) -> List[Tuple[str, str, Dict[str, Any]]]:
    """Casos (nombre del ejemplo, consulta_id, parámetros) de data/mock/ para esas consultas."""
    wanted = set(consulta_ids)
    mocks = load_mocks(get_path(config, "mock_dir"))
    return [(name, m["consulta_id"], m["parametros"]) for name, m in mocks.items() if m["consulta_id"] in wanted]


def check_package(paquete: Dict[str, Any]) -> List[str]:
    """Errores de un paquete real: contrato, simulado y barrera numérica sobre frases_base.

    La barrera es la del agente (src/assistant/guard.py): toda cifra de las frases debe estar
    en cifras o tablas y no puede haber lenguaje causal.
    """
    from src.assistant import guard  # barrera del agente; se usa solo para revisar

    errors = validate_evidence(paquete)
    if errors:
        return errors
    if paquete["estado"] == "ok" and paquete["frases_base"]:
        result = guard.check(" ".join(paquete["frases_base"]), paquete)
        if result.cifras_sin_respaldo:
            errors.append(f"Cifras de frases_base sin respaldo: {', '.join(result.cifras_sin_respaldo)}.")
        if result.lenguaje_causal:
            errors.append(f"Lenguaje causal en frases_base: {', '.join(result.lenguaje_causal)}.")
    return errors


def _kind(value: Any) -> str:
    """Tipo de una cifra en el contrato: booleano, número o texto."""
    if isinstance(value, bool):
        return "booleano"
    if isinstance(value, (int, float)):
        return "número"
    return "texto" if isinstance(value, str) else type(value).__name__


def _key_differences(field: str, real: Iterable[str], mock: Iterable[str]) -> List[str]:
    real, mock = list(real), list(mock)
    out = []
    faltan = [k for k in mock if k not in real]
    sobran = [k for k in real if k not in mock]
    if faltan:
        out.append(f"{field}: faltan {', '.join(faltan)}")
    if sobran:
        out.append(f"{field}: sobran {', '.join(sobran)}")
    return out


def structure_differences(real: Dict[str, Any], mock: Dict[str, Any]) -> List[str]:
    """Diferencias de formato entre un paquete real y su ejemplo simulado.

    Compara: estado, claves de parametros, claves y tipo de cada cifra, nombres de tablas y sus
    columnas (en orden) y campos de versiones. No compara valores (los del ejemplo son inventados).

    Devuelve:
        Lista de diferencias en español; vacía si el formato coincide.
    """
    out: List[str] = []
    if real["estado"] != mock["estado"]:
        out.append(f"estado: real '{real['estado']}', ejemplo '{mock['estado']}'")
    out += _key_differences("parametros", real["parametros"], mock["parametros"])
    out += _key_differences("cifras", real["cifras"], mock["cifras"])
    for key in real["cifras"]:
        if key in mock["cifras"] and _kind(real["cifras"][key]) != _kind(mock["cifras"][key]):
            out.append(f"cifras['{key}']: tipo {_kind(real['cifras'][key])} en real, {_kind(mock['cifras'][key])} "
                       "en el ejemplo")
    real_tables = {t["nombre"]: t["columnas"] for t in real["tablas"]}
    mock_tables = {t["nombre"]: t["columnas"] for t in mock["tablas"]}
    out += _key_differences("tablas", real_tables, mock_tables)
    for name, columns in real_tables.items():
        if name in mock_tables and columns != mock_tables[name]:
            out.append(f"tablas['{name}']: columnas {columns} en real, {mock_tables[name]} en el ejemplo")
    out += _key_differences("versiones", real["versiones"], mock["versiones"])
    return out


def save_example(paquete: Dict[str, Any], name: str, out_dir: Path) -> Path:
    """Guarda un paquete real como JSON (UTF-8, con acentos legibles) y devuelve la ruta."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(paquete, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return path
