"""02 — Verificar criterios de aceptación.

Objetivo:
    Reunir en un solo informe el estado de cada criterio de aceptación de PLAN.md (Fase 6),
    leyendo los reportes y metadatos que ya generaron los demás scripts. No recalcula nada.

Entradas:
    - reports/01_datos/, reports/02_modelos_prediccion/, reports/03_estrategia_y_explicabilidad/,
      reports/05b_asistente/, reports/06_cierre/ (si existen).
    - models/s1/actual.json, models/s3/actual.json y su metadata.json (si existen).
    - docs/ (manual de usuario, guía de instalación, fichas de modelo, prueba de usabilidad).

Salidas:
    - reports/06_cierre/criterios.csv (área, criterio, estado, evidencia).
    - reports/06_cierre/criterios.md (la misma tabla en markdown).

Cómo correrlo (desde la raíz del repo):
    python scripts/06_cierre/02_verificar_criterios.py

Listo cuando:
    Cada fila dice "cumple", "no cumple" o "pendiente" (falta evidencia), con su evidencia.
    Sale con código 0 aunque haya pendientes: es un informe, no una validación bloqueante.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import json  # noqa: E402
from typing import Dict, List, Optional  # noqa: E402

import pandas as pd  # noqa: E402

from src.utils import PROJECT_ROOT, get_path, load_config  # noqa: E402

CUMPLE, NO_CUMPLE, PENDIENTE = "cumple", "no cumple", "pendiente"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="02 — Informe del estado de los criterios de aceptación.")
    parser.add_argument("--sin-graficas", action="store_true", help="Sin efecto (este script no hace gráficas).")
    return parser.parse_args()


def rel(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT)) if str(path).startswith(str(PROJECT_ROOT)) else str(path)


def read_csv(path: Path) -> Optional[pd.DataFrame]:
    return pd.read_csv(path, encoding="utf-8") if path.exists() else None


def model_metadata(config: dict, name: str) -> Optional[dict]:
    """metadata.json del modelo publicado en models/<name>/actual.json, o None."""
    actual = get_path(config, "models_dir") / name / "actual.json"
    if not actual.exists():
        return None
    with open(actual, "r", encoding="utf-8") as f:
        version = json.load(f).get("version")
    meta = get_path(config, "models_dir") / name / str(version) / "metadata.json"
    if not meta.exists():
        return None
    with open(meta, "r", encoding="utf-8") as f:
        return json.load(f)


# ===== 1. Criterios =====
def check_datos(config: dict) -> Dict[str, str]:
    reports = get_path(config, "reports_dir")
    validacion = reports / "01_datos" / "validacion.csv"
    e2e = read_csv(reports / "06_cierre" / "extremo_a_extremo.csv")
    rechazo = None if e2e is None else e2e[e2e["etapa"] == "rechazo_invalidos"]
    e2e_ok = rechazo is not None and len(rechazo) and rechazo["resultado"].iloc[0] == "ok"
    if not validacion.exists():
        return {"estado": PENDIENTE, "evidencia": "Falta reports/01_datos/validacion.csv (Fase 1, validación con el "
                "dataset real). " + ("Rechazo de inválidos en la API: ok (06_cierre/extremo_a_extremo.csv)." if e2e_ok
                                     else "Falta la prueba de extremo a extremo.")}
    return {"estado": CUMPLE if e2e_ok else NO_CUMPLE,
            "evidencia": f"{rel(validacion)}; rechazo de inválidos en extremo a extremo: {'ok' if e2e_ok else 'falla'}."}


def check_report(config: dict, folder: str, name: str, fase: str, column: str = "cumple") -> Dict[str, str]:
    """Estado según un reporte CSV de una fase: cumple si la columna booleana `column` es True en todas las filas."""
    path = get_path(config, "reports_dir") / folder / name
    if not path.exists():
        return {"estado": PENDIENTE, "evidencia": f"Falta reports/{folder}/{name} ({fase}; los reportes no van a git: "
                                                  "corre la fase en esta máquina)."}
    df = read_csv(path)
    ok = column in df.columns and df[column].astype(bool).all()
    return {"estado": CUMPLE if ok else NO_CUMPLE, "evidencia": f"{rel(path)} (columna {column})"}


def check_s1(config: dict) -> Dict[str, str]:
    """S1: el criterio es sobre el XGBoost; si Luis publicó la línea base, el criterio no se cumple."""
    meta = model_metadata(config, "s1")
    if meta is None:
        return {"estado": PENDIENTE, "evidencia": "No hay modelo S1 publicado (models/s1/actual.json; Fase 2)."}
    if meta.get("tipo_modelo") == "base_simple":
        x = meta.get("decision", {}).get("xgboost_evaluado", {})
        return {"estado": NO_CUMPLE, "evidencia": f"El XGBoost {x.get('version')} no superó la línea base (mejora de MAE "
                f"{x.get('mejora', float('nan')):.1%}; se pedía ≥ 10%). Publicada la línea base simple por decisión de "
                "Luis (models/s1/…/metadata.json). S2 = cuentas × S1 es exacto (tests/test_s2.py)."}
    c = meta.get("criterio", {})
    return {"estado": CUMPLE if c.get("aprobado") else NO_CUMPLE,
            "evidencia": f"models/s1/{meta['version']}/metadata.json: {c.get('regla')} (mejora {c.get('mejora')})."}


def check_s3(config: dict) -> Dict[str, str]:
    meta = model_metadata(config, "s3")
    if meta is None:
        return {"estado": PENDIENTE, "evidencia": "No hay modelo S3 publicado (models/s3/actual.json; Fase 2)."}
    c = meta.get("criterio", {})
    detail = ", ".join(f"{k}={v}" for k, v in c.get("resultado", {}).items())
    return {"estado": CUMPLE if c.get("aprobado") else NO_CUMPLE,
            "evidencia": f"models/s3/{meta['version']}/metadata.json: {detail}. Nota: AUC, KS y Gini se comparan contra "
                         "el GLM con 'no peor que' (regla de la Fase 2)."}


def check_asistente(config: dict) -> Dict[str, str]:
    folder = get_path(config, "reports_dir") / "05b_asistente"
    criteria, metrics = read_csv(folder / "evaluacion_criterios.csv"), read_csv(folder / "evaluacion_metricas.csv")
    if criteria is None or metrics is None:
        return {"estado": PENDIENTE, "evidencia": "Falta correr scripts/05b_asistente/07_evaluar_asistente.py."}
    m = dict(zip(metrics["metrica"], metrics["valor"]))
    detail = "; ".join(f"{r.criterio}={r.valor} ({'cumple' if r.cumple else 'no cumple'})" for r in criteria.itertuples())
    official = m.get("evidence_mode") == "real" and m.get("modelo") == config["ollama"]["model"]
    all_ok = criteria["cumple"].astype(bool).all()
    if not official:
        return {"estado": PENDIENTE, "evidencia": f"Medición preliminar con modelo {m.get('modelo')} y evidencia "
                f"{m.get('evidence_mode')} ({'cumple' if all_ok else 'no cumple'}): {detail}. El criterio oficial se mide "
                f"con {config['ollama']['model']} y evidencia real."}
    return {"estado": CUMPLE if all_ok else NO_CUMPLE, "evidencia": detail}


def check_docs() -> Dict[str, str]:
    needed = ["docs/manual_usuario.md", "docs/guia_instalacion.md", "docs/fichas/ficha_s1.md", "docs/fichas/ficha_s3.md"]
    missing = [p for p in needed if not (PROJECT_ROOT / p).exists()]
    if not missing:
        return {"estado": CUMPLE, "evidencia": ", ".join(needed)}
    return {"estado": PENDIENTE if len(missing) < len(needed) else NO_CUMPLE,
            "evidencia": "Faltan: " + ", ".join(missing) + (" (las fichas se escriben en la Fase 2)" if any("fichas" in p for p in missing) else "")}


def check_usabilidad() -> Dict[str, str]:
    path = PROJECT_ROOT / "docs" / "prueba_usabilidad.md"
    if not path.exists():
        return {"estado": PENDIENTE, "evidencia": "Falta docs/prueba_usabilidad.md."}
    text = path.read_text(encoding="utf-8")
    # Solo cuenta una línea que sea exactamente "RESULTADO: CUMPLE" o "RESULTADO: NO CUMPLE"
    # (las instrucciones del documento mencionan ambos textos entre comillas invertidas).
    import re
    found = re.findall(r"^RESULTADO: (CUMPLE|NO CUMPLE)\s*$", text, flags=re.M)
    if found:
        return {"estado": CUMPLE if found[-1] == "CUMPLE" else NO_CUMPLE, "evidencia": rel(path)}
    return {"estado": PENDIENTE, "evidencia": f"{rel(path)}: protocolo listo; faltan las tres sesiones con personas."}


def check_despliegue(config: dict) -> Dict[str, str]:
    e2e = read_csv(get_path(config, "reports_dir") / "06_cierre" / "extremo_a_extremo.csv")
    flow = "flujo de extremo a extremo ok" if e2e is not None and (e2e["resultado"] == "ok").all() else "sin prueba de extremo a extremo"
    return {"estado": PENDIENTE, "evidencia": f"{flow}; host de API y app = {config['api']['host']} / {config['app']['host']} "
            "(los lanzadores rechazan hosts que no son de loopback). Falta probar la guía en una máquina limpia."}


def build(config: dict) -> pd.DataFrame:
    folder = "03_estrategia_y_explicabilidad"
    rows: List[Dict[str, str]] = [
        {"area": "Datos", "criterio": "CSV validado con errores legibles; ningún inválido llega a los modelos", **check_datos(config)},
        {"area": "S1 y S2", "criterio": "MAE de S1 ≥ 10% menor que la línea base; S2 = cuentas × S1", **check_s1(config)},
        {"area": "S3", "criterio": "AUC, KS y Gini sobre la línea base; razón obs/pred 0.95–1.05", **check_s3(config)},
        {"area": "S4", "criterio": "Acuerdo de signo ≥ 70%; solo sugiere con intervalo sin cero y métodos de acuerdo",
         **check_report(config, folder, "s4_concordancia.csv", "Fase 3, 04_s4_sugerencia_y_validacion.py")},
        {"area": "Consistencia", "criterio": "Reglas cumplidas en el 100% de las filas de prueba",
         **check_report(config, folder, "consistencia_reglas.csv", "Fase 3, 05_reglas_consistencia.py", "cumple_100")},
        {"area": "SHAP", "criterio": "Aditividad con tolerancia 0.0001 en los tres niveles",
         **check_report(config, folder, "shap_aditividad.csv", "Fase 3, 10_verificar_aditividad.py", "pasa")},
        {"area": "Asistente", "criterio": "Intención ≥ 90%; 0 cifras sin respaldo; abstención ≥ 95%; inyección 100%; latencia ≤ 20 s",
         **check_asistente(config)},
        {"area": "Usabilidad", "criterio": "Tres personas sin formación técnica completan el flujo en ≤ 10 min sin ayuda", **check_usabilidad()},
        {"area": "Despliegue", "criterio": "Levanta en una máquina limpia; solo la interfaz en localhost", **check_despliegue(config)},
        {"area": "Documentación", "criterio": "Manual de usuario, guía de instalación y ficha de cada modelo", **check_docs()},
    ]
    return pd.DataFrame(rows, columns=["area", "criterio", "estado", "evidencia"])


def to_markdown(df: pd.DataFrame) -> str:
    lines = ["| Área | Criterio | Estado | Evidencia |", "|---|---|---|---|"]
    lines += [f"| {r.area} | {r.criterio} | {r.estado} | {r.evidencia.replace('|', '/')} |" for r in df.itertuples()]
    return "\n".join(lines) + "\n"


def main() -> int:
    parse_args()
    config = load_config()
    df = build(config)
    out_dir = get_path(config, "reports_dir") / "06_cierre"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "criterios.csv", index=False, encoding="utf-8")
    (out_dir / "criterios.md").write_text(to_markdown(df), encoding="utf-8")
    print("Resumen:")
    for r in df.itertuples():
        print(f"  [{r.estado.upper()}] {r.area}: {r.evidencia}")
    print("  Conteo: " + ", ".join(f"{k} {v}" for k, v in df["estado"].value_counts().items()))
    print(f"  Archivos escritos:\n    - {out_dir / 'criterios.csv'}\n    - {out_dir / 'criterios.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
