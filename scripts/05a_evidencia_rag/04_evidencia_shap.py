"""04 — Evidencia apoyada en SHAP: C1 (explain_profile) y C2 (variable_effect).

Objetivo:
    Generar con los insumos reales los mismos casos de los ejemplos simulados de C1 y C2
    (data/mock/evidencia_c1.json, evidencia_c2.json y evidencia_no_evaluable.json) y revisar
    que cada paquete cumple el contrato, tiene cifras con nombre y versiones, y que sus
    frases_base pasan la barrera numérica del agente.

Entradas:
    - Modelos publicados S1 y S3 con su modelo.json (Fase 2) y data/processed/s1_modelado.csv,
      s3_modelado.csv (dominio y perfiles similares de las reglas de consistencia).
    - data/processed/shap_s3.csv y reports/03_estrategia_y_explicabilidad/shap_s3_importancia_global.csv
      (Fase 3, 06_shap_global.py). La predicción y el SHAP del perfil se calculan en línea con
      src/serving/engine.py.
    - data/processed/base_estandar.csv (Fase 1).
    - src/evidence: real_evidence (explain_profile, variable_effect) y sync (revisión).

Salidas:
    - reports/05a_evidencia_rag/evidencia_real/<ejemplo>.json, un paquete por caso.

Cómo correrlo (desde la raíz del repo):
    python scripts/05a_evidencia_rag/04_evidencia_shap.py
    python scripts/05a_evidencia_rag/04_evidencia_shap.py --sin-graficas

Listo cuando:
    Termina con código 0: todos los paquetes cumplen el contrato y pasan la barrera. Si falta
    un insumo, dice cuál y qué fase lo genera, y termina con código 1.
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

from src.evidence.service import real_evidence  # noqa: E402
from src.evidence.sync import check_package, example_cases, missing_inputs, save_example  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402

CONSULTAS = ["C1", "C2"]


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description=(
            "04 — Genera la evidencia real de C1 (explain_profile) y C2 (variable_effect) con los "
            "casos de data/mock/, la revisa contra el contrato y la barrera numérica y la guarda en "
            "reports/05a_evidencia_rag/evidencia_real/. Sale con código 1 si falta un insumo."
        )
    )
    parser.add_argument("--sin-graficas", action="store_true",
                        help="Se acepta por convención; este paso no genera gráficas.")
    return parser.parse_args()


# ===== 2. Cálculo =====
def compute(config: dict) -> dict:
    """Genera y revisa un paquete real por caso.

    Devuelve:
        {"faltan": mensajes de insumos faltantes, "casos": [(nombre, paquete, errores)]}.
    """
    # Qué hace: primero revisa los insumos; si falta alguno no se genera nada.
    # Por qué: sin modelos, SHAP o histórico no hay evidencia real que revisar.
    faltan = missing_inputs(CONSULTAS, config)
    if faltan:
        return {"faltan": faltan, "casos": []}
    casos = []
    for nombre, cid, params in example_cases(CONSULTAS, config):
        paquete = real_evidence(cid, params, config)
        casos.append((nombre, paquete, check_package(paquete)))
    return {"faltan": [], "casos": casos}


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Guarda cada paquete como JSON y devuelve la lista de archivos escritos."""
    out_dir = get_path(config, "reports_dir") / "05a_evidencia_rag" / "evidencia_real"
    return [save_example(paquete, nombre, out_dir) for nombre, paquete, _ in results["casos"]]


# ===== 4. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 0 si todo salió bien y 1 si falta un insumo o un paquete falla."""
    parse_args()
    config = load_config()
    set_seed(config["seed"])

    results = compute(config)
    print("Resumen (04 — evidencia C1 y C2):")
    if results["faltan"]:
        print("  No se puede generar la evidencia real; faltan insumos:")
        for mensaje in results["faltan"]:
            print(f"    - {mensaje}")
        return 1

    written = save_results(results, config)
    fallas = 0
    for nombre, paquete, errores in results["casos"]:
        print(f"  {nombre}: {paquete['consulta_id']} estado={paquete['estado']} "
              f"cifras={len(paquete['cifras'])} -> {'OK' if not errores else 'FALLA'}")
        for error in errores:
            print(f"      {error}")
        fallas += bool(errores)
    print(f"  Paquetes revisados: {len(results['casos'])}; con fallas: {fallas}")
    print(f"  Archivos escritos: {len(written)}")
    for path in written:
        print(f"    - {path}")
    return 1 if fallas else 0


if __name__ == "__main__":
    sys.exit(main())
