"""05 — Evidencia con pandas: C3 (compare_groups), C5 (vintage_evolution) y C6 (summarize_batch).

Objetivo:
    Generar con el histórico real los casos de los ejemplos simulados de C3 y C5 (y una vintage
    fuera de rango), resumir un lote de resultados (C6) y revisar que cada paquete cumple el
    contrato y que sus frases_base pasan la barrera numérica del agente.

Entradas:
    - data/processed/base_estandar.csv (Fase 1, 01_carga_y_diccionario.py), para C3 y C5.
    - Opcional --lote: CSV de resultados exportado por la app (columnas de
      src/evidence/batches.RESULT_COLUMNS), para C6. Sin él, C6 solo revisa el caso de un lote
      que no existe (sin_evidencia): los lotes viven en la memoria de la API.
    - src/evidence: real_evidence, batches.register_batch y sync (revisión).

Salidas:
    - reports/05a_evidencia_rag/evidencia_real/<ejemplo>.json, un paquete por caso.

Cómo correrlo (desde la raíz del repo):
    python scripts/05a_evidencia_rag/05_evidencia_pandas.py
    python scripts/05a_evidencia_rag/05_evidencia_pandas.py --lote ruta/resultados.csv
    python scripts/05a_evidencia_rag/05_evidencia_pandas.py --sin-graficas

Listo cuando:
    Termina con código 0: todos los paquetes cumplen el contrato y pasan la barrera (sus cifras
    se reproducen a mano en tests/test_evidence_real.py). Si falta el histórico, dice qué fase
    lo genera y termina con código 1.
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import pandas as pd  # noqa: E402

from src.evidence import batches  # noqa: E402
from src.evidence.service import real_evidence  # noqa: E402
from src.evidence.sync import check_package, example_cases, missing_inputs, save_example  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402

CONSULTAS_HISTORICO = ["C3", "C5"]
# Caso extra que no está en data/mock/: vintage fuera de rango (C5 sin_evidencia).
CASOS_EXTRA = [("evidencia_c5_fuera_de_rango", "C5", {"vintage": 202312})]


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description=(
            "05 — Genera la evidencia real de C3, C5 y C6 con pandas, la revisa contra el contrato y "
            "la barrera numérica y la guarda en reports/05a_evidencia_rag/evidencia_real/. Sale con "
            "código 1 si falta data/processed/base_estandar.csv."
        )
    )
    parser.add_argument("--lote", type=Path, default=None,
                        help="CSV de resultados exportado por la app para resumirlo con C6 (opcional).")
    parser.add_argument("--sin-graficas", action="store_true",
                        help="Se acepta por convención; este paso no genera gráficas.")
    return parser.parse_args()


# ===== 2. Cálculo =====
def batch_cases(config: dict, lote_csv) -> list:
    """Casos de C6: el del ejemplo simulado (lote inexistente) y, si se da, el lote del CSV."""
    cases = example_cases(["C6"], config)
    if lote_csv is not None:
        # Qué hace: registra el CSV como lote en memoria, igual que la API al predecir.
        resultados = pd.read_csv(lote_csv, encoding="utf-8")
        lote_id = batches.register_batch(resultados, "lote_desde_csv")
        cases.append(("evidencia_c6_lote_csv", "C6", {"lote_id": lote_id}))
    return cases


def compute(config: dict, lote_csv=None) -> dict:
    """Genera y revisa un paquete real por caso.

    Devuelve:
        {"faltan": mensajes de insumos faltantes, "casos": [(nombre, paquete, errores)]}.
    """
    faltan = missing_inputs(CONSULTAS_HISTORICO, config)
    cases = batch_cases(config, lote_csv)
    # Qué hace: C3 y C5 solo se generan si existe el histórico; C6 no lo necesita.
    if not faltan:
        cases = example_cases(CONSULTAS_HISTORICO, config) + CASOS_EXTRA + cases
    casos = []
    for nombre, cid, params in cases:
        paquete = real_evidence(cid, params, config)
        casos.append((nombre, paquete, check_package(paquete)))
    return {"faltan": faltan, "casos": casos}


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Guarda cada paquete como JSON y devuelve la lista de archivos escritos."""
    out_dir = get_path(config, "reports_dir") / "05a_evidencia_rag" / "evidencia_real"
    return [save_example(paquete, nombre, out_dir) for nombre, paquete, _ in results["casos"]]


# ===== 4. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 0 si todo salió bien y 1 si falta un insumo o un paquete falla."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])

    results = compute(config, args.lote)
    written = save_results(results, config)
    print("Resumen (05 — evidencia C3, C5 y C6):")
    fallas = 0
    for nombre, paquete, errores in results["casos"]:
        print(f"  {nombre}: {paquete['consulta_id']} estado={paquete['estado']} "
              f"cifras={len(paquete['cifras'])} -> {'OK' if not errores else 'FALLA'}")
        if paquete["estado"] != "ok":
            print(f"      motivo: {paquete['motivo']}")
        for error in errores:
            print(f"      {error}")
        fallas += bool(errores)
    print(f"  Paquetes revisados: {len(results['casos'])}; con fallas: {fallas}")
    print(f"  Archivos escritos: {len(written)}")
    for path in written:
        print(f"    - {path}")
    if results["faltan"]:
        print("  No se pudo generar C3 ni C5; faltan insumos:")
        for mensaje in results["faltan"]:
            print(f"    - {mensaje}")
        return 1
    return 1 if fallas else 0


if __name__ == "__main__":
    sys.exit(main())
