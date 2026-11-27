"""06 — Evidencia de estrategia: C4 (suggest_strategy) con la salida de S4 y su intervalo.

Objetivo:
    Generar con los resultados reales de S4 el caso del ejemplo simulado de C4
    (data/mock/evidencia_c4.json), el primer perfil con sugerencia de s4_sugerencia.csv (ok con datos reales)
    y dos casos más que cubren los otros estados: un perfil con DARIA 2.0 (no_evaluable) y un
    perfil incompleto (sin_evidencia). Revisar que cada paquete
    cumple el contrato y que sus frases_base pasan la barrera numérica del agente.

Entradas:
    - models/s1/actual.json, models/s3/actual.json y sus metadata.json (Fase 2).
    - reports/03_estrategia_y_explicabilidad/s4_sugerencia.csv y demás artefactos de las Fases 2 y 3 (src/serving/engine.py).
    - src/evidence: real_evidence (suggest_strategy, con la regla de src/strategy/decision.py)
      y sync (revisión).

Salidas:
    - reports/05a_evidencia_rag/evidencia_real/<ejemplo>.json, un paquete por caso.

Cómo correrlo (desde la raíz del repo):
    python scripts/05a_evidencia_rag/06_evidencia_estrategia.py
    python scripts/05a_evidencia_rag/06_evidencia_estrategia.py --sin-graficas

Listo cuando:
    Termina con código 0: los paquetes cumplen el contrato, pasan la barrera y cubren los tres
    estados (ok, no_evaluable y sin_evidencia). Si falta un insumo, dice cuál y qué fase lo
    genera, y termina con código 1.
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

from src.data import profiles  # noqa: E402
from src.evidence.contract import ESTADOS  # noqa: E402
from src.serving.engine import get_engine  # noqa: E402
from src.evidence.service import real_evidence  # noqa: E402
from src.evidence.sync import check_package, example_cases, missing_inputs, save_example  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402

CONSULTAS = ["C4"]


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description=(
            "06 — Genera la evidencia real de C4 (suggest_strategy) con la salida de S4, la revisa "
            "contra el contrato y la barrera numérica y la guarda en "
            "reports/05a_evidencia_rag/evidencia_real/. Sale con código 1 si falta un insumo."
        )
    )
    parser.add_argument("--sin-graficas", action="store_true",
                        help="Se acepta por convención; este paso no genera gráficas.")
    return parser.parse_args()


# ===== 2. Cálculo =====
def extra_cases(base_cases: list, config: dict) -> list:
    """Casos para cubrir los tres estados, a partir del perfil del ejemplo simulado de C4.

    - Primer perfil con sugerencia de s4_sugerencia.csv: un caso "ok" con datos reales, por si el perfil del
      ejemplo simulado no está en la ventana aleatoria.
    - DARIA 2.0: el mismo perfil con estrategia DARIA 2.0 -> no_evaluable.
    - Perfil incompleto: sin canal -> sin_evidencia.
    """
    perfil = dict(base_cases[0][2]["perfil"]) if base_cases else {}
    sin_canal = {k: v for k, v in perfil.items() if k != "canal"}
    # Primer perfil concluyente de reports/03_estrategia_y_explicabilidad/s4_sugerencia.csv (Fase 3).
    table = get_engine(config).s4_table
    sugeridos = table[table["sugerencia"].isin(["r.Reca champ", "DARIA 1.6"])]
    cases = []
    if not sugeridos.empty:
        producto, canal, edad = [x.strip() for x in str(sugeridos.index[0]).split(" | ")]
        cases.append(("evidencia_c4_primer_perfil_s4", "C4",
                      {"perfil": {"producto": producto, "canal": canal, "rango_edad": edad}}))
    return cases + [
        ("evidencia_c4_daria_20", "C4", {"perfil": {**perfil, "estrategia": "DARIA 2.0"}}),
        ("evidencia_c4_perfil_incompleto", "C4", {"perfil": sin_canal}),
    ]


def compute(config: dict) -> dict:
    """Genera y revisa un paquete real por caso.

    Devuelve:
        {"faltan": mensajes de insumos faltantes, "casos": [(nombre, paquete, errores)]}.
    """
    faltan = missing_inputs(CONSULTAS, config)
    if faltan:
        return {"faltan": faltan, "casos": []}
    base = example_cases(CONSULTAS, config)
    casos = []
    for nombre, cid, params in base + extra_cases(base, config):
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
    print("Resumen (06 — evidencia C4):")
    if results["faltan"]:
        print("  No se puede generar la evidencia real; faltan insumos:")
        for mensaje in results["faltan"]:
            print(f"    - {mensaje}")
        return 1

    written = save_results(results, config)
    fallas = 0
    for nombre, paquete, errores in results["casos"]:
        sugerida = paquete["cifras"].get("estrategia_sugerida", "-")
        print(f"  {nombre}: estado={paquete['estado']} sugerida={sugerida} -> {'OK' if not errores else 'FALLA'}")
        if paquete["estado"] != "ok":
            print(f"      motivo: {paquete['motivo']}")
        for error in errores:
            print(f"      {error}")
        fallas += bool(errores)
    estados = {paquete["estado"] for _, paquete, _ in results["casos"]}
    faltan_estados = [e for e in ESTADOS if e not in estados]
    print(f"  Paquetes revisados: {len(results['casos'])}; con fallas: {fallas}")
    print(f"  Estados cubiertos: {', '.join(e for e in ESTADOS if e in estados)}"
          + (f" (faltan: {', '.join(faltan_estados)})" if faltan_estados else ""))
    print(f"  Archivos escritos: {len(written)}")
    for path in written:
        print(f"    - {path}")
    return 1 if fallas or faltan_estados else 0


if __name__ == "__main__":
    sys.exit(main())
